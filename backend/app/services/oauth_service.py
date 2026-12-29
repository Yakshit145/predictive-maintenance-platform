"""Google OAuth 2.0 / OIDC Authorization Code + PKCE flow with strict validation."""

from __future__ import annotations

import json
import secrets
from datetime import timedelta
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request as UrlRequest
from urllib.request import urlopen

import jwt
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ConfigurationError,
    ConflictError,
    DomainValidationError,
    UnauthorizedError,
)
from backend.app.core.security import (
    decrypt_secret,
    encrypt_secret,
    generate_pkce_pair,
    normalize_email,
    sha256_hex,
)
from backend.app.db.base import ensure_utc, utc_now
from backend.app.db.models import OAuthAccount, OAuthState, User, UserSession
from backend.app.services.audit_service import record_audit_event
from backend.app.services.auth_service import create_user_session

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")


def _oauth_encryption_key(settings: Settings) -> str:
    # Strictly require SESSION_SECRET (>=32 chars); never fall back to GOOGLE_CLIENT_SECRET.
    key = settings.session_secret
    if not key or len(key) < 32:
        raise ConfigurationError(
            "SESSION_SECRET (>= 32 characters) must be configured for Google OAuth PKCE storage.",
            code="oauth_not_configured",
        )
    return key


def _validate_redirect_uri(redirect_uri: str | None, settings: Settings) -> str:
    uri = (redirect_uri or settings.google_redirect_uri or "").strip()
    if not uri or uri not in settings.allowed_redirect_uris_list:
        raise DomainValidationError(
            "Invalid or disallowed OAuth redirect URI.",
            code="invalid_redirect_uri",
        )
    return uri


def start_google_oauth(
    db: Session,
    *,
    settings: Settings,
    redirect_uri: str | None = None,
) -> tuple[str, int]:
    """Generate one-time state, nonce, and encrypted PKCE verifier; return Google auth URL."""
    if not settings.google_oauth_configured:
        raise ConfigurationError(
            "Google OAuth is not configured on this server.",
            code="google_oauth_not_configured",
        )
    effective_redirect = _validate_redirect_uri(redirect_uri, settings)
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier, code_challenge = generate_pkce_pair()

    now = utc_now()
    record = OAuthState(
        state_hash=sha256_hex(state),
        nonce_hash=sha256_hex(nonce),
        code_verifier_encrypted=encrypt_secret(code_verifier, _oauth_encryption_key(settings)),
        created_at=now,
        expires_at=now + timedelta(seconds=settings.oauth_state_ttl_s),
        consumed_at=None,
    )
    db.add(record)
    db.commit()

    query = urlencode(
        {
            "client_id": settings.google_client_id,
            "redirect_uri": effective_redirect,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
    )
    return f"{GOOGLE_AUTH_URL}?{query}", settings.oauth_state_ttl_s


def _exchange_code_for_tokens(
    *,
    code: str,
    code_verifier: str,
    redirect_uri: str,
    settings: Settings,
) -> dict[str, Any]:
    body = urlencode(
        {
            "code": code,
            "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": code_verifier,
        }
    ).encode("utf-8")
    req = UrlRequest(
        GOOGLE_TOKEN_URL,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=10.0) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
    except HTTPError as exc:
        raise UnauthorizedError(
            "Google rejected the authorization code.", code="oauth_exchange_failed"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise UnauthorizedError(
            "Failed to contact Google token endpoint.", code="oauth_exchange_failed"
        ) from exc

    try:
        return json.loads(raw)
    except ValueError as exc:
        raise UnauthorizedError(
            "Invalid JSON response from Google token endpoint.", code="oauth_exchange_failed"
        ) from exc


def _verify_google_id_token(
    *,
    id_token: str,
    expected_audience: str,
    expected_nonce_hash: str,
    jwks_client: Any | None = None,
) -> dict[str, Any]:
    try:
        client = jwks_client or jwt.PyJWKClient(GOOGLE_JWKS_URL)
        signing_key = client.get_signing_key_from_jwt(id_token)
        claims: dict[str, Any] = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=expected_audience,
            options={"require": ["iss", "aud", "exp", "sub"]},
        )
    except Exception as exc:
        raise UnauthorizedError(
            "Invalid Google identity token.", code="oauth_invalid_token"
        ) from exc

    if claims.get("iss") not in GOOGLE_ISSUERS:
        raise UnauthorizedError("Invalid Google token issuer.", code="oauth_invalid_issuer")

    nonce = claims.get("nonce")
    if not isinstance(nonce, str) or sha256_hex(nonce) != expected_nonce_hash:
        raise UnauthorizedError("Invalid or mismatched OIDC nonce.", code="oauth_invalid_nonce")

    if claims.get("email_verified") is not True:
        raise UnauthorizedError(
            "Google account email must be verified before sign-in or linking.",
            code="oauth_email_unverified",
        )
    return claims


def handle_google_callback(
    db: Session,
    *,
    code: str,
    state: str,
    settings: Settings,
    redirect_uri: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    token_exchanger: Any | None = None,
    jwks_client: Any | None = None,
) -> tuple[User, UserSession, str]:
    """Validate one-time state, exchange PKCE code, verify OIDC ID token, and issue session."""
    if not settings.google_oauth_configured:
        raise ConfigurationError(
            "Google OAuth is not configured on this server.",
            code="google_oauth_not_configured",
        )
    effective_redirect = _validate_redirect_uri(redirect_uri, settings)

    state_hash = sha256_hex(state)
    state_row = db.execute(
        select(OAuthState).where(OAuthState.state_hash == state_hash)
    ).scalar_one_or_none()
    now = utc_now()

    if state_row is None:
        record_audit_event(
            db,
            action="auth.oauth_google",
            outcome="failure",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "invalid_state"},
            commit=True,
        )
        raise UnauthorizedError("Invalid OAuth state.", code="oauth_invalid_state")

    if state_row.consumed_at is not None:
        record_audit_event(
            db,
            action="auth.oauth_google",
            outcome="denied",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "replayed_state"},
            commit=True,
        )
        raise UnauthorizedError("OAuth state has already been used.", code="oauth_state_replayed")

    expires_at = ensure_utc(state_row.expires_at)
    if expires_at is not None and expires_at <= now:
        state_row.consumed_at = now
        record_audit_event(
            db,
            action="auth.oauth_google",
            outcome="failure",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "expired_state"},
            commit=True,
        )
        raise UnauthorizedError("OAuth state has expired.", code="oauth_state_expired")

    # Mark consumed immediately before external token exchange (prevents concurrent replay)
    state_row.consumed_at = now
    db.flush()

    try:
        code_verifier = decrypt_secret(
            state_row.code_verifier_encrypted,
            _oauth_encryption_key(settings),
            previous_secret_material=settings.session_secret_previous,
        )
        exchanger = token_exchanger or _exchange_code_for_tokens
        token_resp = exchanger(
            code=code,
            code_verifier=code_verifier,
            redirect_uri=effective_redirect,
            settings=settings,
        )
        id_token = token_resp.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise UnauthorizedError(
                "Google response did not include an ID token.", code="oauth_missing_id_token"
            )
        claims = _verify_google_id_token(
            id_token=id_token,
            expected_audience=str(settings.google_client_id),
            expected_nonce_hash=state_row.nonce_hash,
            jwks_client=jwks_client,
        )
    except UnauthorizedError as exc:
        record_audit_event(
            db,
            action="auth.oauth_google",
            outcome="failure",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": exc.code},
            commit=True,
        )
        raise

    sub = str(claims["sub"])
    raw_email = str(claims.get("email") or "")
    try:
        email = normalize_email(raw_email)
    except ValueError as exc:
        raise UnauthorizedError(
            "Google account email is invalid.", code="oauth_invalid_email"
        ) from exc
    display_name = str(claims.get("name") or email.split("@")[0]).strip()[:120]

    oauth_acct = db.execute(
        select(OAuthAccount).where(
            OAuthAccount.provider == "google",
            OAuthAccount.provider_user_id == sub,
        )
    ).scalar_one_or_none()

    if oauth_acct is not None:
        user = db.get(User, oauth_acct.user_id)
        if user is None or not user.is_active:
            record_audit_event(
                db,
                action="auth.oauth_google",
                outcome="denied",
                actor_user_id=user.id if user else None,
                ip_address=ip_address,
                user_agent=user_agent,
                metadata={"reason": "account_inactive"},
                commit=True,
            )
            raise UnauthorizedError("Account is inactive.", code="account_inactive")
    else:
        # Check for existing user with matching verified email — prevent unsafe auto-linking
        # when an unverified password account already owns that email address.
        existing = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
        if existing is not None:
            if not existing.email_verified:
                record_audit_event(
                    db,
                    action="auth.oauth_google",
                    outcome="denied",
                    actor_user_id=existing.id,
                    target_type="user",
                    target_id=existing.id,
                    ip_address=ip_address,
                    user_agent=user_agent,
                    metadata={"reason": "unsafe_account_link_blocked"},
                    commit=True,
                )
                raise ConflictError(
                    "An unverified account with this email already exists. "
                    "Verify ownership before linking Google sign-in.",
                    code="oauth_account_link_blocked",
                )
            user = existing
            if not user.is_active:
                raise UnauthorizedError("Account is inactive.", code="account_inactive")
        else:
            user = User(
                email=email,
                display_name=display_name,
                password_hash=None,
                role="user",
                is_active=True,
                email_verified=True,
                created_at=now,
                updated_at=now,
            )
            db.add(user)
            db.flush()

        db.add(
            OAuthAccount(
                user_id=user.id,
                provider="google",
                provider_user_id=sub,
                provider_email=email,
                created_at=now,
            )
        )
        db.flush()

    sess, raw_token = create_user_session(
        db, user=user, settings=settings, ip_address=ip_address, user_agent=user_agent
    )
    record_audit_event(
        db,
        action="auth.oauth_google",
        outcome="success",
        actor_user_id=user.id,
        target_type="user_session",
        target_id=sess.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"provider": "google"},
    )
    db.commit()
    return user, sess, raw_token
