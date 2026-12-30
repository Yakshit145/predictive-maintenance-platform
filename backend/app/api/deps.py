"""Centralized FastAPI authentication, RBAC, cookie CSRF, and simulator-key dependencies."""

from __future__ import annotations

import ipaddress
import logging
from urllib.parse import urlparse

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import ConfigurationError, ForbiddenError, UnauthorizedError
from backend.app.core.security import DEMO_TOKEN_PREFIX, constant_time_hash_equals
from backend.app.db.models import User, UserSession
from backend.app.db.session import get_db
from backend.app.services.audit_service import record_audit_event
from backend.app.services.auth_service import (
    DemoPrincipal,
    DemoSession,
    is_demo_user,
    resolve_demo_session,
    resolve_session_user,
)

logger = logging.getLogger(__name__)
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def get_client_ip(request: Request) -> str | None:
    """Return client IP, trusting X-Forwarded-For only from configured proxy CIDRs."""
    peer = request.client.host if request.client else None
    if not peer:
        return None
    settings = get_runtime_settings(request)
    trusted_nets = settings.trusted_proxy_networks
    if not trusted_nets:
        return peer
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return peer
    if not any(peer_ip in net for net in trusted_nets):
        return peer
    xff = request.headers.get("X-Forwarded-For")
    if not xff:
        return peer
    # Walk right-to-left and pick the first valid hop not belonging to a trusted proxy.
    for raw_hop in reversed(xff.split(",")):
        hop = raw_hop.strip()
        if not hop:
            continue
        try:
            hop_ip = ipaddress.ip_address(hop)
        except ValueError:
            continue
        if not any(hop_ip in net for net in trusted_nets):
            return str(hop_ip)
    return peer


def get_user_agent(request: Request) -> str | None:
    return request.headers.get("User-Agent")


def get_runtime_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _normalize_origin(raw_url: str) -> str | None:
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def _allowed_origins(request: Request, settings: Settings) -> set[str]:
    allowed = {o.lower().rstrip("/") for o in settings.cors_origins_list if o and o != "*"}
    # Allow exact same-origin requests matching the API's own Host/scheme
    self_origin = _normalize_origin(str(request.base_url))
    if self_origin:
        allowed.add(self_origin)
    return allowed


def _enforce_cookie_csrf(
    request: Request,
    db: Session,
    settings: Settings,
    *,
    actor_user_id: int | None = None,
) -> None:
    """Validate Origin/Referer on cookie-authenticated state-changing requests.

    Bearer tokens and X-Simulator-API-Key are never auto-attached by browsers and
    therefore bypass this check.
    """
    if request.method.upper() not in _UNSAFE_METHODS:
        return

    origin_hdr = request.headers.get("Origin")
    referer_hdr = request.headers.get("Referer")
    candidate = _normalize_origin(origin_hdr) if origin_hdr else None
    if candidate is None and referer_hdr:
        candidate = _normalize_origin(referer_hdr)

    if candidate is None:
        _record_denied(
            db,
            request,
            action="auth.csrf_denied",
            reason="missing_origin_and_referer",
            actor_user_id=actor_user_id,
        )
        raise ForbiddenError(
            "Cookie-authenticated state-changing requests require a valid Origin or Referer.",
            code="csrf_origin_missing",
        )

    if candidate not in _allowed_origins(request, settings):
        _record_denied(
            db,
            request,
            action="auth.csrf_denied",
            reason="origin_mismatch",
            actor_user_id=actor_user_id,
        )
        raise ForbiddenError(
            "Cross-origin cookie request rejected.",
            code="csrf_origin_denied",
        )


def extract_session_token_with_source(
    request: Request, settings: Settings
) -> tuple[str | None, str | None]:
    """Extract opaque token returning (token, 'bearer' | 'cookie' | None)."""
    auth_header = request.headers.get("Authorization")
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), "bearer"
        raise UnauthorizedError("Malformed Authorization header.", code="invalid_auth_header")
    cookie_token = request.cookies.get(settings.session_cookie_name)
    if cookie_token:
        return cookie_token.strip(), "cookie"
    return None, None


def extract_session_token(request: Request, settings: Settings) -> str | None:
    token, _src = extract_session_token_with_source(request, settings)
    return token


def _is_valid_simulator_key(request: Request, settings: Settings) -> bool:
    api_key = request.headers.get("X-Simulator-API-Key")
    if not api_key:
        return False
    expected_hash = settings.effective_simulator_api_key_hash
    if not expected_hash:
        raise ConfigurationError(
            "Simulator API key authentication is not configured on this server.",
            code="simulator_auth_not_configured",
        )
    return constant_time_hash_equals(api_key.strip(), expected_hash)


def _record_denied(
    db: Session,
    request: Request,
    *,
    action: str,
    reason: str,
    actor_user_id: int | None = None,
) -> None:
    try:
        record_audit_event(
            db,
            action=action,
            outcome="denied",
            actor_user_id=actor_user_id,
            target_type="endpoint",
            target_id=f"{request.method} {request.url.path}",
            ip_address=get_client_ip(request),
            user_agent=get_user_agent(request),
            metadata={"reason": reason},
            commit=True,
        )
    except Exception as exc:
        # Never mask an auth/CSRF denial if audit persistence transiently fails.
        db.rollback()
        logger.error("Failed to persist denied-access audit event: %s", exc)


def _authenticate_session(
    request: Request,
    db: Session,
    settings: Settings,
) -> tuple[User | DemoPrincipal, UserSession | DemoSession]:
    token, source = extract_session_token_with_source(request, settings)
    if not token:
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="authentication_required",
        )
        raise UnauthorizedError("Authentication required.", code="authentication_required")
    if token.startswith(DEMO_TOKEN_PREFIX):
        user, sess = resolve_demo_session(token, settings)
        if source == "cookie":
            _enforce_cookie_csrf(request, db, settings, actor_user_id=None)
        return user, sess
    user, sess = resolve_session_user(db, token)
    if source == "cookie":
        _enforce_cookie_csrf(request, db, settings, actor_user_id=user.id)
    return user, sess


def _reject_demo_write(
    db: Session,
    request: Request,
) -> None:
    _record_denied(
        db,
        request,
        action="auth.permission_denied",
        reason="demo_read_only",
        actor_user_id=None,
    )
    raise ForbiddenError(
        "Read-only demo sessions cannot modify data or perform this action.",
        code="demo_read_only",
    )


def require_authenticated_user(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> tuple[User | DemoPrincipal, UserSession | DemoSession]:
    """Always require a valid active user or demo session (even when AUTH_ENABLED=false)."""
    if request.headers.get("X-Simulator-API-Key"):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="simulator_key_not_allowed_for_user_or_admin_route",
        )
        raise ForbiddenError(
            "Simulator credentials cannot access user or administrative endpoints.",
            code="simulator_forbidden",
        )
    settings = get_runtime_settings(request)
    return _authenticate_session(request, db, settings)


def require_admin_always(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    current: tuple[User | DemoPrincipal, UserSession | DemoSession] = Depends(  # noqa: B008
        require_authenticated_user
    ),
) -> User:
    """Always require an authenticated 'admin' user (for /api/v1/admin/*)."""
    user, _sess = current
    if is_demo_user(user) or user.role != "admin":
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="admin_role_required",
            actor_user_id=None if is_demo_user(user) else user.id,
        )
        raise ForbiddenError("Administrator privileges required.", code="admin_required")
    return user  # type: ignore[return-value]


def require_user_access(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> User | DemoPrincipal | None:
    """Require authenticated user/admin (or read-only demo on GET only) when AUTH_ENABLED=true."""
    settings = get_runtime_settings(request)
    if not settings.auth_enabled:
        return None
    if request.headers.get("X-Simulator-API-Key"):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="simulator_key_not_allowed_for_user_route",
        )
        raise ForbiddenError(
            "Simulator credentials cannot access user endpoints.",
            code="simulator_forbidden",
        )
    user, _sess = _authenticate_session(request, db, settings)
    # Default-deny: demo sessions may only execute GET requests unless explicitly opted in.
    if is_demo_user(user) and request.method.upper() != "GET":
        _reject_demo_write(db, request)
    return user


def require_write_user_access(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> User | None:
    """Require authenticated 'user' or 'admin' (strictly blocks read-only 'demo')."""
    settings = get_runtime_settings(request)
    if not settings.auth_enabled:
        return None
    if request.headers.get("X-Simulator-API-Key"):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="simulator_key_not_allowed_for_user_route",
        )
        raise ForbiddenError(
            "Simulator credentials cannot access user endpoints.",
            code="simulator_forbidden",
        )
    user, _sess = _authenticate_session(request, db, settings)
    if is_demo_user(user):
        _reject_demo_write(db, request)
    return user  # type: ignore[return-value]


def require_demo_read_or_user_access(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> tuple[User | DemoPrincipal | None, UserSession | DemoSession | None]:
    """Allow user, admin, or read-only demo on explicitly safe non-DB-mutating POST routes."""
    settings = get_runtime_settings(request)
    if not settings.auth_enabled:
        return None, None
    if request.headers.get("X-Simulator-API-Key"):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="simulator_key_not_allowed_for_user_route",
        )
        raise ForbiddenError(
            "Simulator credentials cannot access user endpoints.",
            code="simulator_forbidden",
        )
    return _authenticate_session(request, db, settings)


def require_admin_access(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> User | None:
    """Require authenticated 'admin' when AUTH_ENABLED=true (privileged ops)."""
    settings = get_runtime_settings(request)
    if not settings.auth_enabled:
        return None
    if request.headers.get("X-Simulator-API-Key"):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="simulator_key_not_allowed_for_admin_route",
        )
        raise ForbiddenError(
            "Simulator credentials cannot perform administrative operations.",
            code="simulator_forbidden",
        )
    user, _sess = _authenticate_session(request, db, settings)
    if is_demo_user(user) or user.role != "admin":
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="admin_role_required",
            actor_user_id=None if is_demo_user(user) else user.id,
        )
        raise ForbiddenError("Administrator privileges required.", code="admin_required")
    return user  # type: ignore[return-value]


def require_simulator_access(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> None:
    """Require strictly valid X-Simulator-API-Key when AUTH_ENABLED=true."""
    settings = get_runtime_settings(request)
    if not settings.auth_enabled:
        return
    if not request.headers.get("X-Simulator-API-Key"):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="missing_simulator_api_key",
        )
        raise UnauthorizedError("Valid simulator API key required.", code="simulator_auth_required")
    if not _is_valid_simulator_key(request, settings):
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="invalid_simulator_api_key",
        )
        raise UnauthorizedError("Invalid simulator API key.", code="invalid_simulator_api_key")


def require_user_or_simulator_access(
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
) -> None:
    """Allow either a valid simulator API key OR a user/admin session when AUTH_ENABLED=true."""
    settings = get_runtime_settings(request)
    if not settings.auth_enabled:
        return
    if request.headers.get("X-Simulator-API-Key"):
        if _is_valid_simulator_key(request, settings):
            return
        _record_denied(
            db,
            request,
            action="auth.permission_denied",
            reason="invalid_simulator_api_key",
        )
        raise UnauthorizedError("Invalid simulator API key.", code="invalid_simulator_api_key")
    _authenticate_session(request, db, settings)
