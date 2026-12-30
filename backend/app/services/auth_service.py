"""Authentication, server-side opaque sessions, RBAC user management, and admin bootstrap."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ConfigurationError,
    ConflictError,
    DomainValidationError,
    ForbiddenError,
    NotFoundError,
    TooManyRequestsError,
    UnauthorizedError,
)
from backend.app.core.security import (
    DEMO_TOKEN_PREFIX,
    create_demo_token,
    demo_login_rate_limiter,
    generate_opaque_token,
    hash_password,
    is_demo_sid_revoked,
    login_rate_limiter,
    normalize_email,
    revoke_demo_sid,
    sha256_hex,
    validate_password_strength,
    verify_demo_token,
    verify_password,
)
from backend.app.db.base import ensure_utc, utc_now
from backend.app.db.models import User, UserSession
from backend.app.services.audit_service import record_audit_event

_GENERIC_LOGIN_ERROR = "Invalid email or password."


@dataclass(frozen=True)
class DemoPrincipal:
    """Ephemeral read-only demo identity (never stored in users table; role hardcoded to 'demo')."""

    id: int = 0
    email: str = "demo@readonly.local"
    display_name: str = "Demo Viewer"
    role: str = "demo"
    is_active: bool = True
    email_verified: bool = False
    created_at: datetime = datetime(2026, 1, 1, tzinfo=UTC)
    updated_at: datetime = datetime(2026, 1, 1, tzinfo=UTC)
    last_login_at: datetime | None = None
    is_demo: bool = True


@dataclass(frozen=True)
class DemoSession:
    """Ephemeral signed demo session descriptor matching UserSessionDTO fields."""

    id: str
    created_at: datetime
    expires_at: datetime
    last_seen_at: datetime
    user_id: int = 0
    revoked_at: datetime | None = None
    user_agent: str | None = None
    ip_address: str | None = None


def is_demo_user(user: object | None) -> bool:
    return user is not None and getattr(user, "role", None) == "demo"


def create_demo_session(
    db: Session,
    *,
    settings: Settings,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> tuple[DemoPrincipal, DemoSession, str]:
    """Issue a short-lived HMAC-signed read-only demo session (zero DB migration)."""
    if not settings.demo_enabled:
        record_audit_event(
            db,
            action="auth.demo_login",
            outcome="denied",
            target_type="demo_session",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "demo_disabled"},
            commit=True,
        )
        raise ForbiddenError("Demo mode is disabled on this deployment.", code="demo_disabled")

    secret = settings.session_secret or ""
    if len(secret) < 32:
        raise ConfigurationError(
            "Demo mode requires SESSION_SECRET (>=32 characters) to sign ephemeral tokens.",
            code="demo_not_configured",
        )

    rate_key = f"demo_login:{ip_address or 'unknown'}"
    if not demo_login_rate_limiter.check_and_record(
        rate_key,
        max_attempts=settings.demo_login_rate_limit_attempts,
        window_s=settings.demo_login_rate_limit_window_s,
    ):
        record_audit_event(
            db,
            action="auth.demo_login",
            outcome="denied",
            target_type="demo_session",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "rate_limited"},
            commit=True,
        )
        raise TooManyRequestsError(
            "Too many demo session requests. Please wait a few minutes and try again.",
            code="demo_rate_limited",
        )

    raw_token, sid, iat, exp = create_demo_token(
        secret, ttl_minutes=settings.demo_session_ttl_minutes
    )
    created_dt = datetime.fromtimestamp(iat, tz=UTC)
    expires_dt = datetime.fromtimestamp(exp, tz=UTC)
    principal = DemoPrincipal(
        created_at=created_dt,
        updated_at=created_dt,
        last_login_at=created_dt,
    )
    sess = DemoSession(
        id=sid,
        user_id=0,
        created_at=created_dt,
        expires_at=expires_dt,
        last_seen_at=created_dt,
        ip_address=ip_address[:64] if ip_address else None,
        user_agent=user_agent[:512] if user_agent else None,
    )
    record_audit_event(
        db,
        action="auth.demo_login",
        outcome="success",
        actor_user_id=None,
        target_type="demo_session",
        target_id=sid,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"role": "demo", "ttl_minutes": settings.demo_session_ttl_minutes},
        commit=True,
    )
    return principal, sess, raw_token


def resolve_demo_session(
    raw_token: str,
    settings: Settings,
) -> tuple[DemoPrincipal, DemoSession]:
    """Validate an HMAC-signed demo token (never trusts payload role beyond 'demo')."""
    if not raw_token or not raw_token.startswith(DEMO_TOKEN_PREFIX):
        raise UnauthorizedError("Invalid demo session token.", code="invalid_session")
    if not settings.demo_enabled:
        raise UnauthorizedError("Demo mode is disabled.", code="demo_disabled")
    secret = settings.session_secret or ""
    verified = verify_demo_token(raw_token, secret)
    if verified is None:
        raise UnauthorizedError("Invalid demo session token.", code="invalid_session")
    sid, iat, exp = verified
    if is_demo_sid_revoked(sid):
        raise UnauthorizedError("Demo session has been revoked.", code="session_revoked")
    now = utc_now()
    expires_dt = datetime.fromtimestamp(exp, tz=UTC)
    if expires_dt <= now:
        raise UnauthorizedError("Demo session has expired.", code="session_expired")
    created_dt = datetime.fromtimestamp(iat, tz=UTC)
    principal = DemoPrincipal(
        created_at=created_dt,
        updated_at=created_dt,
        last_login_at=created_dt,
    )
    sess = DemoSession(
        id=sid,
        user_id=0,
        created_at=created_dt,
        expires_at=expires_dt,
        last_seen_at=now,
    )
    return principal, sess


def revoke_demo_session(
    db: Session,
    *,
    sess: DemoSession,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> None:
    """Revoke an ephemeral demo session and record an audit event."""
    revoke_demo_sid(sess.id, ensure_utc(sess.expires_at).timestamp())  # type: ignore[union-attr]
    record_audit_event(
        db,
        action="auth.demo_logout",
        outcome="success",
        actor_user_id=None,
        target_type="demo_session",
        target_id=sess.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"role": "demo"},
        commit=True,
    )


def create_user_session(
    db: Session,
    *,
    user: User,
    settings: Settings,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> tuple[UserSession, str]:
    """Create a server-side opaque session returning (UserSession, raw_token)."""
    raw_token = generate_opaque_token(32)
    now = utc_now()
    sess = UserSession(
        id=str(uuid4()),
        user_id=user.id,
        session_token_hash=sha256_hex(raw_token),
        created_at=now,
        expires_at=now + timedelta(hours=settings.session_ttl_hours),
        last_seen_at=now,
        revoked_at=None,
        ip_address=ip_address[:64] if ip_address else None,
        user_agent=user_agent[:512] if user_agent else None,
    )
    user.last_login_at = now
    db.add(sess)
    db.flush()
    return sess, raw_token


def register_user(
    db: Session,
    *,
    email: str,
    password: str,
    display_name: str,
    settings: Settings,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> tuple[User, UserSession, str]:
    """Register a normal 'user' account (never accepts role escalation from payload)."""
    try:
        normalized_email = normalize_email(email)
        validate_password_strength(password)
    except ValueError as exc:
        record_audit_event(
            db,
            action="auth.register",
            outcome="failure",
            target_type="user",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "validation_error"},
            commit=True,
        )
        raise DomainValidationError(str(exc), code="invalid_registration") from exc

    cleaned_name = display_name.strip()
    if len(cleaned_name) < 2 or len(cleaned_name) > 120:
        raise DomainValidationError(
            "Display name must be between 2 and 120 characters.",
            code="invalid_registration",
        )

    existing = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
    if existing is not None:
        record_audit_event(
            db,
            action="auth.register",
            outcome="failure",
            target_type="user",
            target_id=None,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "duplicate_email"},
            commit=True,
        )
        raise ConflictError(
            "An account with this email already exists.",
            code="email_already_exists",
        )

    now = utc_now()
    user = User(
        email=normalized_email,
        display_name=cleaned_name,
        password_hash=hash_password(password),
        role="user",  # Always least-privileged on self-registration!
        is_active=True,
        email_verified=False,  # Explicit: no email provider configured in Phase E2
        created_at=now,
        updated_at=now,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "An account with this email already exists.",
            code="email_already_exists",
        ) from exc

    sess, raw_token = create_user_session(
        db, user=user, settings=settings, ip_address=ip_address, user_agent=user_agent
    )
    record_audit_event(
        db,
        action="auth.register",
        outcome="success",
        actor_user_id=user.id,
        target_type="user",
        target_id=user.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"role": user.role, "email_verified": False},
    )
    db.commit()
    return user, sess, raw_token


def authenticate_user(
    db: Session,
    *,
    email: str,
    password: str,
    settings: Settings,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> tuple[User, UserSession, str]:
    """Authenticate email + password with rate limiting and generic failure responses."""
    try:
        normalized_email = normalize_email(email)
    except ValueError:
        normalized_email = email.strip().lower()[:255]

    rate_key = f"login:{ip_address or 'unknown'}:{normalized_email}"
    if not login_rate_limiter.check_and_record(
        rate_key,
        max_attempts=settings.login_rate_limit_attempts,
        window_s=settings.login_rate_limit_window_s,
    ):
        record_audit_event(
            db,
            action="auth.login",
            outcome="denied",
            target_type="user",
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "rate_limited"},
            commit=True,
        )
        raise TooManyRequestsError(
            "Too many login attempts. Please wait and try again.",
            code="login_rate_limited",
        )

    user = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
    is_valid, needs_rehash = verify_password(password, user.password_hash if user else None)

    if user is None or not is_valid:
        record_audit_event(
            db,
            action="auth.login",
            outcome="failure",
            actor_user_id=user.id if user else None,
            target_type="user",
            target_id=user.id if user else None,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "invalid_credentials"},
            commit=True,
        )
        raise UnauthorizedError(_GENERIC_LOGIN_ERROR, code="invalid_credentials")

    if not user.is_active:
        record_audit_event(
            db,
            action="auth.login",
            outcome="denied",
            actor_user_id=user.id,
            target_type="user",
            target_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "account_inactive"},
            commit=True,
        )
        raise UnauthorizedError(_GENERIC_LOGIN_ERROR, code="invalid_credentials")

    if needs_rehash:
        user.password_hash = hash_password(password)

    sess, raw_token = create_user_session(
        db, user=user, settings=settings, ip_address=ip_address, user_agent=user_agent
    )
    record_audit_event(
        db,
        action="auth.login",
        outcome="success",
        actor_user_id=user.id,
        target_type="user_session",
        target_id=sess.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"method": "password"},
    )
    db.commit()
    return user, sess, raw_token


def resolve_session_user(
    db: Session,
    raw_token: str,
    *,
    touch: bool = True,
) -> tuple[User, UserSession]:
    """Validate an opaque raw token against SHA-256 hash in user_sessions."""
    if not raw_token or len(raw_token) < 20:
        raise UnauthorizedError("Invalid or missing session token.", code="invalid_session")

    token_hash = sha256_hex(raw_token)
    sess = db.execute(
        select(UserSession).where(UserSession.session_token_hash == token_hash)
    ).scalar_one_or_none()
    if sess is None:
        raise UnauthorizedError("Invalid or expired session.", code="invalid_session")

    now = utc_now()
    if sess.revoked_at is not None:
        raise UnauthorizedError("Session has been revoked.", code="session_revoked")
    expires_at = ensure_utc(sess.expires_at)
    if expires_at is not None and expires_at <= now:
        raise UnauthorizedError("Session has expired.", code="session_expired")

    user = db.get(User, sess.user_id)
    if user is None or not user.is_active:
        raise UnauthorizedError("Account is inactive or unavailable.", code="account_inactive")

    if touch:
        sess.last_seen_at = now
        db.commit()
    return user, sess


def revoke_session(
    db: Session,
    *,
    session_id: str,
    actor: User,
    action: str = "auth.session_revoke",
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> UserSession:
    """Revoke a session owned by actor (or any session if actor is admin)."""
    sess = db.get(UserSession, session_id)
    if sess is None or (sess.user_id != actor.id and actor.role != "admin"):
        raise NotFoundError("Session not found.", code="session_not_found")
    if sess.revoked_at is None:
        sess.revoked_at = utc_now()
    record_audit_event(
        db,
        action=action,
        outcome="success",
        actor_user_id=actor.id,
        target_type="user_session",
        target_id=sess.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"target_user_id": sess.user_id},
    )
    db.commit()
    return sess


def list_user_sessions(db: Session, user_id: int) -> list[UserSession]:
    return list(
        db.execute(
            select(UserSession)
            .where(UserSession.user_id == user_id)
            .order_by(UserSession.created_at.desc())
        )
        .scalars()
        .all()
    )


def revoke_all_sessions_for_user(db: Session, user_id: int) -> int:
    now = utc_now()
    sessions = (
        db.execute(
            select(UserSession).where(
                UserSession.user_id == user_id, UserSession.revoked_at.is_(None)
            )
        )
        .scalars()
        .all()
    )
    for s in sessions:
        s.revoked_at = now
    return len(sessions)


def list_users_admin(
    db: Session,
    *,
    role: str | None = None,
    is_active: bool | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[User], int]:
    stmt = select(User)
    if role is not None:
        stmt = stmt.where(User.role == role)
    if is_active is not None:
        stmt = stmt.where(User.is_active.is_(is_active))
    total = int(db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one())
    rows = (
        db.execute(
            stmt.order_by(User.created_at.desc(), User.id.desc()).limit(limit).offset(offset)
        )
        .scalars()
        .all()
    )
    return list(rows), total


def _count_active_admins(db: Session) -> int:
    return int(
        db.execute(
            select(func.count(User.id)).where(User.role == "admin", User.is_active.is_(True))
        ).scalar_one()
    )


def update_user_status_admin(
    db: Session,
    *,
    target_user_id: int,
    is_active: bool,
    actor: User,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> User:
    target = db.get(User, target_user_id)
    if target is None:
        raise NotFoundError(f"User {target_user_id} not found.", code="user_not_found")

    if (
        not is_active
        and target.role == "admin"
        and target.is_active
        and _count_active_admins(db) <= 1
    ):
        record_audit_event(
            db,
            action="admin.user_status_update",
            outcome="denied",
            actor_user_id=actor.id,
            target_type="user",
            target_id=target.id,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "last_active_admin"},
            commit=True,
        )
        raise ConflictError(
            "Cannot deactivate the last active administrator.",
            code="last_admin_protected",
        )

    prev = target.is_active
    target.is_active = is_active
    target.updated_at = utc_now()
    revoked_count = revoke_all_sessions_for_user(db, target.id) if not is_active else 0

    record_audit_event(
        db,
        action="admin.user_status_update",
        outcome="success",
        actor_user_id=actor.id,
        target_type="user",
        target_id=target.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={
            "previous_is_active": prev,
            "new_is_active": is_active,
            "sessions_revoked": revoked_count,
        },
    )
    db.commit()
    return target


def update_user_role_admin(
    db: Session,
    *,
    target_user_id: int,
    new_role: str,
    actor: User,
    ip_address: str | None = None,
    user_agent: str | None = None,
) -> User:
    if new_role not in ("user", "admin"):
        raise DomainValidationError("Role must be 'user' or 'admin'.", code="invalid_role")

    target = db.get(User, target_user_id)
    if target is None:
        raise NotFoundError(f"User {target_user_id} not found.", code="user_not_found")

    if (
        target.role == "admin"
        and new_role != "admin"
        and target.is_active
        and _count_active_admins(db) <= 1
    ):
        record_audit_event(
            db,
            action="admin.user_role_update",
            outcome="denied",
            actor_user_id=actor.id,
            target_type="user",
            target_id=target.id,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata={"reason": "last_active_admin"},
            commit=True,
        )
        raise ConflictError(
            "Cannot demote the last active administrator.",
            code="last_admin_protected",
        )

    prev_role = target.role
    target.role = new_role
    target.updated_at = utc_now()
    record_audit_event(
        db,
        action="admin.user_role_update",
        outcome="success",
        actor_user_id=actor.id,
        target_type="user",
        target_id=target.id,
        ip_address=ip_address,
        user_agent=user_agent,
        metadata={"previous_role": prev_role, "new_role": new_role},
    )
    db.commit()
    return target


def bootstrap_admin_user(
    db: Session,
    *,
    email: str,
    password: str,
    display_name: str = "Platform Administrator",
    allow_promote_existing: bool = False,
    allow_additional_admin: bool = False,
    reset_password: bool = False,
) -> tuple[User, bool]:
    """Safely bootstrap an initial admin account without unintended escalation or overwrites.

    - Serialized with PostgreSQL transaction-scoped advisory lock when on PostgreSQL.
    - Existing 'user' accounts are NEVER promoted unless allow_promote_existing=True.
    - Existing 'admin' accounts return idempotently without overwriting password unless
      reset_password=True.
    - Creating a second distinct admin requires allow_additional_admin=True.
    """
    from sqlalchemy import text as sa_text

    normalized_email = normalize_email(email)
    validate_password_strength(password)

    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        # Serialize concurrent bootstrap invocations safely across processes.
        db.execute(sa_text("SELECT pg_advisory_xact_lock(72839104)"))

    existing = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
    if existing is not None:
        if existing.role != "admin" and not allow_promote_existing:
            record_audit_event(
                db,
                action="admin.bootstrap",
                outcome="denied",
                target_type="user",
                target_id=existing.id,
                metadata={"reason": "existing_non_admin_user"},
                commit=True,
            )
            raise ConflictError(
                "An ordinary user account with this email already exists. "
                "Pass --promote-existing explicitly to promote it.",
                code="bootstrap_user_exists",
            )
        changed = False
        if existing.role != "admin":
            existing.role = "admin"
            changed = True
        if not existing.is_active:
            existing.is_active = True
            changed = True
        if reset_password:
            existing.password_hash = hash_password(password)
            changed = True
        if changed:
            existing.updated_at = utc_now()
            record_audit_event(
                db,
                action="admin.bootstrap",
                outcome="success",
                target_type="user",
                target_id=existing.id,
                metadata={
                    "mode": "updated_existing",
                    "promoted": allow_promote_existing,
                    "password_reset": reset_password,
                },
            )
            db.commit()
        else:
            db.rollback()
        return existing, False

    if not allow_additional_admin and _count_active_admins(db) >= 1:
        record_audit_event(
            db,
            action="admin.bootstrap",
            outcome="denied",
            target_type="user",
            metadata={"reason": "admin_already_exists"},
            commit=True,
        )
        raise ConflictError(
            "An active administrator already exists. "
            "Pass --allow-additional-admin explicitly to create another.",
            code="admin_already_exists",
        )

    now = utc_now()
    admin = User(
        email=normalized_email,
        display_name=display_name.strip() or "Platform Administrator",
        password_hash=hash_password(password),
        role="admin",
        is_active=True,
        email_verified=False,
        created_at=now,
        updated_at=now,
    )
    db.add(admin)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        winner = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
        if winner is not None and winner.role == "admin":
            return winner, False
        raise ConflictError(
            "Concurrent bootstrap conflict detected.",
            code="bootstrap_conflict",
        ) from None

    record_audit_event(
        db,
        action="admin.bootstrap",
        outcome="success",
        target_type="user",
        target_id=admin.id,
        metadata={"mode": "created"},
    )
    db.commit()
    return admin, True
