"""Structured, secret-redacted audit logging service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.errors import DomainValidationError
from backend.app.core.logging import request_id_var
from backend.app.core.security import sanitize_metadata
from backend.app.db.base import utc_now
from backend.app.db.models import AuditLog


def record_audit_event(
    db: Session,
    *,
    action: str,
    outcome: str,
    actor_user_id: int | None = None,
    target_type: str | None = None,
    target_id: str | int | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    metadata: dict[str, Any] | None = None,
    request_id: str | None = None,
    commit: bool = False,
) -> AuditLog:
    """Append an audit log entry inside the current transaction (or commit independently)."""
    entry = AuditLog(
        actor_user_id=actor_user_id,
        action=action[:80],
        target_type=target_type[:64] if target_type else None,
        target_id=str(target_id)[:128] if target_id is not None else None,
        outcome=outcome,
        request_id=(request_id or request_id_var.get() or None),
        ip_address=ip_address[:64] if ip_address else None,
        user_agent=user_agent[:512] if user_agent else None,
        event_metadata=sanitize_metadata(metadata),
        created_at=utc_now(),
    )
    db.add(entry)
    db.flush()
    if commit:
        db.commit()
    return entry


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def list_audit_logs(
    db: Session,
    *,
    action: str | None = None,
    outcome: str | None = None,
    actor_user_id: int | None = None,
    created_from: datetime | None = None,
    created_to: datetime | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[AuditLog], int]:
    from_utc = _to_utc(created_from) if created_from is not None else None
    to_utc = _to_utc(created_to) if created_to is not None else None
    if from_utc is not None and to_utc is not None and from_utc > to_utc:
        raise DomainValidationError(
            "created_from must be earlier than or equal to created_to.",
            code="invalid_date_range",
        )
    stmt = select(AuditLog)
    if action is not None:
        stmt = stmt.where(AuditLog.action == action)
    if outcome is not None:
        stmt = stmt.where(AuditLog.outcome == outcome)
    if actor_user_id is not None:
        stmt = stmt.where(AuditLog.actor_user_id == actor_user_id)
    if from_utc is not None:
        stmt = stmt.where(AuditLog.created_at >= from_utc)
    if to_utc is not None:
        stmt = stmt.where(AuditLog.created_at <= to_utc)
    total = int(db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one())
    rows = (
        db.execute(
            stmt.order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return list(rows), total
