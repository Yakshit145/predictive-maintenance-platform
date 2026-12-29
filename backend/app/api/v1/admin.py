"""Administrator-only user management and audit log endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from backend.app.api.deps import get_client_ip, get_user_agent, require_admin_always
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.schemas.auth import (
    AdminUpdateRoleRequest,
    AdminUpdateStatusRequest,
    AuditLogDTO,
    UserDTO,
)
from backend.app.services.audit_service import list_audit_logs
from backend.app.services.auth_service import (
    list_users_admin,
    update_user_role_admin,
    update_user_status_admin,
)

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/users")
def get_admin_users(
    role: str | None = None,
    is_active: bool | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
    _admin: User = Depends(require_admin_always),  # noqa: B008
) -> dict[str, Any]:
    rows, total = list_users_admin(db, role=role, is_active=is_active, limit=limit, offset=offset)
    return {"items": [UserDTO.model_validate(u).model_dump() for u in rows], "total": total}


@router.patch("/users/{user_id}/status", response_model=UserDTO)
def patch_admin_user_status(
    user_id: int,
    payload: AdminUpdateStatusRequest,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    admin: User = Depends(require_admin_always),  # noqa: B008
) -> UserDTO:
    updated = update_user_status_admin(
        db,
        target_user_id=user_id,
        is_active=payload.is_active,
        actor=admin,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    return UserDTO.model_validate(updated)


@router.patch("/users/{user_id}/role", response_model=UserDTO)
def patch_admin_user_role(
    user_id: int,
    payload: AdminUpdateRoleRequest,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    admin: User = Depends(require_admin_always),  # noqa: B008
) -> UserDTO:
    updated = update_user_role_admin(
        db,
        target_user_id=user_id,
        new_role=payload.role,
        actor=admin,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
    )
    return UserDTO.model_validate(updated)


@router.get("/audit-logs")
def get_admin_audit_logs(
    action: str | None = None,
    outcome: str | None = None,
    actor_user_id: int | None = None,
    created_from: datetime | None = None,
    created_to: datetime | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
    _admin: User = Depends(require_admin_always),  # noqa: B008
) -> dict[str, Any]:
    rows, total = list_audit_logs(
        db,
        action=action,
        outcome=outcome,
        actor_user_id=actor_user_id,
        created_from=created_from,
        created_to=created_to,
        limit=limit,
        offset=offset,
    )
    items = [
        AuditLogDTO(
            id=r.id,
            actor_user_id=r.actor_user_id,
            action=r.action,
            target_type=r.target_type,
            target_id=r.target_id,
            outcome=r.outcome,
            request_id=r.request_id,
            ip_address=r.ip_address,
            user_agent=r.user_agent,
            metadata=r.event_metadata or {},
            created_at=r.created_at,
        ).model_dump()
        for r in rows
    ]
    return {"items": items, "total": total}
