"""Alert listing, config, detail, acknowledgement, and manual resolution endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_client_ip,
    get_runtime_settings,
    get_user_agent,
    require_admin_access,
    require_user_access,
    require_write_user_access,
)
from backend.app.api.v1.mappers import to_alert_dto
from backend.app.core.config import Settings
from backend.app.core.errors import NotFoundError
from backend.app.db.models import Alert, User
from backend.app.db.session import get_db
from backend.app.schemas import AcknowledgeAlertRequest
from backend.app.services.audit_service import record_audit_event
from backend.app.services.query_service import (
    acknowledge_alert,
    get_machine_or_404,
    resolve_alert_manually,
    resolve_session_for_machine,
)

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("/config", dependencies=[Depends(require_user_access)])
def get_alerts_config(
    settings: Settings = Depends(get_runtime_settings),  # noqa: B008
) -> dict[str, Any]:
    return {
        **settings.alert_config_snapshot,
        "disclaimer": (
            "Configured heuristic thresholds for early warning demonstration; "
            "not scientifically validated failure thresholds."
        ),
    }


@router.get("", dependencies=[Depends(require_user_access)])
def list_alerts(
    status: str | None = None,
    severity: str | None = None,
    alert_type: str | None = None,
    acknowledged: bool | None = None,
    machine_code: str | None = None,
    session_id: str | None = None,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    stmt = select(Alert)
    if status is not None:
        stmt = stmt.where(Alert.status == status)
    if severity is not None:
        stmt = stmt.where(Alert.severity == severity)
    if alert_type is not None:
        stmt = stmt.where(Alert.alert_type == alert_type)
    if acknowledged is not None:
        stmt = stmt.where(Alert.is_acknowledged.is_(acknowledged))
    if machine_code is not None:
        machine = get_machine_or_404(db, machine_code)
        stmt = stmt.where(Alert.machine_id == machine.id)
        if session_id is not None:
            validated_session = resolve_session_for_machine(db, machine, session_id=session_id)
            if validated_session is not None:
                stmt = stmt.where(Alert.session_id == validated_session.id)
    elif session_id is not None:
        stmt = stmt.where(Alert.session_id == session_id)

    total = int(db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one())
    alerts = (
        db.execute(
            stmt.order_by(Alert.created_at.desc(), Alert.id.desc()).limit(limit).offset(offset)
        )
        .scalars()
        .all()
    )
    return {"items": [to_alert_dto(a).model_dump() for a in alerts], "total": total}


@router.get("/{alert_id}", dependencies=[Depends(require_user_access)])
def get_alert_detail(alert_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:  # noqa: B008
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise NotFoundError(f"Alert {alert_id} not found.", code="alert_not_found")
    return {"alert": to_alert_dto(alert).model_dump()}


@router.post("/{alert_id}/acknowledge")
def post_acknowledge_alert(
    alert_id: int,
    request: Request,
    payload: AcknowledgeAlertRequest | None = None,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_write_user_access),  # noqa: B008
) -> dict[str, Any]:
    req = payload or AcknowledgeAlertRequest()
    alert = acknowledge_alert(db, alert_id=alert_id, note=req.note)
    record_audit_event(
        db,
        action="alert.acknowledge",
        outcome="success",
        actor_user_id=actor.id if actor is not None else None,
        target_type="alert",
        target_id=alert.id,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
        metadata={
            "machine_id": alert.machine_id,
            "session_id": alert.session_id,
            "alert_type": alert.alert_type,
            "has_note": bool(req.note),
        },
        commit=True,
    )
    return {"alert": to_alert_dto(alert).model_dump()}


@router.post("/{alert_id}/resolve")
def post_resolve_alert(
    alert_id: int,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_admin_access),  # noqa: B008
) -> dict[str, Any]:
    alert = resolve_alert_manually(db, alert_id=alert_id)
    record_audit_event(
        db,
        action="alert.resolve",
        outcome="success",
        actor_user_id=actor.id if actor is not None else None,
        target_type="alert",
        target_id=alert.id,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
        metadata={
            "machine_id": alert.machine_id,
            "session_id": alert.session_id,
            "alert_type": alert.alert_type,
            "resolution_reason": alert.resolution_reason,
        },
        commit=True,
    )
    return {"alert": to_alert_dto(alert).model_dump()}
