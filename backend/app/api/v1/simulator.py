"""Simulation session control-plane endpoints (REST gateway; no worker inside Phase 4)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_client_ip,
    get_runtime_settings,
    get_user_agent,
    require_admin_access,
    require_user_access,
    require_user_or_simulator_access,
)
from backend.app.api.v1.mappers import to_session_dto
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.schemas import ResetSessionRequest, StartSessionRequest, UpdateSpeedRequest
from backend.app.services.audit_service import record_audit_event
from backend.app.services.simulator_service import (
    list_active_sessions,
    list_all_sessions,
    pause_session,
    reset_session,
    resume_session,
    start_session,
    update_session_speed,
)

router = APIRouter(prefix="/simulator/sessions", tags=["simulator"])


def _audit_sim_action(
    db: Session,
    request: Request,
    *,
    action: str,
    actor: User | None,
    session_id: str,
    metadata: dict[str, Any],
) -> None:
    record_audit_event(
        db,
        action=action,
        outcome="success",
        actor_user_id=actor.id if actor is not None else None,
        target_type="simulation_session",
        target_id=session_id,
        ip_address=get_client_ip(request),
        user_agent=get_user_agent(request),
        metadata=metadata,
        commit=True,
    )


@router.get("/active", dependencies=[Depends(require_user_or_simulator_access)])
def get_active_sessions(db: Session = Depends(get_db)) -> dict[str, Any]:  # noqa: B008
    rows = list_active_sessions(db)
    return {"items": [to_session_dto(sess, mach).model_dump() for sess, mach in rows]}


@router.get("", dependencies=[Depends(require_user_access)])
def get_sessions(
    status: str | None = None,
    active_only: bool = False,
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    rows = list_all_sessions(db, status=status, active_only=active_only)
    return {"items": [to_session_dto(sess, mach).model_dump() for sess, mach in rows]}


@router.post("/{machine_code}/start")
def post_start_session(
    machine_code: str,
    request: Request,
    payload: StartSessionRequest | None = None,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_admin_access),  # noqa: B008
) -> dict[str, Any]:
    settings = get_runtime_settings(request)
    req = payload or StartSessionRequest()
    sess = start_session(
        db, machine_code=machine_code, settings=settings, interval_ms=req.interval_ms
    )
    _audit_sim_action(
        db,
        request,
        action="simulator.session_start",
        actor=actor,
        session_id=sess.id,
        metadata={
            "machine_code": machine_code,
            "session_status": sess.status,
            "interval_ms": sess.interval_ms,
        },
    )
    return {"session": to_session_dto(sess).model_dump()}


@router.post("/{machine_code}/pause")
def post_pause_session(
    machine_code: str,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_admin_access),  # noqa: B008
) -> dict[str, Any]:
    sess = pause_session(db, machine_code=machine_code)
    _audit_sim_action(
        db,
        request,
        action="simulator.session_pause",
        actor=actor,
        session_id=sess.id,
        metadata={"machine_code": machine_code, "session_status": sess.status},
    )
    return {"session": to_session_dto(sess).model_dump()}


@router.post("/{machine_code}/resume")
def post_resume_session(
    machine_code: str,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_admin_access),  # noqa: B008
) -> dict[str, Any]:
    sess = resume_session(db, machine_code=machine_code)
    _audit_sim_action(
        db,
        request,
        action="simulator.session_resume",
        actor=actor,
        session_id=sess.id,
        metadata={"machine_code": machine_code, "session_status": sess.status},
    )
    return {"session": to_session_dto(sess).model_dump()}


@router.post("/{machine_code}/reset")
def post_reset_session(
    machine_code: str,
    request: Request,
    payload: ResetSessionRequest | None = None,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_admin_access),  # noqa: B008
) -> dict[str, Any]:
    settings = get_runtime_settings(request)
    req = payload or ResetSessionRequest()
    prev_id, resolved_count, new_sess = reset_session(
        db=db,
        machine_code=machine_code,
        settings=settings,
        auto_start=req.auto_start,
        interval_ms=req.interval_ms,
    )
    _audit_sim_action(
        db,
        request,
        action="simulator.session_reset",
        actor=actor,
        session_id=new_sess.id,
        metadata={
            "machine_code": machine_code,
            "previous_session_id": prev_id,
            "resolved_alert_count": resolved_count,
            "auto_start": req.auto_start,
            "session_status": new_sess.status,
            "interval_ms": new_sess.interval_ms,
        },
    )
    return {
        "previous_session_id": prev_id,
        "resolved_alert_count": resolved_count,
        "new_session": to_session_dto(new_sess).model_dump(),
    }


@router.patch("/{machine_code}/speed")
def patch_session_speed(
    machine_code: str,
    payload: UpdateSpeedRequest,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    actor: User | None = Depends(require_admin_access),  # noqa: B008
) -> dict[str, Any]:
    sess = update_session_speed(db, machine_code=machine_code, interval_ms=payload.interval_ms)
    _audit_sim_action(
        db,
        request,
        action="simulator.session_speed_update",
        actor=actor,
        session_id=sess.id,
        metadata={
            "machine_code": machine_code,
            "interval_ms": sess.interval_ms,
            "session_status": sess.status,
        },
    )
    return {"session": to_session_dto(sess).model_dump()}
