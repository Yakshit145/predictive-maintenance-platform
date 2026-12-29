"""Machine registry, state, session history, reading history, and correlations."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import require_user_access
from backend.app.api.v1.mappers import (
    to_machine_dto,
    to_reading_dto,
    to_session_dto,
    to_state_dto,
)
from backend.app.db.models import MachineLatestState, SensorReading, SimulationSession
from backend.app.db.session import get_db
from backend.app.schemas import MachineStateDTO
from backend.app.services.query_service import (
    compute_sensor_correlations,
    get_machine_or_404,
    list_machines,
    resolve_session_for_machine,
)

router = APIRouter(
    prefix="/machines",
    tags=["machines"],
    dependencies=[Depends(require_user_access)],
)


@router.get("")
def get_machines(
    subset: str | None = None,
    health_status: str | None = None,
    anomaly_only: bool = False,
    search: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    rows, total = list_machines(
        db=db,
        subset=subset,
        health_status=health_status,
        anomaly_only=anomaly_only,
        search=search,
        limit=limit,
        offset=offset,
    )
    return {"items": [to_machine_dto(m, s).model_dump() for m, s in rows], "total": total}


@router.get("/{machine_code}")
def get_machine_detail(
    machine_code: str,
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    machine = get_machine_or_404(db, machine_code)
    state = db.get(MachineLatestState, machine.id)
    active_sess = (
        db.get(SimulationSession, state.active_session_id)
        if state and state.active_session_id
        else None
    )
    latest_reading = (
        db.execute(
            select(SensorReading)
            .where(SensorReading.session_id == active_sess.id)
            .order_by(SensorReading.cycle.desc())
            .limit(1)
        ).scalar_one_or_none()
        if active_sess is not None
        else None
    )
    return {
        "machine": to_machine_dto(machine, state).model_dump(),
        "latest_state": to_state_dto(state).model_dump() if state else None,
        "active_session": to_session_dto(active_sess, machine).model_dump()
        if active_sess
        else None,
        "latest_reading": to_reading_dto(latest_reading).model_dump() if latest_reading else None,
    }


@router.get("/{machine_code}/state", response_model=MachineStateDTO | None)
def get_machine_state(
    machine_code: str,
    db: Session = Depends(get_db),  # noqa: B008
) -> MachineStateDTO | None:
    machine = get_machine_or_404(db, machine_code)
    return to_state_dto(db.get(MachineLatestState, machine.id))


@router.get("/{machine_code}/sessions")
def get_machine_sessions(
    machine_code: str,
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    machine = get_machine_or_404(db, machine_code)
    sessions = (
        db.execute(
            select(SimulationSession)
            .where(SimulationSession.machine_id == machine.id)
            .order_by(SimulationSession.run_number.desc())
        )
        .scalars()
        .all()
    )
    return {"items": [to_session_dto(s, machine).model_dump() for s in sessions]}


@router.get("/{machine_code}/readings")
def get_machine_readings(
    machine_code: str,
    session_id: str | None = None,
    from_cycle: int | None = Query(default=None, ge=1),
    to_cycle: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    machine = get_machine_or_404(db, machine_code)
    session = resolve_session_for_machine(db, machine, session_id=session_id)
    if session is None:
        return {"session_id": None, "items": []}

    stmt = select(SensorReading).where(SensorReading.session_id == session.id)
    if from_cycle is not None:
        stmt = stmt.where(SensorReading.cycle >= from_cycle)
    if to_cycle is not None:
        stmt = stmt.where(SensorReading.cycle <= to_cycle)
    readings = db.execute(stmt.order_by(SensorReading.cycle.asc())).scalars().all()
    return {
        "session_id": session.id,
        "items": [to_reading_dto(r).model_dump() for r in readings],
    }


@router.get("/{machine_code}/analytics/correlations")
def get_machine_correlations(
    machine_code: str,
    session_id: str | None = None,
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    return compute_sensor_correlations(db, machine_code=machine_code, session_id=session_id)
