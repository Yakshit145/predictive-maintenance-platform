"""Simulation session coordinator: start, pause, resume, speed, and history-preserving reset."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import ConflictError, DomainValidationError, NotFoundError
from backend.app.db.base import utc_now
from backend.app.db.models import (
    ACTIVE_SESSION_STATUSES,
    Machine,
    MachineLatestState,
    SimulationSession,
)
from backend.app.db.session import lock_for_update_if_supported
from backend.app.services.alert_engine import resolve_active_alerts_for_session


def _get_machine_or_404(db: Session, machine_code: str) -> Machine:
    machine = db.execute(
        select(Machine).where(Machine.machine_code == machine_code)
    ).scalar_one_or_none()
    if machine is None:
        raise NotFoundError(f"Machine '{machine_code}' not found.", code="machine_not_found")
    return machine


def _get_latest_session_locked(db: Session, machine_id: int) -> SimulationSession | None:
    stmt = (
        select(SimulationSession)
        .where(SimulationSession.machine_id == machine_id)
        .order_by(SimulationSession.run_number.desc())
        .limit(1)
    )
    return db.execute(lock_for_update_if_supported(stmt, db)).scalar_one_or_none()


def list_active_sessions(db: Session) -> list[tuple[SimulationSession, Machine]]:
    stmt = (
        select(SimulationSession, Machine)
        .join(Machine, Machine.id == SimulationSession.machine_id)
        .where(SimulationSession.status.in_(ACTIVE_SESSION_STATUSES))
        .order_by(Machine.machine_code.asc())
    )
    return list(db.execute(stmt).all())


def list_all_sessions(
    db: Session,
    status: str | None = None,
    active_only: bool = False,
) -> list[tuple[SimulationSession, Machine]]:
    stmt = select(SimulationSession, Machine).join(
        Machine, Machine.id == SimulationSession.machine_id
    )
    if active_only:
        stmt = stmt.where(SimulationSession.status.in_(ACTIVE_SESSION_STATUSES))
    elif status is not None:
        stmt = stmt.where(SimulationSession.status == status)
    stmt = stmt.order_by(Machine.machine_code.asc(), SimulationSession.run_number.desc())
    return list(db.execute(stmt).all())


def start_session(
    db: Session,
    machine_code: str,
    settings: Settings,
    interval_ms: int | None = None,
) -> SimulationSession:
    machine = _get_machine_or_404(db, machine_code)
    now = utc_now()
    try:
        session = _get_latest_session_locked(db, machine.id)
        if session is not None and session.status == "running":
            if interval_ms is not None:
                session.interval_ms = interval_ms
                session.updated_at = now
                db.commit()
                db.refresh(session)
            return session

        if session is not None and session.status == "completed":
            raise ConflictError(
                f"Session '{session.id}' for machine '{machine_code}' has completed its "
                "historical trajectory. Use reset to start a new run.",
                code="session_completed",
            )

        if session is not None and session.status in ("idle", "paused"):
            session.status = "running"
            if session.started_at is None:
                session.started_at = now
            session.paused_at = None
            if interval_ms is not None:
                session.interval_ms = interval_ms
            session.updated_at = now
        else:
            next_run = (session.run_number + 1) if session is not None else 1
            session = SimulationSession(
                machine_id=machine.id,
                run_number=next_run,
                status="running",
                current_cycle=0,
                max_available_cycle=machine.max_available_cycle,
                interval_ms=interval_ms or settings.sim_default_interval_ms,
                started_at=now,
                created_at=now,
                updated_at=now,
            )
            db.add(session)
            db.flush()

        state = db.get(MachineLatestState, machine.id)
        if state is not None:
            state.active_session_id = session.id
            state.session_status = session.status
            state.updated_at = now

        db.commit()
        db.refresh(session)
        return session
    except Exception:
        db.rollback()
        raise


def pause_session(db: Session, machine_code: str) -> SimulationSession:
    machine = _get_machine_or_404(db, machine_code)
    now = utc_now()
    try:
        session = _get_latest_session_locked(db, machine.id)
        if session is None or session.status != "running":
            current = session.status if session else "none"
            raise ConflictError(
                f"Cannot pause machine '{machine_code}': session status is '{current}'.",
                code="invalid_session_transition",
            )
        session.status = "paused"
        session.paused_at = now
        session.updated_at = now

        state = db.get(MachineLatestState, machine.id)
        if state is not None:
            state.session_status = "paused"
            state.updated_at = now

        db.commit()
        db.refresh(session)
        return session
    except Exception:
        db.rollback()
        raise


def resume_session(db: Session, machine_code: str) -> SimulationSession:
    machine = _get_machine_or_404(db, machine_code)
    now = utc_now()
    try:
        session = _get_latest_session_locked(db, machine.id)
        if session is None or session.status != "paused":
            current = session.status if session else "none"
            raise ConflictError(
                f"Cannot resume machine '{machine_code}': session status is '{current}'.",
                code="invalid_session_transition",
            )
        session.status = "running"
        session.paused_at = None
        session.updated_at = now

        state = db.get(MachineLatestState, machine.id)
        if state is not None:
            state.session_status = "running"
            state.updated_at = now

        db.commit()
        db.refresh(session)
        return session
    except Exception:
        db.rollback()
        raise


def update_session_speed(db: Session, machine_code: str, interval_ms: int) -> SimulationSession:
    if interval_ms < 100 or interval_ms > 60000:
        raise DomainValidationError("interval_ms must be between 100 and 60000.")
    machine = _get_machine_or_404(db, machine_code)
    now = utc_now()
    try:
        session = _get_latest_session_locked(db, machine.id)
        if session is None or session.status not in ACTIVE_SESSION_STATUSES:
            current = session.status if session else "none"
            raise ConflictError(
                f"Cannot update speed for machine '{machine_code}': session status is '{current}'.",
                code="invalid_session_transition",
            )
        session.interval_ms = interval_ms
        session.updated_at = now
        db.commit()
        db.refresh(session)
        return session
    except Exception:
        db.rollback()
        raise


def reset_session(
    db: Session,
    machine_code: str,
    settings: Settings,
    auto_start: bool = False,
    interval_ms: int | None = None,
) -> tuple[str | None, int, SimulationSession]:
    """Reset machine: resolve old active alerts, supersede old session, start fresh run."""
    machine = _get_machine_or_404(db, machine_code)
    now = utc_now()
    try:
        old_session = _get_latest_session_locked(db, machine.id)
        previous_session_id: str | None = None
        resolved_alert_count = 0
        next_run = 1

        max_run = db.execute(
            select(func.max(SimulationSession.run_number)).where(
                SimulationSession.machine_id == machine.id
            )
        ).scalar_one()
        if max_run is not None:
            next_run = int(max_run) + 1

        if old_session is not None and old_session.status != "superseded":
            previous_session_id = old_session.id
            resolved = resolve_active_alerts_for_session(
                db=db,
                session_id=old_session.id,
                resolved_cycle=old_session.current_cycle,
                reason="session_reset",
            )
            resolved_alert_count = len(resolved)
            old_session.status = "superseded"
            old_session.updated_at = now
            db.flush()

        new_status = "running" if auto_start else "idle"
        new_session = SimulationSession(
            machine_id=machine.id,
            run_number=next_run,
            status=new_status,
            current_cycle=0,
            max_available_cycle=machine.max_available_cycle,
            interval_ms=interval_ms
            or (old_session.interval_ms if old_session else settings.sim_default_interval_ms),
            started_at=now if auto_start else None,
            created_at=now,
            updated_at=now,
        )
        db.add(new_session)
        db.flush()

        state = db.get(MachineLatestState, machine.id)
        if state is None:
            state = MachineLatestState(machine_id=machine.id)
            db.add(state)
        state.active_session_id = new_session.id
        state.session_status = new_session.status
        state.current_cycle = None
        state.health_status = "idle_no_data"
        state.latest_predicted_rul = None
        state.latest_anomaly_flag = None
        state.latest_anomaly_score = None
        state.active_alert_count = 0
        state.consecutive_anomaly_count = 0
        state.updated_at = now

        db.commit()
        db.refresh(new_session)
        return previous_session_id, resolved_alert_count, new_session
    except Exception:
        db.rollback()
        raise
