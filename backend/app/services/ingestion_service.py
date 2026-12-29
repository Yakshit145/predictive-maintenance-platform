"""Transactional ingestion, manual re-run, and read-only what-if orchestration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ConflictError,
    DomainValidationError,
    NotFoundError,
)
from backend.app.db.base import utc_now
from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    Machine,
    MachineLatestState,
    ModelVersion,
    Prediction,
    SensorReading,
    SimulationSession,
)
from backend.app.db.session import fetch_locked_row
from backend.app.services.alert_engine import (
    count_active_alerts_for_machine,
    evaluate_anomaly_alerts,
    evaluate_rul_alerts,
    get_latest_auto_consecutive_count,
)
from backend.app.services.anomaly_service import detect_anomaly_for_history
from backend.app.services.model_loader import ModelManager
from backend.app.services.rul_service import (
    WhatIfRulResult,
    predict_rul_from_history,
    predict_rul_what_if,
)

logger = logging.getLogger(__name__)


@dataclass
class IngestionOutcome:
    reading: SensorReading
    prediction: Prediction
    anomaly: AnomalyDetection
    alerts_created: list[Alert]
    alerts_resolved: list[Alert]
    session_status: str


@dataclass
class ManualRerunOutcome:
    prediction: Prediction
    anomaly: AnomalyDetection
    alerts_created: list[Alert]
    alerts_resolved: list[Alert]
    alerts_evaluated: bool


@dataclass
class WhatIfOutcome:
    rul_result: WhatIfRulResult
    anomaly_flag: bool
    anomaly_score: float
    raw_model_score: float
    threshold_used: float
    top_deviations: list[dict[str, Any]]
    anomaly_model_version: str


def _get_active_model_version(
    db: Session, model_type: str, subset: str, version: str
) -> ModelVersion:
    mv = db.execute(
        select(ModelVersion).where(
            ModelVersion.model_type == model_type,
            ModelVersion.subset == subset,
            ModelVersion.version == version,
        )
    ).scalar_one_or_none()
    if mv is None:
        raise DomainValidationError(
            f"Model version metadata not registered in DB: {model_type}/{subset}/{version}. "
            "Run database seed first.",
            code="model_version_not_registered",
        )
    return mv


def _load_causal_history_df(
    db: Session,
    session_id: str,
    up_to_cycle: int,
    max_rows: int | None = None,
) -> pd.DataFrame:
    stmt = (
        select(SensorReading)
        .where(
            SensorReading.session_id == session_id,
            SensorReading.cycle <= up_to_cycle,
        )
        .order_by(SensorReading.cycle.desc())
    )
    if max_rows is not None and max_rows > 0:
        stmt = stmt.limit(max_rows)
    rows = db.execute(stmt).scalars().all()
    if not rows:
        return pd.DataFrame()
    ordered = list(reversed(rows))
    return pd.DataFrame([r.to_feature_dict() for r in ordered])


def _apply_sensor_values(reading: SensorReading, payload: dict[str, Any]) -> None:
    reading.op_setting_1 = float(payload["op_setting_1"])
    reading.op_setting_2 = float(payload["op_setting_2"])
    reading.op_setting_3 = float(payload["op_setting_3"])
    sensors = payload["sensors"]
    for idx in range(1, 22):
        key = f"sensor_{idx}"
        setattr(reading, key, float(sensors[key]))


def ingest_sensor_reading(
    db: Session,
    payload: dict[str, Any],
    model_manager: ModelManager,
    settings: Settings,
) -> IngestionOutcome:
    """Process one incoming sensor observation atomically (full rollback on any error)."""
    rul_bundle = model_manager.require_rul_bundle()
    anom_bundle = model_manager.require_anomaly_bundle()

    machine_code: str = payload["machine_code"]
    session_id: str = payload["session_id"]
    cycle: int = int(payload["cycle"])

    try:
        machine = db.execute(
            select(Machine).where(Machine.machine_code == machine_code)
        ).scalar_one_or_none()
        if machine is None:
            raise NotFoundError(f"Machine '{machine_code}' not found.", code="machine_not_found")

        # Row-lock session on PostgreSQL to serialize concurrent ticks/pause/reset.
        session = fetch_locked_row(db, SimulationSession, SimulationSession.id == session_id)
        if session is None:
            raise NotFoundError(
                f"Simulation session '{session_id}' not found.", code="session_not_found"
            )

        # Service-layer composite integrity check (DB composite FK backs this up).
        if session.machine_id != machine.id:
            raise ConflictError(
                f"Session '{session_id}' does not belong to machine '{machine_code}'.",
                code="machine_session_mismatch",
            )

        if session.status != "running":
            raise ConflictError(
                f"Session '{session_id}' is '{session.status}', expected 'running'.",
                code="session_not_running",
                details={"session_id": session_id, "status": session.status},
            )

        existing_dup = db.execute(
            select(SensorReading.id).where(
                SensorReading.session_id == session_id,
                SensorReading.cycle == cycle,
            )
        ).scalar_one_or_none()
        if existing_dup is not None:
            raise ConflictError(
                f"Cycle {cycle} has already been ingested for session '{session_id}'.",
                code="duplicate_cycle",
                details={"session_id": session_id, "cycle": cycle},
            )

        expected_cycle = session.current_cycle + 1
        if cycle != expected_cycle:
            raise ConflictError(
                f"Out-of-order cycle {cycle} for session '{session_id}'; "
                f"expected {expected_cycle}.",
                code="out_of_order_cycle",
                details={
                    "session_id": session_id,
                    "cycle": cycle,
                    "expected_cycle": expected_cycle,
                },
            )

        if cycle > session.max_available_cycle:
            raise DomainValidationError(
                f"Cycle {cycle} exceeds max_available_cycle ({session.max_available_cycle}).",
                code="cycle_out_of_range",
            )

        rul_mv = _get_active_model_version(db, "rul_regressor", machine.subset, rul_bundle.version)
        anom_mv = _get_active_model_version(
            db, "anomaly_detector", machine.subset, anom_bundle.version
        )

        now = utc_now()
        reading = SensorReading(
            session_id=session.id,
            machine_id=machine.id,
            cycle=cycle,
            source=str(payload.get("source", "simulator")),
            ingested_at=now,
        )
        _apply_sensor_values(reading, payload)
        db.add(reading)
        db.flush()

        # Load strictly causal history inside the SAME session (<= current cycle).
        max_needed = max(rul_bundle.feature_spec.window_size, anom_bundle.feature_spec.window_size)
        history_df = _load_causal_history_df(
            db, session_id=session.id, up_to_cycle=cycle, max_rows=max_needed
        )

        rul_res = predict_rul_from_history(history_df, bundle=rul_bundle, settings=settings)
        prediction = Prediction(
            machine_id=machine.id,
            session_id=session.id,
            reading_id=reading.id,
            model_version_id=rul_mv.id,
            cycle=cycle,
            predicted_rul=rul_res.predicted_rul,
            raw_predicted_rul=rul_res.raw_predicted_rul,
            health_status=rul_res.health_status,
            trigger_type="auto_ingest",
            inference_ms=rul_res.inference_ms,
            created_at=now,
        )
        db.add(prediction)
        db.flush()

        # Compute automatic streak strictly from prior auto_ingest detections.
        prev_streak = get_latest_auto_consecutive_count(db, session.id)
        anom_res = detect_anomaly_for_history(history_df, bundle=anom_bundle, settings=settings)
        next_streak = prev_streak + 1 if anom_res.is_anomaly else 0

        anomaly = AnomalyDetection(
            machine_id=machine.id,
            session_id=session.id,
            reading_id=reading.id,
            model_version_id=anom_mv.id,
            cycle=cycle,
            is_anomaly=anom_res.is_anomaly,
            anomaly_score=anom_res.anomaly_score,
            raw_model_score=anom_res.raw_model_score,
            threshold_used=anom_res.threshold_used,
            consecutive_anomaly_count=next_streak,
            top_deviations=anom_res.top_deviations,
            trigger_type="auto_ingest",
            inference_ms=anom_res.inference_ms,
            created_at=now,
        )
        db.add(anomaly)
        db.flush()

        rul_alerts = evaluate_rul_alerts(db, prediction=prediction, settings=settings)
        anom_alerts = evaluate_anomaly_alerts(
            db,
            detection=anomaly,
            effective_consecutive_count=next_streak,
            settings=settings,
        )
        alerts_created = [*rul_alerts.created, *anom_alerts.created]
        alerts_resolved = [*rul_alerts.resolved, *anom_alerts.resolved]
        db.flush()

        # Advance session cursor and auto-complete at end of historical trajectory.
        session.current_cycle = cycle
        session.last_tick_at = now
        session.updated_at = now
        if cycle >= session.max_available_cycle:
            session.status = "completed"
            session.completed_at = now

        latest_state = db.get(MachineLatestState, machine.id)
        if latest_state is None:
            latest_state = MachineLatestState(machine_id=machine.id)
            db.add(latest_state)
        latest_state.active_session_id = session.id
        latest_state.session_status = session.status
        latest_state.current_cycle = cycle
        latest_state.health_status = prediction.health_status
        latest_state.latest_predicted_rul = prediction.predicted_rul
        latest_state.latest_anomaly_flag = anomaly.is_anomaly
        latest_state.latest_anomaly_score = anomaly.anomaly_score
        latest_state.consecutive_anomaly_count = next_streak
        latest_state.active_alert_count = count_active_alerts_for_machine(db, machine.id)
        latest_state.updated_at = now

        db.commit()
        db.refresh(reading)
        db.refresh(prediction)
        db.refresh(anomaly)
        for alert in alerts_created:
            db.refresh(alert)

        logger.info(
            "Ingested sensor reading",
            extra={
                "event": "sensor_ingested",
                "machine_code": machine.machine_code,
                "session_id": session.id,
                "cycle": cycle,
            },
        )
        return IngestionOutcome(
            reading=reading,
            prediction=prediction,
            anomaly=anomaly,
            alerts_created=alerts_created,
            alerts_resolved=alerts_resolved,
            session_status=session.status,
        )
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Database integrity constraint rejected observation ingestion.",
            code="integrity_conflict",
            details={"reason": str(exc.orig)},
        ) from exc
    except Exception:
        db.rollback()
        raise


def manual_rerun_prediction(
    db: Session,
    machine_code: str,
    model_manager: ModelManager,
    settings: Settings,
    session_id: str | None = None,
    evaluate_alerts: bool = False,
) -> ManualRerunOutcome:
    """Re-run active models on latest persisted reading without mutating automatic streaks."""
    rul_bundle = model_manager.require_rul_bundle()
    anom_bundle = model_manager.require_anomaly_bundle()

    machine = db.execute(
        select(Machine).where(Machine.machine_code == machine_code)
    ).scalar_one_or_none()
    if machine is None:
        raise NotFoundError(f"Machine '{machine_code}' not found.", code="machine_not_found")

    try:
        if session_id is not None:
            session = db.get(SimulationSession, session_id)
            if session is None:
                raise NotFoundError(
                    f"Simulation session '{session_id}' not found.", code="session_not_found"
                )
            if session.machine_id != machine.id:
                raise ConflictError(
                    f"Session '{session_id}' does not belong to machine '{machine_code}'.",
                    code="machine_session_mismatch",
                )
        else:
            state = db.get(MachineLatestState, machine.id)
            session = (
                db.get(SimulationSession, state.active_session_id)
                if state and state.active_session_id
                else None
            )
            if session is None:
                raise DomainValidationError(
                    f"No session available for machine '{machine_code}'.",
                    code="no_session_found",
                )

        latest_reading = db.execute(
            select(SensorReading)
            .where(SensorReading.session_id == session.id)
            .order_by(SensorReading.cycle.desc())
            .limit(1)
        ).scalar_one_or_none()
        if latest_reading is None:
            raise DomainValidationError(
                f"Machine '{machine_code}' has no persisted sensor readings in session "
                f"'{session.id}' to re-run predictions on.",
                code="no_readings_available",
            )

        rul_mv = _get_active_model_version(db, "rul_regressor", machine.subset, rul_bundle.version)
        anom_mv = _get_active_model_version(
            db, "anomaly_detector", machine.subset, anom_bundle.version
        )

        max_needed = max(rul_bundle.feature_spec.window_size, anom_bundle.feature_spec.window_size)
        history_df = _load_causal_history_df(
            db,
            session_id=session.id,
            up_to_cycle=latest_reading.cycle,
            max_rows=max_needed,
        )
        now = utc_now()

        rul_res = predict_rul_from_history(history_df, bundle=rul_bundle, settings=settings)
        prediction = Prediction(
            machine_id=machine.id,
            session_id=session.id,
            reading_id=latest_reading.id,
            model_version_id=rul_mv.id,
            cycle=latest_reading.cycle,
            predicted_rul=rul_res.predicted_rul,
            raw_predicted_rul=rul_res.raw_predicted_rul,
            health_status=rul_res.health_status,
            trigger_type="manual_rerun",
            inference_ms=rul_res.inference_ms,
            created_at=now,
        )
        db.add(prediction)
        db.flush()

        anom_res = detect_anomaly_for_history(history_df, bundle=anom_bundle, settings=settings)
        # Keep consecutive_anomaly_count NULL on manual_rerun rows!
        anomaly = AnomalyDetection(
            machine_id=machine.id,
            session_id=session.id,
            reading_id=latest_reading.id,
            model_version_id=anom_mv.id,
            cycle=latest_reading.cycle,
            is_anomaly=anom_res.is_anomaly,
            anomaly_score=anom_res.anomaly_score,
            raw_model_score=anom_res.raw_model_score,
            threshold_used=anom_res.threshold_used,
            consecutive_anomaly_count=None,
            top_deviations=anom_res.top_deviations,
            trigger_type="manual_rerun",
            inference_ms=anom_res.inference_ms,
            created_at=now,
        )
        db.add(anomaly)
        db.flush()

        alerts_created: list[Alert] = []
        alerts_resolved: list[Alert] = []
        if evaluate_alerts:
            # Explicit override only: read existing auto_ingest streak WITHOUT incrementing it.
            existing_streak = get_latest_auto_consecutive_count(db, session.id)
            rul_outcome = evaluate_rul_alerts(db, prediction=prediction, settings=settings)
            anom_outcome = evaluate_anomaly_alerts(
                db,
                detection=anomaly,
                effective_consecutive_count=existing_streak,
                settings=settings,
            )
            alerts_created = [*rul_outcome.created, *anom_outcome.created]
            alerts_resolved = [*rul_outcome.resolved, *anom_outcome.resolved]
            db.flush()

            latest_state = db.get(MachineLatestState, machine.id)
            if latest_state is not None and latest_state.active_session_id == session.id:
                latest_state.active_alert_count = count_active_alerts_for_machine(db, machine.id)
                latest_state.updated_at = now

        db.commit()
        db.refresh(prediction)
        db.refresh(anomaly)
        for alert in alerts_created:
            db.refresh(alert)

        return ManualRerunOutcome(
            prediction=prediction,
            anomaly=anomaly,
            alerts_created=alerts_created,
            alerts_resolved=alerts_resolved,
            alerts_evaluated=evaluate_alerts,
        )
    except Exception:
        db.rollback()
        raise


def _payload_to_feature_row(payload: dict[str, Any], engine_id: int, cycle: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        "engine_id": engine_id,
        "cycle": cycle,
        "op_setting_1": float(payload["op_setting_1"]),
        "op_setting_2": float(payload["op_setting_2"]),
        "op_setting_3": float(payload["op_setting_3"]),
    }
    sensors = payload["sensors"]
    for idx in range(1, 22):
        col = f"sensor_{idx}"
        row[col] = float(sensors[col])
    return row


def run_what_if_prediction(
    db: Session,
    payload: dict[str, Any],
    model_manager: ModelManager,
    settings: Settings,
) -> WhatIfOutcome:
    """Read-only custom what-if prediction: ZERO DB writes, ZERO alerts, NO fabricated history."""
    rul_bundle = model_manager.require_rul_bundle()
    anom_bundle = model_manager.require_anomaly_bundle()

    prior_rows: list[dict[str, Any]] = []
    recent_history = payload.get("recent_history")
    context_machine_code = payload.get("context_machine_code")
    context_session_id = payload.get("context_session_id")
    allow_approximation = bool(payload.get("allow_approximation", False))

    if recent_history and context_machine_code:
        raise DomainValidationError(
            "Provide either 'recent_history' or 'context_machine_code', not both.",
            code="mutually_exclusive_context",
        )

    if context_session_id and not context_machine_code:
        raise DomainValidationError(
            "'context_session_id' requires 'context_machine_code'.",
            code="invalid_context_reference",
        )

    engine_key = 0
    current_cycle = 1
    if context_machine_code:
        machine = db.execute(
            select(Machine).where(Machine.machine_code == context_machine_code)
        ).scalar_one_or_none()
        if machine is None:
            raise NotFoundError(
                f"Context machine '{context_machine_code}' not found.",
                code="machine_not_found",
            )
        if context_session_id:
            session = db.get(SimulationSession, context_session_id)
            if session is None:
                raise NotFoundError(
                    f"Context session '{context_session_id}' not found.",
                    code="session_not_found",
                )
            if session.machine_id != machine.id:
                raise ConflictError(
                    f"Context session '{context_session_id}' does not belong to "
                    f"machine '{context_machine_code}'.",
                    code="machine_session_mismatch",
                )
        else:
            state = db.get(MachineLatestState, machine.id)
            session = (
                db.get(SimulationSession, state.active_session_id)
                if state and state.active_session_id
                else None
            )
        if session is not None:
            window_needed = max(
                rul_bundle.feature_spec.window_size,
                anom_bundle.feature_spec.window_size,
            )
            if window_needed > 1:
                hist_rows = (
                    db.execute(
                        select(SensorReading)
                        .where(SensorReading.session_id == session.id)
                        .order_by(SensorReading.cycle.desc())
                        .limit(window_needed - 1)
                    )
                    .scalars()
                    .all()
                )
                prior_rows = [r.to_feature_dict() for r in reversed(hist_rows)]
                if prior_rows:
                    engine_key = int(prior_rows[0]["engine_id"])
                    current_cycle = int(prior_rows[-1]["cycle"]) + 1
    elif recent_history:
        provided_flags = [item.get("cycle") is not None for item in recent_history]
        if any(provided_flags) and not all(provided_flags):
            raise DomainValidationError(
                "'recent_history' items must either all specify an explicit 'cycle' "
                "or all omit 'cycle'. Mixed explicit/omitted cycle values are not allowed.",
                code="invalid_history_cycles",
            )
        if all(provided_flags):
            for item in recent_history:
                prior_rows.append(
                    _payload_to_feature_row(item, engine_id=engine_key, cycle=int(item["cycle"]))
                )
            cycles = [int(r["cycle"]) for r in prior_rows]
            if cycles != sorted(cycles) or len(cycles) != len(set(cycles)):
                raise DomainValidationError(
                    "'recent_history' cycles must be strictly ascending and unique.",
                    code="invalid_history_order",
                )
            current_cycle = cycles[-1] + 1
        else:
            for idx, item in enumerate(recent_history, start=1):
                prior_rows.append(_payload_to_feature_row(item, engine_id=engine_key, cycle=idx))
            current_cycle = len(prior_rows) + 1

    current_row = _payload_to_feature_row(payload, engine_id=engine_key, cycle=current_cycle)
    rul_res = predict_rul_what_if(
        current_row=current_row,
        prior_history_rows=prior_rows,
        bundle=rul_bundle,
        settings=settings,
        allow_approximation=allow_approximation,
    )

    anom_history_df = pd.DataFrame([*prior_rows, current_row])
    anom_res = detect_anomaly_for_history(
        history_df=anom_history_df,
        bundle=anom_bundle,
        settings=settings,
    )

    return WhatIfOutcome(
        rul_result=rul_res,
        anomaly_flag=anom_res.is_anomaly,
        anomaly_score=anom_res.anomaly_score,
        raw_model_score=anom_res.raw_model_score,
        threshold_used=anom_res.threshold_used,
        top_deviations=anom_res.top_deviations,
        anomaly_model_version=anom_res.model_version,
    )
