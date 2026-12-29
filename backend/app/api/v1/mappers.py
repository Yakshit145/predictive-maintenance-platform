"""FastAPI v1 router helpers."""

from __future__ import annotations

from backend.app.db.base import ensure_utc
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
from backend.app.schemas import (
    AlertDTO,
    AnomalyDTO,
    DeviationDTO,
    MachineDTO,
    MachineStateDTO,
    ModelVersionDTO,
    PredictionDTO,
    ReadingDTO,
    SessionDTO,
)


def to_state_dto(state: MachineLatestState | None) -> MachineStateDTO | None:
    if state is None:
        return None
    return MachineStateDTO(
        machine_id=state.machine_id,
        active_session_id=state.active_session_id,
        session_status=state.session_status,
        current_cycle=state.current_cycle,
        health_status=state.health_status,
        latest_predicted_rul=state.latest_predicted_rul,
        latest_anomaly_flag=state.latest_anomaly_flag,
        latest_anomaly_score=state.latest_anomaly_score,
        active_alert_count=state.active_alert_count,
        consecutive_anomaly_count=state.consecutive_anomaly_count,
        updated_at=ensure_utc(state.updated_at),  # type: ignore[arg-type]
    )


def to_machine_dto(machine: Machine, state: MachineLatestState | None) -> MachineDTO:
    return MachineDTO(
        id=machine.id,
        machine_code=machine.machine_code,
        subset=machine.subset,
        source_split=machine.source_split,
        source_engine_id=machine.source_engine_id,
        max_available_cycle=machine.max_available_cycle,
        display_name=machine.display_name,
        created_at=ensure_utc(machine.created_at),  # type: ignore[arg-type]
        latest_state=to_state_dto(state),
    )


def to_session_dto(session: SimulationSession, machine: Machine | None = None) -> SessionDTO:
    return SessionDTO(
        id=session.id,
        machine_id=session.machine_id,
        machine_code=machine.machine_code if machine else None,
        source_engine_id=machine.source_engine_id if machine else None,
        run_number=session.run_number,
        status=session.status,
        current_cycle=session.current_cycle,
        max_available_cycle=session.max_available_cycle,
        interval_ms=session.interval_ms,
        last_error=session.last_error,
        started_at=ensure_utc(session.started_at),
        paused_at=ensure_utc(session.paused_at),
        completed_at=ensure_utc(session.completed_at),
        last_tick_at=ensure_utc(session.last_tick_at),
        created_at=ensure_utc(session.created_at),  # type: ignore[arg-type]
        updated_at=ensure_utc(session.updated_at),  # type: ignore[arg-type]
    )


def to_reading_dto(reading: SensorReading) -> ReadingDTO:
    return ReadingDTO(
        id=reading.id,
        session_id=reading.session_id,
        machine_id=reading.machine_id,
        cycle=reading.cycle,
        op_setting_1=reading.op_setting_1,
        op_setting_2=reading.op_setting_2,
        op_setting_3=reading.op_setting_3,
        sensors=reading.sensors_dict(),
        source=reading.source,
        ingested_at=ensure_utc(reading.ingested_at),  # type: ignore[arg-type]
    )


def to_prediction_dto(pred: Prediction, model_version: str | None = None) -> PredictionDTO:
    return PredictionDTO(
        id=pred.id,
        machine_id=pred.machine_id,
        session_id=pred.session_id,
        reading_id=pred.reading_id,
        model_version_id=pred.model_version_id,
        model_version=model_version,
        cycle=pred.cycle,
        predicted_rul=pred.predicted_rul,
        raw_predicted_rul=pred.raw_predicted_rul,
        health_status=pred.health_status,
        trigger_type=pred.trigger_type,
        inference_ms=pred.inference_ms,
        created_at=ensure_utc(pred.created_at),  # type: ignore[arg-type]
    )


def to_anomaly_dto(
    anom: AnomalyDetection,
    machine_code: str | None = None,
    model_version: str | None = None,
) -> AnomalyDTO:
    return AnomalyDTO(
        id=anom.id,
        machine_id=anom.machine_id,
        machine_code=machine_code,
        session_id=anom.session_id,
        reading_id=anom.reading_id,
        model_version_id=anom.model_version_id,
        model_version=model_version,
        cycle=anom.cycle,
        is_anomaly=anom.is_anomaly,
        anomaly_score=anom.anomaly_score,
        raw_model_score=anom.raw_model_score,
        threshold_used=anom.threshold_used,
        consecutive_anomaly_count=anom.consecutive_anomaly_count,
        top_deviations=[DeviationDTO(**d) for d in anom.top_deviations],
        trigger_type=anom.trigger_type,
        inference_ms=anom.inference_ms,
        created_at=ensure_utc(anom.created_at),  # type: ignore[arg-type]
    )


def to_alert_dto(alert: Alert) -> AlertDTO:
    return AlertDTO(
        id=alert.id,
        machine_id=alert.machine_id,
        session_id=alert.session_id,
        prediction_id=alert.prediction_id,
        anomaly_id=alert.anomaly_id,
        alert_type=alert.alert_type,
        severity=alert.severity,
        status=alert.status,
        title=alert.title,
        description=alert.description,
        operating_cycle=alert.operating_cycle,
        rule_snapshot=alert.rule_snapshot,
        is_acknowledged=alert.is_acknowledged,
        acknowledged_at=ensure_utc(alert.acknowledged_at),
        acknowledgement_note=alert.acknowledgement_note,
        resolved_at=ensure_utc(alert.resolved_at),
        resolved_cycle=alert.resolved_cycle,
        resolution_reason=alert.resolution_reason,
        created_at=ensure_utc(alert.created_at),  # type: ignore[arg-type]
    )


def to_model_version_dto(mv: ModelVersion) -> ModelVersionDTO:
    return ModelVersionDTO(
        id=mv.id,
        model_type=mv.model_type,
        subset=mv.subset,
        version=mv.version,
        algorithm=mv.algorithm,
        target_strategy=mv.target_strategy,
        feature_config=mv.feature_config,
        metrics=mv.metrics,
        artifact_path=mv.artifact_path,
        artifact_sha256=mv.artifact_sha256,
        is_active=mv.is_active,
        is_selected=mv.is_selected,
        notes=mv.notes,
        trained_at=ensure_utc(mv.trained_at),  # type: ignore[arg-type]
    )
