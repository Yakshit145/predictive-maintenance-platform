"""Pydantic v2 schemas for all FastAPI v1 requests and responses."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

REQUIRED_SENSOR_KEYS: frozenset[str] = frozenset(f"sensor_{i}" for i in range(1, 22))


def _validate_finite_sensors(sensors: dict[str, float]) -> dict[str, float]:
    keys = set(sensors.keys())
    missing = sorted(REQUIRED_SENSOR_KEYS - keys)
    extra = sorted(keys - REQUIRED_SENSOR_KEYS)
    if missing:
        raise ValueError(f"Missing sensor keys: {missing}")
    if extra:
        raise ValueError(f"Unexpected sensor keys: {extra}")
    out: dict[str, float] = {}
    for k, v in sensors.items():
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Sensor '{k}' must be a finite number.")
        out[k] = fv
    return out


def _validate_finite_float(value: float) -> float:
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError("Value must be finite.")
    return fv


class SensorPayloadBase(BaseModel):
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensors: dict[str, float]

    _check_op1 = field_validator("op_setting_1")(_validate_finite_float)
    _check_op2 = field_validator("op_setting_2")(_validate_finite_float)
    _check_op3 = field_validator("op_setting_3")(_validate_finite_float)
    _check_sensors = field_validator("sensors")(_validate_finite_sensors)


class HistoricalReadingItem(SensorPayloadBase):
    cycle: int | None = Field(default=None, ge=1)


class SensorReadingIngestRequest(SensorPayloadBase):
    machine_code: str = Field(..., min_length=1, max_length=32)
    session_id: str = Field(..., min_length=1, max_length=36)
    cycle: int = Field(..., ge=1)
    source: str = Field(default="simulator", max_length=20)


class ManualPredictRequest(BaseModel):
    session_id: str | None = None
    evaluate_alerts: bool = False


class WhatIfPredictRequest(SensorPayloadBase):
    subset: str = Field(default="FD001", max_length=16)
    recent_history: list[HistoricalReadingItem] | None = None
    context_machine_code: str | None = Field(default=None, max_length=32)
    context_session_id: str | None = Field(default=None, max_length=36)
    allow_approximation: bool = False


class StartSessionRequest(BaseModel):
    interval_ms: int | None = Field(default=None, ge=100, le=60000)


class ResetSessionRequest(BaseModel):
    auto_start: bool = False
    interval_ms: int | None = Field(default=None, ge=100, le=60000)


class UpdateSpeedRequest(BaseModel):
    interval_ms: int = Field(..., ge=100, le=60000)


class AcknowledgeAlertRequest(BaseModel):
    note: str | None = Field(default=None, max_length=300)


# --- Response DTOs ---


class MachineStateDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    machine_id: int
    active_session_id: str | None
    session_status: str
    current_cycle: int | None
    health_status: str
    latest_predicted_rul: float | None
    latest_anomaly_flag: bool | None
    latest_anomaly_score: float | None
    active_alert_count: int
    consecutive_anomaly_count: int
    updated_at: datetime


class MachineDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_code: str
    subset: str
    source_split: str
    source_engine_id: int
    max_available_cycle: int
    display_name: str
    created_at: datetime
    latest_state: MachineStateDTO | None = None


class SessionDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    machine_id: int
    machine_code: str | None = None
    source_engine_id: int | None = None
    run_number: int
    status: str
    current_cycle: int
    max_available_cycle: int
    interval_ms: int
    last_error: str | None
    started_at: datetime | None
    paused_at: datetime | None
    completed_at: datetime | None
    last_tick_at: datetime | None
    created_at: datetime
    updated_at: datetime


class ReadingDTO(BaseModel):
    id: int
    session_id: str
    machine_id: int
    cycle: int
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensors: dict[str, float]
    source: str
    ingested_at: datetime


class PredictionDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    session_id: str
    reading_id: int
    model_version_id: int
    model_version: str | None = None
    cycle: int
    predicted_rul: float
    raw_predicted_rul: float
    health_status: str
    trigger_type: str
    inference_ms: float
    created_at: datetime


class DeviationDTO(BaseModel):
    sensor: str
    value: float
    baseline_mean: float
    baseline_std: float
    z_score: float


class AnomalyDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    machine_code: str | None = None
    session_id: str
    reading_id: int
    model_version_id: int
    model_version: str | None = None
    cycle: int
    is_anomaly: bool
    anomaly_score: float
    raw_model_score: float
    threshold_used: float
    consecutive_anomaly_count: int | None
    top_deviations: list[DeviationDTO]
    trigger_type: str
    inference_ms: float
    created_at: datetime


class AlertDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    session_id: str
    prediction_id: int | None
    anomaly_id: int | None
    alert_type: str
    severity: str
    status: str
    title: str
    description: str
    operating_cycle: int
    rule_snapshot: dict[str, Any]
    is_acknowledged: bool
    acknowledged_at: datetime | None
    acknowledgement_note: str | None
    resolved_at: datetime | None
    resolved_cycle: int | None
    resolution_reason: str | None
    created_at: datetime


class ModelVersionDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_type: str
    subset: str
    version: str
    algorithm: str
    target_strategy: str | None
    feature_config: dict[str, Any]
    metrics: dict[str, Any]
    artifact_path: str
    artifact_sha256: str
    is_active: bool
    is_selected: bool
    notes: str | None
    trained_at: datetime


class OfflineEvaluationDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    engine_id: int
    cycle: int
    actual_rul: float
    predicted_rul: float
    residual: float


class DashboardOverviewDTO(BaseModel):
    total_machines: int
    idle_no_data: int
    healthy: int
    warning: int
    critical: int
    anomaly_flagged: int
    active_alerts: int
    critical_alerts: int
    machines_with_predictions: int
    avg_predicted_rul: float | None


class BenchmarkMetricBlockDTO(BaseModel):
    n_samples: int
    mae: float
    rmse: float
    r2: float
    nasa_phm_score: float
    nasa_phm_mean: float


class RulBenchmarkCandidateDTO(BaseModel):
    candidate_id: str
    algorithm: str
    target_strategy: str
    feature_mode: str
    window_size: int
    params: dict[str, Any]
    n_splits: int
    avg_dropped_columns: float
    fold_rmse_mean: float
    fold_rmse_std: float
    fold_near_eol_rmse_mean: float
    fold_near_eol_rmse_std: float
    overall_uncapped: BenchmarkMetricBlockDTO
    near_eol_le_125: BenchmarkMetricBlockDTO
    is_selected: bool


class RulBenchmarkSelectionDTO(BaseModel):
    selected_model_version: str | None = None
    selected_candidate_id: str | None = None
    selection_rationale: str | None = None
    test_set_used_during_selection: bool | None = None
    selection_source: str | None = None
    selection_verified_in_benchmark: bool = False


class RulBenchmarkResponseDTO(BaseModel):
    subset: str
    source_report: str
    evaluation_scope: str
    n_splits: int
    rul_cap_cycles: int | None
    evaluation_note: str
    sort_by: str
    candidate_count: int
    selection: RulBenchmarkSelectionDTO
    unavailable_fields: list[str]
    candidates: list[RulBenchmarkCandidateDTO]
    isolation_note: str
