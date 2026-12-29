"""Strict Pydantic v2 schemas for read-only AI Maintenance Assistant tools (Phase E5.2).

All input schemas reject extra/unknown fields, validate codes/UUIDs, and enforce strict
upper bounds. All output schemas are explicit allowlists (never ORM objects, never raw
actual RUL fields on live machine tools).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_MACHINE_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,35}$")
_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{7,63}$")


def validate_conversation_id(value: str) -> str:
    cleaned = value.strip()
    if not _CONVERSATION_ID_RE.fullmatch(cleaned):
        raise ValueError("conversation_id must be 8-64 alphanumeric, '-' or '_' characters.")
    return cleaned


def _check_machine_code(value: str) -> str:
    cleaned = value.strip()
    if not _MACHINE_CODE_RE.fullmatch(cleaned):
        raise ValueError(
            "machine_code must contain only alphanumeric characters, '-' or '_' (max 32 chars)."
        )
    return cleaned


def _check_optional_session_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _SESSION_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "session_id must contain only alphanumeric characters, '-' or '_' (max 36 chars)."
        )
    return cleaned


class _StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _StrictOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Tool Input Schemas
# ---------------------------------------------------------------------------


class FleetOverviewInput(_StrictInput):
    """No arguments required; bounded fleet summary."""


class MachineStatusInput(_StrictInput):
    machine_code: str = Field(..., min_length=1, max_length=32)

    _validate_code = field_validator("machine_code")(_check_machine_code)


class MachinePredictionsInput(_StrictInput):
    machine_code: str = Field(..., min_length=1, max_length=32)
    session_id: str | None = Field(default=None, max_length=36)
    limit: int = Field(default=10, ge=1, le=30)

    _validate_code = field_validator("machine_code")(_check_machine_code)
    _validate_sess = field_validator("session_id")(_check_optional_session_id)


class MachineReadingsInput(_StrictInput):
    machine_code: str = Field(..., min_length=1, max_length=32)
    session_id: str | None = Field(default=None, max_length=36)
    limit: int = Field(default=5, ge=1, le=10)

    _validate_code = field_validator("machine_code")(_check_machine_code)
    _validate_sess = field_validator("session_id")(_check_optional_session_id)


class MachineAnomaliesInput(_StrictInput):
    machine_code: str = Field(..., min_length=1, max_length=32)
    session_id: str | None = Field(default=None, max_length=36)
    only_flagged: bool = True
    limit: int = Field(default=5, ge=1, le=20)

    _validate_code = field_validator("machine_code")(_check_machine_code)
    _validate_sess = field_validator("session_id")(_check_optional_session_id)


class MachineAlertsInput(_StrictInput):
    machine_code: str | None = Field(default=None, max_length=32)
    status: Literal["active", "resolved"] | None = None
    limit: int = Field(default=15, ge=1, le=30)

    @field_validator("machine_code")
    @classmethod
    def _validate_opt_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_machine_code(value)


class ModelMetadataInput(_StrictInput):
    """No arguments required; returns active frozen model metadata."""


class ModelEvaluationInput(_StrictInput):
    scope: Literal["cv_benchmark", "official_last_cycle", "diagnostic_summary"]


class SearchDocsInput(_StrictInput):
    query: str = Field(..., min_length=2, max_length=300)
    max_sections: int = Field(default=3, ge=1, le=3)


# ---------------------------------------------------------------------------
# Tool Output Schemas (Explicit Allowlists — Zero Raw actual_rul on Live Tools)
# ---------------------------------------------------------------------------


class AttentionMachineSummary(_StrictOutput):
    machine_code: str
    operational_status: str
    health_status: str
    current_cycle: int | None
    predicted_rul: float | None
    anomaly_flag: bool | None
    active_alert_count: int


class FleetOverviewOutput(_StrictOutput):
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
    session_status_counts: dict[str, int]
    attention_machines: list[AttentionMachineSummary]
    disclaimer: str


class MachineStatusOutput(_StrictOutput):
    machine_code: str
    subset: str
    source_engine_id: int
    max_available_cycle: int
    operational_status: str
    session_id: str | None
    session_run_number: int | None
    session_status: str
    current_cycle: int | None
    health_status: str
    latest_predicted_rul: float | None
    latest_anomaly_flag: bool | None
    latest_anomaly_score: float | None
    active_alert_count: int
    consecutive_anomaly_count: int
    updated_at: datetime | None
    disclaimer: str


class PredictionEntry(_StrictOutput):
    cycle: int
    predicted_rul: float
    health_status: str
    trigger_type: str
    model_version: str
    created_at: datetime | None


class MachinePredictionsOutput(_StrictOutput):
    machine_code: str
    session_id: str | None
    total_available: int
    returned_count: int
    prediction_delta_latest_vs_prev: float | None
    delta_note: str | None
    items: list[PredictionEntry]
    disclaimer: str


class ReadingEntry(_StrictOutput):
    cycle: int
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensors: dict[str, float]
    source: str
    ingested_at: datetime | None


class MachineReadingsOutput(_StrictOutput):
    machine_code: str
    session_id: str | None
    returned_count: int
    items: list[ReadingEntry]
    unit_note: str


class DeviationProxyEntry(_StrictOutput):
    sensor: str
    value: float
    baseline_mean: float
    baseline_std: float
    z_score: float


class AnomalyEntry(_StrictOutput):
    cycle: int
    is_anomaly: bool
    anomaly_score: float
    threshold_used: float
    consecutive_anomaly_count: int | None
    trigger_type: str
    model_version: str
    top_deviations: list[DeviationProxyEntry]
    created_at: datetime | None


class MachineAnomaliesOutput(_StrictOutput):
    machine_code: str
    session_id: str | None
    only_flagged: bool
    total_available: int
    returned_count: int
    explanation_method: str
    items: list[AnomalyEntry]
    disclaimer: str


class AlertEntry(_StrictOutput):
    id: int
    machine_code: str
    session_id: str
    alert_type: str
    severity: str
    status: str
    operating_cycle: int
    title: str
    is_acknowledged: bool
    resolution_reason: str | None
    created_at: datetime | None
    resolved_at: datetime | None


class MachineAlertsOutput(_StrictOutput):
    machine_code_filter: str | None
    status_filter: str | None
    total_available: int
    returned_count: int
    items: list[AlertEntry]
    read_only_note: str


class ModelMetadataOutput(_StrictOutput):
    rul_model_version: str | None
    rul_algorithm: str | None
    rul_feature_mode: str | None
    rul_feature_count: int | None
    rul_requires_temporal_history: bool | None
    rul_cap_cycles: int | None
    anomaly_model_version: str | None
    anomaly_algorithm: str | None
    anomaly_feature_count: int | None
    anomaly_threshold: float | None
    anomaly_score_direction: str | None
    health_thresholds: dict[str, Any]
    limitations: list[str]


class ModelEvaluationOutput(_StrictOutput):
    scope: str
    offline_evaluation_only: bool
    model_version: str | None
    aggregate_metrics: dict[str, Any]
    scope_note: str
    limitations: list[str]


class DocExcerptEntry(_StrictOutput):
    document: str
    section_heading: str
    excerpt: str
    score: float


class SearchDocsOutput(_StrictOutput):
    query: str
    returned_count: int
    items: list[DocExcerptEntry]
    trust_notice: str


class ToolExecutionError(_StrictOutput):
    error_code: str
    message: str


class ToolDescriptor(_StrictOutput):
    name: str
    description: str
    read_only: bool = True
    input_schema: dict[str, Any]


# ---------------------------------------------------------------------------
# Phase E5.3 — Provider Abstraction & Grounded Orchestration Schemas
# ---------------------------------------------------------------------------

AssistantResponseStatus = Literal[
    "success",
    "provider_disabled",
    "insufficient_evidence",
    "provider_error",
    "configuration_error",
]


class EvidenceRecord(_StrictOutput):
    """Backend-owned trusted evidence record linked to an actual tool/doc result."""

    evidence_id: str = Field(..., min_length=2, max_length=16)
    tool_name: str = Field(..., min_length=1, max_length=64)
    summary: str = Field(..., min_length=1, max_length=400)
    data: dict[str, Any]
    untrusted_reference: bool = False


class AssistantQuestionInput(_StrictInput):
    """Internal service input for grounded question answering (no HTTP route in E5.3)."""

    question: str = Field(..., min_length=2, max_length=2000)
    machine_code: str | None = Field(default=None, max_length=32)
    session_id: str | None = Field(default=None, max_length=36)

    @field_validator("machine_code")
    @classmethod
    def _validate_opt_machine(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_machine_code(value)

    _validate_sess = field_validator("session_id")(_check_optional_session_id)


class AssistantAnswerResponse(_StrictOutput):
    """Stable response contract returned by the assistant orchestration service."""

    status: AssistantResponseStatus
    answer: str
    provider: str
    model: str | None
    evidence: list[EvidenceRecord]
    limitations: list[str]
    error_code: str | None = None


# ---------------------------------------------------------------------------
# Phase E5.4 — Authenticated Assistant API & Conversation Context Schemas
# ---------------------------------------------------------------------------


class AssistantStatusResponse(_StrictOutput):
    """Safe runtime capability metadata (never exposes secrets or base URLs)."""

    enabled: bool
    provider: str
    configured: bool
    model: str | None
    max_question_chars: int
    max_conversation_turns: int
    conversation_ttl_s: int
    rate_limit_per_min: int


class AssistantChatRequest(_StrictInput):
    """Strict authenticated chat payload (forbids user_id, role, history, system_prompt)."""

    question: str = Field(..., min_length=2, max_length=2000)
    conversation_id: str | None = Field(default=None, min_length=8, max_length=64)
    machine_code: str | None = Field(default=None, max_length=32)
    session_id: str | None = Field(default=None, max_length=36)

    @field_validator("conversation_id")
    @classmethod
    def _validate_opt_conv(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return validate_conversation_id(cleaned)

    @field_validator("machine_code")
    @classmethod
    def _validate_opt_machine(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_machine_code(value)

    _validate_sess = field_validator("session_id")(_check_optional_session_id)


class AssistantChatResponse(_StrictOutput):
    """Authenticated multi-turn chat response extending E5.3 answer fields."""

    conversation_id: str
    status: AssistantResponseStatus
    answer: str
    provider: str
    model: str | None
    evidence: list[EvidenceRecord]
    limitations: list[str]
    error_code: str | None = None
    active_machine_code: str | None = None
    context_expired_or_missing: bool = False


class ConversationResetResponse(_StrictOutput):
    """Idempotent reset response (does not reveal foreign conversation existence)."""

    conversation_id: str
    cleared: bool
