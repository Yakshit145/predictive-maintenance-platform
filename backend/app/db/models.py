"""SQLAlchemy 2.x ORM schema enforcing composite FK integrity and partial unique indexes."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, utc_now

ACTIVE_SESSION_STATUSES = ("idle", "running", "paused")
ALL_SESSION_STATUSES = ("idle", "running", "paused", "completed", "superseded", "error")
HEALTH_STATUSES_LIVE = ("healthy", "warning", "critical")
HEALTH_STATUSES_ALL = ("idle_no_data", "healthy", "warning", "critical")
TRIGGER_TYPES = ("auto_ingest", "manual_rerun")
ALERT_TYPES = ("rul_warning", "rul_critical", "anomaly_detected")
ALERT_SEVERITIES = ("info", "warning", "critical")
ALERT_STATUSES = ("active", "resolved")
RESOLUTION_REASONS = (
    "returned_to_healthy",
    "recovered_to_warning",
    "escalated_to_critical",
    "anomaly_cleared",
    "session_reset",
    "manual_resolution",
)


class Machine(Base):
    """Virtual equipment registry (100 FD001 test engines initially)."""

    __tablename__ = "machines"
    __table_args__ = (
        UniqueConstraint(
            "subset", "source_split", "source_engine_id", name="uq_machines_subset_split_engine"
        ),
        Index("ix_machines_subset", "subset"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_code: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    subset: Mapped[str] = mapped_column(String(16), nullable=False, default="FD001")
    source_split: Mapped[str] = mapped_column(String(16), nullable=False, default="test")
    source_engine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    max_available_cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    display_name: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    latest_state: Mapped[MachineLatestState | None] = relationship(
        back_populates="machine", uselist=False
    )


class SimulationSession(Base):
    """Tracks each simulation run; resets supersede old sessions and preserve history."""

    __tablename__ = "simulation_sessions"
    __table_args__ = (
        UniqueConstraint("machine_id", "run_number", name="uq_sessions_machine_run"),
        UniqueConstraint("id", "machine_id", name="uq_sessions_id_machine"),
        CheckConstraint(
            f"status IN {ALL_SESSION_STATUSES!r}",
            name="status_valid",
        ),
        CheckConstraint("current_cycle >= 0", name="current_cycle_nonneg"),
        CheckConstraint(
            "interval_ms >= 100 AND interval_ms <= 60000",
            name="interval_ms_range",
        ),
        Index(
            "uq_sessions_one_active_per_machine",
            "machine_id",
            unique=True,
            postgresql_where=text("status IN ('idle', 'running', 'paused')"),
            sqlite_where=text("status IN ('idle', 'running', 'paused')"),
        ),
        Index("ix_sessions_status_last_tick", "status", "last_tick_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    machine_id: Mapped[int] = mapped_column(
        ForeignKey("machines.id", ondelete="RESTRICT"), nullable=False
    )
    run_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="idle")
    current_cycle: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_available_cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    interval_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=1000)
    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    paused_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_tick_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    machine: Mapped[Machine] = relationship()


class SensorReading(Base):
    """Authentic replayed sensor observation with composite session/machine integrity."""

    __tablename__ = "sensor_readings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_readings_session_machine",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("session_id", "cycle", name="uq_readings_session_cycle"),
        UniqueConstraint("id", "session_id", "machine_id", name="uq_readings_id_session_machine"),
        CheckConstraint("cycle >= 1", name="cycle_positive"),
        Index("ix_readings_machine_session_cycle", "machine_id", "session_id", "cycle"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    machine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    cycle: Mapped[int] = mapped_column(Integer, nullable=False)

    op_setting_1: Mapped[float] = mapped_column(Float, nullable=False)
    op_setting_2: Mapped[float] = mapped_column(Float, nullable=False)
    op_setting_3: Mapped[float] = mapped_column(Float, nullable=False)

    sensor_1: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_2: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_3: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_4: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_5: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_6: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_7: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_8: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_9: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_10: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_11: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_12: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_13: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_14: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_15: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_16: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_17: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_18: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_19: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_20: Mapped[float] = mapped_column(Float, nullable=False)
    sensor_21: Mapped[float] = mapped_column(Float, nullable=False)

    source: Mapped[str] = mapped_column(String(20), nullable=False, default="simulator")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    def to_feature_dict(self) -> dict[str, float | int]:
        data: dict[str, float | int] = {
            "engine_id": self.machine_id,
            "cycle": self.cycle,
            "op_setting_1": self.op_setting_1,
            "op_setting_2": self.op_setting_2,
            "op_setting_3": self.op_setting_3,
        }
        for idx in range(1, 22):
            col = f"sensor_{idx}"
            data[col] = float(getattr(self, col))
        return data

    def sensors_dict(self) -> dict[str, float]:
        return {f"sensor_{idx}": float(getattr(self, f"sensor_{idx}")) for idx in range(1, 22)}


class ModelVersion(Base):
    """Versioned model artifact metadata and evaluation summary."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_type", "subset", "version", name="uq_model_versions_key"),
        CheckConstraint(
            "model_type IN ('rul_regressor', 'anomaly_detector')",
            name="model_type_valid",
        ),
        Index(
            "uq_model_versions_one_active",
            "model_type",
            "subset",
            unique=True,
            postgresql_where=text("is_active = true"),
            sqlite_where=text("is_active = 1"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(String(24), nullable=False)
    subset: Mapped[str] = mapped_column(String(16), nullable=False, default="FD001")
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    target_strategy: Mapped[str | None] = mapped_column(String(32), nullable=True)
    feature_config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_selected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    notes: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class Prediction(Base):
    """Persisted RUL predictions (auto_ingest and manual_rerun)."""

    __tablename__ = "predictions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_predictions_session_machine",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["reading_id", "session_id", "machine_id"],
            ["sensor_readings.id", "sensor_readings.session_id", "sensor_readings.machine_id"],
            name="fk_predictions_reading_session_machine",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("id", "session_id", "machine_id", name="uq_predictions_id_sess_mach"),
        CheckConstraint(f"health_status IN {HEALTH_STATUSES_LIVE!r}", name="health_status_valid"),
        CheckConstraint(f"trigger_type IN {TRIGGER_TYPES!r}", name="trigger_type_valid"),
        Index(
            "ix_predictions_mach_sess_cycle_dt", "machine_id", "session_id", "cycle", "created_at"
        ),
        Index("ix_predictions_reading_id", "reading_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    reading_id: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_rul: Mapped[float] = mapped_column(Float, nullable=False)
    raw_predicted_rul: Mapped[float] = mapped_column(Float, nullable=False)
    health_status: Mapped[str] = mapped_column(String(16), nullable=False)
    trigger_type: Mapped[str] = mapped_column(String(20), nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    model_version: Mapped[ModelVersion] = relationship()


class AnomalyDetection(Base):
    """Persisted unsupervised anomaly detections (strictly separate from RUL predictions)."""

    __tablename__ = "anomaly_detections"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_anomalies_session_machine",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["reading_id", "session_id", "machine_id"],
            ["sensor_readings.id", "sensor_readings.session_id", "sensor_readings.machine_id"],
            name="fk_anomalies_reading_session_machine",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("id", "session_id", "machine_id", name="uq_anomalies_id_sess_mach"),
        CheckConstraint(f"trigger_type IN {TRIGGER_TYPES!r}", name="trigger_type_valid"),
        Index("ix_anomalies_mach_sess_cycle_dt", "machine_id", "session_id", "cycle", "created_at"),
        Index("ix_anomalies_flagged_dt", "is_anomaly", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    reading_id: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    raw_model_score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    # Populated strictly for auto_ingest; NULL for manual_rerun so streaks are never mutated.
    consecutive_anomaly_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    top_deviations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    trigger_type: Mapped[str] = mapped_column(String(20), nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    model_version: Mapped[ModelVersion] = relationship()


class Alert(Base):
    """Rule-generated alerts with strict linkage, non-critical anomaly rule, and dedup index."""

    __tablename__ = "alerts"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_alerts_session_machine",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["prediction_id", "session_id", "machine_id"],
            ["predictions.id", "predictions.session_id", "predictions.machine_id"],
            name="fk_alerts_prediction_session_machine",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["anomaly_id", "session_id", "machine_id"],
            [
                "anomaly_detections.id",
                "anomaly_detections.session_id",
                "anomaly_detections.machine_id",
            ],
            name="fk_alerts_anomaly_session_machine",
            ondelete="RESTRICT",
        ),
        CheckConstraint(f"alert_type IN {ALERT_TYPES!r}", name="alert_type_valid"),
        CheckConstraint(f"severity IN {ALERT_SEVERITIES!r}", name="severity_valid"),
        CheckConstraint(f"status IN {ALERT_STATUSES!r}", name="status_valid"),
        CheckConstraint(
            f"resolution_reason IS NULL OR resolution_reason IN {RESOLUTION_REASONS!r}",
            name="resolution_reason_valid",
        ),
        CheckConstraint(
            "(alert_type IN ('rul_warning', 'rul_critical') "
            "AND prediction_id IS NOT NULL AND anomaly_id IS NULL) "
            "OR "
            "(alert_type = 'anomaly_detected' "
            "AND anomaly_id IS NOT NULL AND prediction_id IS NULL "
            "AND severity IN ('info', 'warning'))",
            name="alert_linkage_and_severity",
        ),
        Index(
            "uq_alerts_one_active_per_type",
            "machine_id",
            "session_id",
            "alert_type",
            unique=True,
            postgresql_where=text("status = 'active'"),
            sqlite_where=text("status = 'active'"),
        ),
        Index("ix_alerts_status_severity_dt", "status", "severity", "created_at"),
        Index("ix_alerts_machine_dt", "machine_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    prediction_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    anomaly_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    alert_type: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    title: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(String(500), nullable=False)
    operating_cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    rule_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    is_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    acknowledgement_note: Mapped[str | None] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_cycle: Mapped[int | None] = mapped_column(Integer, nullable=True)
    resolution_reason: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class MachineLatestState(Base):
    """Transactional read-model providing O(1) fleet KPIs across PostgreSQL and SQLite."""

    __tablename__ = "machine_latest_state"
    __table_args__ = (
        ForeignKeyConstraint(
            ["active_session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_latest_state_session_machine",
            ondelete="RESTRICT",
        ),
        CheckConstraint(f"health_status IN {HEALTH_STATUSES_ALL!r}", name="health_status_valid"),
        CheckConstraint("active_alert_count >= 0", name="active_alert_count_nonneg"),
        CheckConstraint("consecutive_anomaly_count >= 0", name="consecutive_anomaly_count_nonneg"),
    )

    machine_id: Mapped[int] = mapped_column(
        ForeignKey("machines.id", ondelete="CASCADE"), primary_key=True
    )
    active_session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    session_status: Mapped[str] = mapped_column(String(20), nullable=False, default="idle")
    current_cycle: Mapped[int | None] = mapped_column(Integer, nullable=True)
    health_status: Mapped[str] = mapped_column(String(24), nullable=False, default="idle_no_data")
    latest_predicted_rul: Mapped[float | None] = mapped_column(Float, nullable=True)
    latest_anomaly_flag: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    latest_anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    active_alert_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    consecutive_anomaly_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    machine: Mapped[Machine] = relationship(back_populates="latest_state")


class OfflineEvaluation(Base):
    """Strictly isolated offline evaluation records (never mixed with live tables)."""

    __tablename__ = "offline_evaluations"
    __table_args__ = (
        CheckConstraint(
            "eval_split IN ('cv_val', 'test_final_last_cycle', 'test_trajectory_diagnostic')",
            name="eval_split_valid",
        ),
        Index("ix_offline_evals_model_split_engine", "model_version_id", "eval_split", "engine_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False
    )
    subset: Mapped[str] = mapped_column(String(16), nullable=False)
    eval_split: Mapped[str] = mapped_column(String(32), nullable=False)
    engine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    actual_rul: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_rul: Mapped[float] = mapped_column(Float, nullable=False)
    residual: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


# ---------------------------------------------------------------------------
# Phase E2 — Authentication, RBAC, Server-Side Sessions, OAuth & Audit Tables
# ---------------------------------------------------------------------------

USER_ROLES = ("user", "admin")
AUDIT_OUTCOMES = ("success", "failure", "denied")


class User(Base):
    """Application user account supporting password and/or OAuth authentication."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(f"role IN {USER_ROLES!r}", name="role_valid"),
        Index("ix_users_role_active", "role", "is_active"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    email_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OAuthAccount(Base):
    """Links an external OIDC identity (e.g. Google) to a local User."""

    __tablename__ = "oauth_accounts"
    __table_args__ = (
        UniqueConstraint("provider", "provider_user_id", name="uq_oauth_provider_subject"),
        Index("ix_oauth_accounts_user_id", "user_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    provider_user_id: Mapped[str] = mapped_column(String(255), nullable=False)
    provider_email: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class UserSession(Base):
    """Opaque server-side session storing strictly SHA-256 token hashes."""

    __tablename__ = "user_sessions"
    __table_args__ = (Index("ix_user_sessions_user_active", "user_id", "revoked_at", "expires_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    session_token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)


class OAuthState(Base):
    """Single-use, expiring OAuth PKCE + state + nonce record preventing CSRF & replay."""

    __tablename__ = "oauth_states"
    __table_args__ = (Index("ix_oauth_states_expires_at", "expires_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    state_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    nonce_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    code_verifier_encrypted: Mapped[str] = mapped_column(String(1024), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditLog(Base):
    """Append-oriented security & administrative audit trail (never stores secrets)."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        CheckConstraint(f"outcome IN {AUDIT_OUTCOMES!r}", name="outcome_valid"),
        Index("ix_audit_logs_created_at", "created_at"),
        Index("ix_audit_logs_actor_action", "actor_user_id", "action"),
        Index("ix_audit_logs_outcome_dt", "outcome", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    target_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
