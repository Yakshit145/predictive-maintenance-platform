"""Initial schema for predictive maintenance platform.

Revision ID: 0001_initial_schema
Revises: None
Create Date: 2026-12-28
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "machines",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("machine_code", sa.String(length=32), nullable=False),
        sa.Column("subset", sa.String(length=16), nullable=False),
        sa.Column("source_split", sa.String(length=16), nullable=False),
        sa.Column("source_engine_id", sa.Integer(), nullable=False),
        sa.Column("max_available_cycle", sa.Integer(), nullable=False),
        sa.Column("display_name", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_machines"),
        sa.UniqueConstraint("machine_code", name="uq_machines_machine_code"),
        sa.UniqueConstraint(
            "subset", "source_split", "source_engine_id", name="uq_machines_subset_split_engine"
        ),
    )
    op.create_index("ix_machines_subset", "machines", ["subset"], unique=False)

    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_type", sa.String(length=24), nullable=False),
        sa.Column("subset", sa.String(length=16), nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("algorithm", sa.String(length=64), nullable=False),
        sa.Column("target_strategy", sa.String(length=32), nullable=True),
        sa.Column("feature_config", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("artifact_path", sa.String(length=255), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("is_selected", sa.Boolean(), nullable=False),
        sa.Column("notes", sa.String(length=1000), nullable=True),
        sa.Column("trained_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "model_type IN ('rul_regressor', 'anomaly_detector')",
            name="ck_model_versions_model_type_valid",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_versions"),
        sa.UniqueConstraint("model_type", "subset", "version", name="uq_model_versions_key"),
    )
    op.create_index(
        "uq_model_versions_one_active",
        "model_versions",
        ["model_type", "subset"],
        unique=True,
        postgresql_where=sa.text("is_active = true"),
        sqlite_where=sa.text("is_active = 1"),
    )

    op.create_table(
        "simulation_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("machine_id", sa.Integer(), nullable=False),
        sa.Column("run_number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("current_cycle", sa.Integer(), nullable=False),
        sa.Column("max_available_cycle", sa.Integer(), nullable=False),
        sa.Column("interval_ms", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.String(length=500), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("paused_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_tick_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('idle', 'running', 'paused', 'completed', 'superseded', 'error')",
            name="ck_simulation_sessions_status_valid",
        ),
        sa.CheckConstraint(
            "current_cycle >= 0", name="ck_simulation_sessions_current_cycle_nonneg"
        ),
        sa.CheckConstraint(
            "interval_ms >= 100 AND interval_ms <= 60000",
            name="ck_simulation_sessions_interval_ms_range",
        ),
        sa.ForeignKeyConstraint(
            ["machine_id"],
            ["machines.id"],
            name="fk_simulation_sessions_machine_id_machines",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_simulation_sessions"),
        sa.UniqueConstraint("id", "machine_id", name="uq_sessions_id_machine"),
        sa.UniqueConstraint("machine_id", "run_number", name="uq_sessions_machine_run"),
    )
    op.create_index(
        "uq_sessions_one_active_per_machine",
        "simulation_sessions",
        ["machine_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('idle', 'running', 'paused')"),
        sqlite_where=sa.text("status IN ('idle', 'running', 'paused')"),
    )
    op.create_index(
        "ix_sessions_status_last_tick",
        "simulation_sessions",
        ["status", "last_tick_at"],
        unique=False,
    )

    op.create_table(
        "machine_latest_state",
        sa.Column("machine_id", sa.Integer(), nullable=False),
        sa.Column("active_session_id", sa.String(length=36), nullable=True),
        sa.Column("session_status", sa.String(length=20), nullable=False),
        sa.Column("current_cycle", sa.Integer(), nullable=True),
        sa.Column("health_status", sa.String(length=24), nullable=False),
        sa.Column("latest_predicted_rul", sa.Float(), nullable=True),
        sa.Column("latest_anomaly_flag", sa.Boolean(), nullable=True),
        sa.Column("latest_anomaly_score", sa.Float(), nullable=True),
        sa.Column("active_alert_count", sa.Integer(), nullable=False),
        sa.Column("consecutive_anomaly_count", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "health_status IN ('idle_no_data', 'healthy', 'warning', 'critical')",
            name="ck_machine_latest_state_health_status_valid",
        ),
        sa.CheckConstraint(
            "active_alert_count >= 0",
            name="ck_machine_latest_state_active_alert_count_nonneg",
        ),
        sa.CheckConstraint(
            "consecutive_anomaly_count >= 0",
            name="ck_machine_latest_state_consecutive_anomaly_count_nonneg",
        ),
        sa.ForeignKeyConstraint(
            ["active_session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_latest_state_session_machine",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["machine_id"],
            ["machines.id"],
            name="fk_machine_latest_state_machine_id_machines",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("machine_id", name="pk_machine_latest_state"),
    )

    op.create_table(
        "offline_evaluations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("subset", sa.String(length=16), nullable=False),
        sa.Column("eval_split", sa.String(length=32), nullable=False),
        sa.Column("engine_id", sa.Integer(), nullable=False),
        sa.Column("cycle", sa.Integer(), nullable=False),
        sa.Column("actual_rul", sa.Float(), nullable=False),
        sa.Column("predicted_rul", sa.Float(), nullable=False),
        sa.Column("residual", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "eval_split IN ('cv_val', 'test_final_last_cycle', 'test_trajectory_diagnostic')",
            name="ck_offline_evaluations_eval_split_valid",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_offline_evaluations_model_version_id_model_versions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_offline_evaluations"),
    )
    op.create_index(
        "ix_offline_evals_model_split_engine",
        "offline_evaluations",
        ["model_version_id", "eval_split", "engine_id"],
        unique=False,
    )

    op.create_table(
        "sensor_readings",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("machine_id", sa.Integer(), nullable=False),
        sa.Column("cycle", sa.Integer(), nullable=False),
        sa.Column("op_setting_1", sa.Float(), nullable=False),
        sa.Column("op_setting_2", sa.Float(), nullable=False),
        sa.Column("op_setting_3", sa.Float(), nullable=False),
        *[sa.Column(f"sensor_{i}", sa.Float(), nullable=False) for i in range(1, 22)],
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("cycle >= 1", name="ck_sensor_readings_cycle_positive"),
        sa.ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_readings_session_machine",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_sensor_readings"),
        sa.UniqueConstraint(
            "id", "session_id", "machine_id", name="uq_readings_id_session_machine"
        ),
        sa.UniqueConstraint("session_id", "cycle", name="uq_readings_session_cycle"),
    )
    op.create_index(
        "ix_readings_machine_session_cycle",
        "sensor_readings",
        ["machine_id", "session_id", "cycle"],
        unique=False,
    )

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("machine_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("reading_id", sa.Integer(), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("cycle", sa.Integer(), nullable=False),
        sa.Column("predicted_rul", sa.Float(), nullable=False),
        sa.Column("raw_predicted_rul", sa.Float(), nullable=False),
        sa.Column("health_status", sa.String(length=16), nullable=False),
        sa.Column("trigger_type", sa.String(length=20), nullable=False),
        sa.Column("inference_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "health_status IN ('healthy', 'warning', 'critical')",
            name="ck_predictions_health_status_valid",
        ),
        sa.CheckConstraint(
            "trigger_type IN ('auto_ingest', 'manual_rerun')",
            name="ck_predictions_trigger_type_valid",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_predictions_model_version_id_model_versions",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["reading_id", "session_id", "machine_id"],
            ["sensor_readings.id", "sensor_readings.session_id", "sensor_readings.machine_id"],
            name="fk_predictions_reading_session_machine",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_predictions_session_machine",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_predictions"),
        sa.UniqueConstraint("id", "session_id", "machine_id", name="uq_predictions_id_sess_mach"),
    )
    op.create_index(
        "ix_predictions_mach_sess_cycle_dt",
        "predictions",
        ["machine_id", "session_id", "cycle", "created_at"],
        unique=False,
    )
    op.create_index("ix_predictions_reading_id", "predictions", ["reading_id"], unique=False)

    op.create_table(
        "anomaly_detections",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("machine_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("reading_id", sa.Integer(), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("cycle", sa.Integer(), nullable=False),
        sa.Column("is_anomaly", sa.Boolean(), nullable=False),
        sa.Column("anomaly_score", sa.Float(), nullable=False),
        sa.Column("raw_model_score", sa.Float(), nullable=False),
        sa.Column("threshold_used", sa.Float(), nullable=False),
        sa.Column("consecutive_anomaly_count", sa.Integer(), nullable=True),
        sa.Column("top_deviations", sa.JSON(), nullable=False),
        sa.Column("trigger_type", sa.String(length=20), nullable=False),
        sa.Column("inference_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "trigger_type IN ('auto_ingest', 'manual_rerun')",
            name="ck_anomaly_detections_trigger_type_valid",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_anomaly_detections_model_version_id_model_versions",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["reading_id", "session_id", "machine_id"],
            ["sensor_readings.id", "sensor_readings.session_id", "sensor_readings.machine_id"],
            name="fk_anomalies_reading_session_machine",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_anomalies_session_machine",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_anomaly_detections"),
        sa.UniqueConstraint("id", "session_id", "machine_id", name="uq_anomalies_id_sess_mach"),
    )
    op.create_index(
        "ix_anomalies_mach_sess_cycle_dt",
        "anomaly_detections",
        ["machine_id", "session_id", "cycle", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_anomalies_flagged_dt",
        "anomaly_detections",
        ["is_anomaly", "created_at"],
        unique=False,
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("machine_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("prediction_id", sa.Integer(), nullable=True),
        sa.Column("anomaly_id", sa.Integer(), nullable=True),
        sa.Column("alert_type", sa.String(length=32), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("title", sa.String(length=120), nullable=False),
        sa.Column("description", sa.String(length=500), nullable=False),
        sa.Column("operating_cycle", sa.Integer(), nullable=False),
        sa.Column("rule_snapshot", sa.JSON(), nullable=False),
        sa.Column("is_acknowledged", sa.Boolean(), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("acknowledgement_note", sa.String(length=300), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolved_cycle", sa.Integer(), nullable=True),
        sa.Column("resolution_reason", sa.String(length=40), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "alert_type IN ('rul_warning', 'rul_critical', 'anomaly_detected')",
            name="ck_alerts_alert_type_valid",
        ),
        sa.CheckConstraint(
            "severity IN ('info', 'warning', 'critical')",
            name="ck_alerts_severity_valid",
        ),
        sa.CheckConstraint("status IN ('active', 'resolved')", name="ck_alerts_status_valid"),
        sa.CheckConstraint(
            "resolution_reason IS NULL OR resolution_reason IN ("
            "'returned_to_healthy', 'recovered_to_warning', 'escalated_to_critical', "
            "'anomaly_cleared', 'session_reset', 'manual_resolution')",
            name="ck_alerts_resolution_reason_valid",
        ),
        sa.CheckConstraint(
            "(alert_type IN ('rul_warning', 'rul_critical') "
            "AND prediction_id IS NOT NULL AND anomaly_id IS NULL) "
            "OR "
            "(alert_type = 'anomaly_detected' "
            "AND anomaly_id IS NOT NULL AND prediction_id IS NULL "
            "AND severity IN ('info', 'warning'))",
            name="ck_alerts_alert_linkage_and_severity",
        ),
        sa.ForeignKeyConstraint(
            ["anomaly_id", "session_id", "machine_id"],
            [
                "anomaly_detections.id",
                "anomaly_detections.session_id",
                "anomaly_detections.machine_id",
            ],
            name="fk_alerts_anomaly_session_machine",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["prediction_id", "session_id", "machine_id"],
            ["predictions.id", "predictions.session_id", "predictions.machine_id"],
            name="fk_alerts_prediction_session_machine",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "machine_id"],
            ["simulation_sessions.id", "simulation_sessions.machine_id"],
            name="fk_alerts_session_machine",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_alerts"),
    )
    op.create_index(
        "uq_alerts_one_active_per_type",
        "alerts",
        ["machine_id", "session_id", "alert_type"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
        sqlite_where=sa.text("status = 'active'"),
    )
    op.create_index(
        "ix_alerts_status_severity_dt",
        "alerts",
        ["status", "severity", "created_at"],
        unique=False,
    )
    op.create_index("ix_alerts_machine_dt", "alerts", ["machine_id", "created_at"], unique=False)


def downgrade() -> None:
    op.drop_table("alerts")
    op.drop_table("anomaly_detections")
    op.drop_table("predictions")
    op.drop_table("sensor_readings")
    op.drop_table("offline_evaluations")
    op.drop_table("machine_latest_state")
    op.drop_table("simulation_sessions")
    op.drop_table("model_versions")
    op.drop_table("machines")
