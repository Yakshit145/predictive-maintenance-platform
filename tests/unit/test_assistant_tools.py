"""Unit tests for Phase E5.2 read-only AI Maintenance Assistant tools, schemas & docs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.db.base import Base
from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    Machine,
    MachineLatestState,
    ModelVersion,
    OfflineEvaluation,
    Prediction,
    SensorReading,
    SimulationSession,
)
from backend.app.main import create_app
from backend.app.services.assistant import (
    ALLOWLISTED_DOCS,
    MAX_EXCERPT_CHARS,
    MAX_SECTIONS_RETURNED,
    TOOL_ALLOWLIST,
    ToolExecutionContext,
    assert_no_forbidden_live_keys,
    execute_tool,
    list_tool_descriptors,
    search_allowlisted_docs,
)


def _make_sqlite_session() -> Session:
    engine = create_engine("sqlite:///:memory:", future=True)

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _conn_rec) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)()


def _sensor_kwargs(offset: float = 0.0) -> dict[str, float]:
    return {f"sensor_{i}": float(100 + i) + offset for i in range(1, 22)}


def _seed_sample_db(db: Session) -> dict[str, str]:
    now = datetime.now(UTC)
    rul_mv = ModelVersion(
        model_type="rul_regressor",
        subset="FD001",
        version="rul-FD001-v1",
        algorithm="xgboost",
        target_strategy="capped_125",
        feature_config={
            "feature_mode": "instantaneous",
            "requires_temporal_history": False,
            "output_columns": [f"sensor_{i}" for i in range(1, 18)],
        },
        metrics={
            "final_test_evaluation": {
                "test_evaluation_official_last_cycle": {
                    "overall_uncapped": {
                        "n_samples": 100,
                        "mae": 13.5,
                        "rmse": 18.2,
                        "r2": 0.81,
                        "nasa_phm_score": 540.0,
                        "nasa_phm_mean": 5.4,
                    }
                },
                "test_evaluation_diagnostic_full_trajectory": {
                    "overall_uncapped": {
                        "n_samples": 13096,
                        "mae": 29.1,
                        "rmse": 41.3,
                        "r2": 0.42,
                        "nasa_phm_score": 12000.0,
                        "nasa_phm_mean": 0.91,
                    }
                },
            }
        },
        artifact_path="artifacts/rul/rul-FD001-v1",
        artifact_sha256="a" * 64,
        is_active=True,
        is_selected=True,
        trained_at=now,
    )
    anom_mv = ModelVersion(
        model_type="anomaly_detector",
        subset="FD001",
        version="anom-FD001-v1",
        algorithm="isolation_forest",
        target_strategy=None,
        feature_config={
            "feature_mode": "instantaneous",
            "requires_temporal_history": False,
            "output_columns": [f"sensor_{i}" for i in range(1, 16)],
        },
        metrics={},
        artifact_path="artifacts/anomaly/anom-FD001-v1",
        artifact_sha256="b" * 64,
        is_active=True,
        is_selected=True,
        trained_at=now,
    )
    db.add_all([rul_mv, anom_mv])
    db.flush()

    # Seed isolated offline evaluation row (must NEVER leak via live tools!)
    db.add(
        OfflineEvaluation(
            model_version_id=rul_mv.id,
            subset="FD001",
            eval_split="test_final_last_cycle",
            engine_id=1,
            cycle=10,
            actual_rul=77.7,
            predicted_rul=72.0,
            residual=-5.7,
        )
    )

    session_ids: dict[str, str] = {}
    # Create 7 machines to test attention <= 5 bound and missing data machine
    for idx in range(1, 8):
        code = f"FD001-E{idx:03d}"
        m = Machine(
            machine_code=code,
            subset="FD001",
            source_split="test",
            source_engine_id=idx,
            max_available_cycle=100,
            display_name=f"Engine {idx}",
        )
        db.add(m)
        db.flush()
        sess = SimulationSession(
            id=f"sess-000{idx}",
            machine_id=m.id,
            run_number=1,
            status="idle" if idx == 7 else "running",
            current_cycle=0 if idx == 7 else 35,
            max_available_cycle=100,
            interval_ms=1000,
        )
        db.add(sess)
        db.flush()
        session_ids[code] = sess.id

        if idx == 7:
            db.add(
                MachineLatestState(
                    machine_id=m.id,
                    active_session_id=sess.id,
                    session_status="idle",
                    current_cycle=None,
                    health_status="idle_no_data",
                    latest_predicted_rul=None,
                    latest_anomaly_flag=None,
                    latest_anomaly_score=None,
                    active_alert_count=0,
                    consecutive_anomaly_count=0,
                )
            )
            continue

        hs = "critical" if idx <= 2 else ("warning" if idx <= 6 else "healthy")
        rul_val = 12.0 + idx if idx <= 2 else 30.0 + idx
        db.add(
            MachineLatestState(
                machine_id=m.id,
                active_session_id=sess.id,
                session_status="running",
                current_cycle=35,
                health_status=hs,
                latest_predicted_rul=rul_val,
                latest_anomaly_flag=(idx == 1),
                latest_anomaly_score=0.09 if idx == 1 else -0.02,
                active_alert_count=1,
                consecutive_anomaly_count=2 if idx == 1 else 0,
            )
        )

        # Populate readings/predictions/anomalies/alerts for E001 only (bounded test counts)
        if idx == 1:
            last_pred_id = None
            last_anom_id = None
            for c in range(1, 36):
                r = SensorReading(
                    session_id=sess.id,
                    machine_id=m.id,
                    cycle=c,
                    op_setting_1=0.001 * c,
                    op_setting_2=0.0,
                    op_setting_3=100.0,
                    source="simulator",
                    **_sensor_kwargs(offset=float(c) * 0.1),
                )
                db.add(r)
                db.flush()
                p = Prediction(
                    machine_id=m.id,
                    session_id=sess.id,
                    reading_id=r.id,
                    model_version_id=rul_mv.id,
                    cycle=c,
                    predicted_rul=50.0 - float(c),
                    raw_predicted_rul=50.0 - float(c),
                    health_status="critical" if (50 - c) <= 20 else "warning",
                    trigger_type="auto_ingest",
                    inference_ms=1.2,
                )
                db.add(p)
                db.flush()
                last_pred_id = p.id
                a = AnomalyDetection(
                    machine_id=m.id,
                    session_id=sess.id,
                    reading_id=r.id,
                    model_version_id=anom_mv.id,
                    cycle=c,
                    is_anomaly=(c >= 30),
                    anomaly_score=0.08 if c >= 30 else -0.01,
                    raw_model_score=-0.08 if c >= 30 else 0.01,
                    threshold_used=0.04779,
                    consecutive_anomaly_count=max(0, c - 29),
                    top_deviations=[
                        {
                            "sensor": "sensor_11",
                            "value": 48.2,
                            "baseline_mean": 47.1,
                            "baseline_std": 0.25,
                            "z_score": 4.4,
                        }
                    ],
                    trigger_type="auto_ingest",
                    inference_ms=0.8,
                )
                db.add(a)
                db.flush()
                last_anom_id = a.id

            db.add(
                Alert(
                    machine_id=m.id,
                    session_id=sess.id,
                    prediction_id=last_pred_id,
                    anomaly_id=None,
                    alert_type="rul_critical",
                    severity="critical",
                    status="active",
                    title="Predicted RUL below critical threshold",
                    description="RUL <= 20 cycles",
                    operating_cycle=35,
                    rule_snapshot={"rul_warning_min": 20.0},
                    is_acknowledged=False,
                )
            )
            db.add(
                Alert(
                    machine_id=m.id,
                    session_id=sess.id,
                    prediction_id=None,
                    anomaly_id=last_anom_id,
                    alert_type="anomaly_detected",
                    severity="warning",
                    status="resolved",
                    title="Transient anomaly cleared",
                    description="Resolved earlier",
                    operating_cycle=31,
                    rule_snapshot={"consecutive": 2},
                    is_acknowledged=True,
                    resolution_reason="anomaly_cleared",
                )
            )
    db.commit()
    return session_ids


def _settings(docs_dir: Path) -> Settings:
    return Settings(
        app_env="development",
        auth_enabled=False,
        database_url="sqlite:///:memory:",
        load_models_on_startup=False,
        assistant_docs_dir=docs_dir,
    )


def test_assistant_config_defaults_and_validation() -> None:
    cfg = Settings(
        _env_file=None,
        app_env="development",
        auth_enabled=False,
        database_url="sqlite:///:memory:",
        load_models_on_startup=False,
    )
    assert cfg.assistant_enabled is False
    assert cfg.assistant_provider == "disabled"
    assert cfg.assistant_api_key is None
    assert cfg.assistant_timeout_s == 25.0
    assert cfg.assistant_max_tokens == 1000
    assert cfg.assistant_rate_limit_per_min == 20

    with pytest.raises(ValidationError):
        Settings(assistant_provider="unsupported_llm")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(assistant_api_base_url="ftp://invalid.example.com")
    with pytest.raises(ValidationError):
        Settings(assistant_timeout_s=0.1)
    with pytest.raises(ValidationError):
        Settings(assistant_max_tokens=10)
    with pytest.raises(ValidationError):
        Settings(assistant_rate_limit_per_min=0)


def test_no_assistant_api_endpoint_registered_in_e52() -> None:
    app = create_app(
        settings=Settings(
            app_env="development",
            auth_enabled=False,
            database_url="sqlite:///:memory:",
            load_models_on_startup=False,
        ),
        init_db=False,
    )
    # Phase E5.4 permits strictly these 3 read-only assistant endpoints (zero write/admin/debug).
    expected_routes = {
        "/api/v1/assistant/status",
        "/api/v1/assistant/chat",
        "/api/v1/assistant/conversations/{conversation_id}/reset",
    }
    openapi_paths = set(app.openapi().get("paths", {}).keys())
    assistant_paths = {path for path in openapi_paths if "assistant" in path}
    assert assistant_paths == expected_routes
    assert len(TOOL_ALLOWLIST) == 9
    assert len(list_tool_descriptors()) == 9


def test_all_nine_tools_bounds_and_zero_actual_rul_leakage(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    long_body = "XGBoost RUL regression capped at 125 cycles. " * 60
    (docs_dir / "ml_methodology.md").write_text(
        f"# ML Methodology\n\n## RUL Model\n{long_body}\n\n"
        "## Anomaly Model\nIsolation Forest healthy baseline proxy z-score.\n\n"
        "## Evaluation\nGroupKFold CV benchmark before test.\n\n"
        "## Limitations\nSimulated FD001 dataset without anomaly labels.\n",
        encoding="utf-8",
    )
    # Non-allowlisted file must NEVER be returned
    (docs_dir / "secret_notes.md").write_text("# Secret\nXGBoost password_secret\n", "utf-8")

    db = _make_sqlite_session()
    session_ids = _seed_sample_db(db)
    ctx = ToolExecutionContext(db=db, settings=_settings(docs_dir), model_manager=None)

    # 1. Fleet overview (attention capped at 5 despite 6 urgent machines)
    ov = execute_tool("get_fleet_overview", {}, ctx)
    assert ov["total_machines"] == 7
    assert len(ov["attention_machines"]) == 5
    assert ov["attention_machines"][0]["machine_code"] == "FD001-E001"
    assert ov["session_status_counts"]["no_data"] == 1

    # 2. Machine status (active + missing-data idle machine)
    st_ok = execute_tool("get_machine_status", {"machine_code": "FD001-E001"}, ctx)
    assert st_ok["health_status"] == "critical"
    assert st_ok["latest_anomaly_flag"] is True
    st_empty = execute_tool("get_machine_status", {"machine_code": "FD001-E007"}, ctx)
    assert st_empty["operational_status"] == "no_data"
    assert st_empty["latest_predicted_rul"] is None

    # 3. Predictions (delta across two newest unique cycles + max limit 30)
    preds = execute_tool(
        "get_machine_predictions", {"machine_code": "FD001-E001", "limit": 30}, ctx
    )
    assert preds["returned_count"] == 30
    assert preds["prediction_delta_latest_vs_prev"] == pytest.approx(-1.0)
    preds_empty = execute_tool("get_machine_predictions", {"machine_code": "FD001-E007"}, ctx)
    assert preds_empty["prediction_delta_latest_vs_prev"] is None

    # 4. Readings (bounded max 10, anonymized sensor note)
    reads = execute_tool("get_machine_readings", {"machine_code": "FD001-E001", "limit": 10}, ctx)
    assert reads["returned_count"] == 10
    assert reads["items"][0]["cycle"] == 35
    assert "anonymized" in reads["unit_note"].lower()

    # 5. Anomalies (only_flagged + univariate z-score proxy label)
    anoms = execute_tool(
        "get_machine_anomalies",
        {"machine_code": "FD001-E001", "only_flagged": True, "limit": 20},
        ctx,
    )
    assert anoms["returned_count"] == 6  # cycles 30..35
    assert anoms["explanation_method"] == "univariate_z_score_proxy_vs_healthy_baseline"
    assert "NOT SHAP" in anoms["disclaimer"]

    # 6. Alerts filtering
    active_alerts = execute_tool(
        "get_machine_alerts", {"machine_code": "FD001-E001", "status": "active"}, ctx
    )
    assert active_alerts["returned_count"] == 1
    assert active_alerts["items"][0]["severity"] == "critical"
    resolved_alerts = execute_tool(
        "get_machine_alerts", {"machine_code": "FD001-E001", "status": "resolved"}, ctx
    )
    assert resolved_alerts["returned_count"] == 1
    assert resolved_alerts["items"][0]["resolution_reason"] == "anomaly_cleared"

    # 7. Model metadata
    meta = execute_tool("get_model_metadata", {}, ctx)
    assert meta["rul_model_version"] == "rul-FD001-v1"
    assert meta["anomaly_model_version"] == "anom-FD001-v1"
    assert len(meta["limitations"]) >= 3

    # 8. Model evaluation (all 3 scopes — aggregate only, zero raw per-engine rows)
    for scope in ("official_last_cycle", "diagnostic_summary"):
        ev = execute_tool("get_model_evaluation", {"scope": scope}, ctx)
        assert ev["offline_evaluation_only"] is True
        assert "rmse" in ev["aggregate_metrics"]
        assert "items" not in ev

    cv_ev = execute_tool("get_model_evaluation", {"scope": "cv_benchmark"}, ctx)
    assert cv_ev["offline_evaluation_only"] is True
    assert cv_ev["aggregate_metrics"]["candidate_count"] == 16

    # 9. Documentation search (deterministic, allowlisted, truncated <= 1200, max 3)
    docs_res = execute_tool("search_docs", {"query": "XGBoost RUL", "max_sections": 3}, ctx)
    assert docs_res["returned_count"] <= MAX_SECTIONS_RETURNED
    assert all(d["document"] in ALLOWLISTED_DOCS for d in docs_res["items"])
    assert all(len(d["excerpt"]) <= MAX_EXCERPT_CHARS for d in docs_res["items"])
    assert "untrusted" in docs_res["trust_notice"].lower()
    assert docs_res == execute_tool("search_docs", {"query": "XGBoost RUL", "max_sections": 3}, ctx)
    assert all(
        d["document"] != "secret_notes.md"
        for d in search_allowlisted_docs(docs_dir, "password_secret")
    )

    # Every payload must be JSON-serializable AND free of forbidden live actual RUL keys
    for payload in (
        ov,
        st_ok,
        st_empty,
        preds,
        preds_empty,
        reads,
        anoms,
        active_alerts,
        resolved_alerts,
        meta,
        cv_ev,
        docs_res,
    ):
        serialized = json.dumps(payload)
        assert isinstance(serialized, str)
        assert_no_forbidden_live_keys(json.loads(serialized))

    # Session mismatch MUST be rejected (no cross-machine data leakage)
    mismatch = execute_tool(
        "get_machine_readings",
        {"machine_code": "FD001-E001", "session_id": session_ids["FD001-E002"]},
        ctx,
    )
    assert mismatch["error_code"] == "machine_session_mismatch"

    # Unknown machine & unknown/write tools rejected cleanly
    assert (
        execute_tool("get_machine_status", {"machine_code": "NO-SUCH-M"}, ctx)["error_code"]
        == "machine_not_found"
    )
    for bad_tool in ("reset_session", "resolve_alert", "execute_sql", "read_file"):
        assert execute_tool(bad_tool, {}, ctx)["error_code"] == "tool_not_allowed"

    # Invalid arguments rejected cleanly (extra fields, negative/excessive limits, bad code)
    assert (
        execute_tool("get_machine_readings", {"machine_code": "FD001-E001", "limit": 99}, ctx)[
            "error_code"
        ]
        == "invalid_tool_arguments"
    )
    assert (
        execute_tool("get_machine_predictions", {"machine_code": "FD001-E001", "limit": -1}, ctx)[
            "error_code"
        ]
        == "invalid_tool_arguments"
    )
    assert (
        execute_tool("get_machine_status", {"machine_code": "FD001-E001", "extra": 1}, ctx)[
            "error_code"
        ]
        == "invalid_tool_arguments"
    )
    assert (
        execute_tool("get_machine_status", {"machine_code": "../etc/passwd"}, ctx)["error_code"]
        == "invalid_tool_arguments"
    )
    assert (
        execute_tool("search_docs", {"query": "x"}, ctx)["error_code"] == "invalid_tool_arguments"
    )


def test_recursive_forbidden_live_rul_guard_catches_nested_keys() -> None:
    with pytest.raises(ValueError, match="actual_rul"):
        assert_no_forbidden_live_keys({"items": [{"nested": {"actual_rul": 42.0}}]})
    with pytest.raises(ValueError, match="capped_rul"):
        assert_no_forbidden_live_keys({"a": [{"capped_rul": 125}]})
    assert_no_forbidden_live_keys({"predicted_rul": 42.0, "nested": [{"cycle": 1}]})
