"""PostgreSQL 16 integration tests gated strictly by POSTGRES_TEST_URL.

Supports both full real local artifacts AND clean-clone synthetic CI fixtures
(no NASA downloads or committed model binaries required).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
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
from backend.app.db.seed import run_seed
from backend.app.db.session import create_db_engine
from backend.app.main import create_app
from backend.app.services.model_loader import ModelManager
from ml.features.engineering import build_feature_matrix, fit_feature_spec
from ml.training.registry import save_artifact_bundle
from tests.integration.conftest import sample_sensor_payload

POSTGRES_TEST_URL = os.getenv("POSTGRES_TEST_URL")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "test_FD001_validated.csv"
REAL_RUL_DIR = PROJECT_ROOT / "artifacts" / "rul" / "rul-FD001-v1"
REAL_ANOM_DIR = PROJECT_ROOT / "artifacts" / "anomaly" / "anom-FD001-v1"

pytestmark = pytest.mark.skipif(
    not POSTGRES_TEST_URL,
    reason="SKIPPED — PostgreSQL unavailable (set POSTGRES_TEST_URL to run).",
)


def _alembic_cfg(db_url: str) -> Config:
    cfg = Config(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _use_real_assets() -> bool:
    if os.getenv("PDM_FORCE_SYNTHETIC_SEED") == "1":
        return False
    return REAL_PROCESSED_CSV.is_file() and REAL_RUL_DIR.is_dir() and REAL_ANOM_DIR.is_dir()


def _build_synthetic_seed_env(tmp_path: Path) -> tuple[Settings, int, int]:
    """Create minimal clean-clone synthetic datasets & SHA-256 verified model bundles."""
    processed_dir = tmp_path / "data" / "processed"
    reports_dir = processed_dir / "ml_reports"
    artifacts_dir = tmp_path / "artifacts"
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    machine_count = 3
    cycles_per_engine = 20
    for eid in range(1, machine_count + 1):
        for cyc in range(1, cycles_per_engine + 1):
            row: dict[str, Any] = {
                "subset": "FD001",
                "engine_id": eid,
                "cycle": cyc,
                "op_setting_1": float(rng.normal(0.0, 0.002)),
                "op_setting_2": float(rng.normal(0.0, 0.0003)),
                "op_setting_3": 100.0,
            }
            for i in range(1, 22):
                row[f"sensor_{i}"] = float(10.0 * i + cyc * 0.05 + rng.normal(0.0, 0.1))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(processed_dir / "test_FD001_validated.csv", index=False)

    # Synthetic offline evaluation reports (isolated from live tables)
    last_eval = pd.DataFrame(
        [
            {
                "engine_id": eid,
                "cycle": cycles_per_engine,
                "actual_rul": float(30 + eid * 10),
                "predicted_rul": float(29 + eid * 10),
                "residual": -1.0,
            }
            for eid in range(1, machine_count + 1)
        ]
    )
    last_eval.to_csv(reports_dir / "rul_test_last_cycle_predictions_FD001.csv", index=False)
    traj_eval = pd.DataFrame(
        [
            {
                "engine_id": eid,
                "cycle": cyc,
                "actual_rul": float(60 - cyc),
                "predicted_rul": float(59 - cyc),
                "residual": -1.0,
            }
            for eid in range(1, machine_count + 1)
            for cyc in range(1, 5)
        ]
    )
    traj_eval.to_csv(reports_dir / "rul_test_trajectory_predictions_FD001.csv", index=False)
    (reports_dir / "rul_test_evaluation_FD001.json").write_text(
        json.dumps({"synthetic": True}), encoding="utf-8"
    )
    (reports_dir / "anomaly_test_diagnostic_FD001.json").write_text(
        json.dumps({"synthetic": True}), encoding="utf-8"
    )

    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    op_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]

    rul_spec = fit_feature_spec(
        df,
        candidate_columns=[*op_cols, *sensor_cols],
        feature_mode="instantaneous",
        window_size=1,
        include_cycle=False,
    )
    x_rul = build_feature_matrix(df, rul_spec)
    y_rul = (100.0 - df["cycle"].to_numpy()).astype(float)
    rul_model = Ridge(alpha=1.0).fit(x_rul, y_rul)
    save_artifact_bundle(
        artifact_dir=artifacts_dir / "rul" / "rul-FD001-v1",
        model=rul_model,
        preprocessor={"feature_spec": rul_spec.to_dict(), "clip_predictions_min": 0.0},
        manifest_fields={
            "model_type": "rul_regressor",
            "subset": "FD001",
            "version": "rul-FD001-v1",
            "candidate_id": "synthetic_ridge",
            "algorithm": "ridge",
            "target_strategy": "raw_linear",
            "feature_config": rul_spec.to_dict(),
            "selection_rationale": "Synthetic CI fixture model.",
            "test_set_used_during_selection": False,
        },
        overwrite=True,
    )

    anom_spec = fit_feature_spec(
        df,
        candidate_columns=sensor_cols,
        feature_mode="instantaneous",
        window_size=1,
        include_cycle=False,
    )
    x_anom = build_feature_matrix(df, anom_spec)
    anom_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("isolation_forest", IsolationForest(n_estimators=25, random_state=42)),
        ]
    ).fit(x_anom)
    baseline_stats = {
        s: {
            "mean": float(df[s].mean()),
            "std": max(float(df[s].std(ddof=0)), 1e-6),
        }
        for s in anom_spec.base_columns
    }
    save_artifact_bundle(
        artifact_dir=artifacts_dir / "anomaly" / "anom-FD001-v1",
        model=anom_pipe,
        preprocessor={
            "feature_spec": anom_spec.to_dict(),
            "threshold": 0.05,
            "score_direction": "higher_is_more_anomalous",
            "baseline_stats": baseline_stats,
        },
        manifest_fields={
            "model_type": "anomaly_detector",
            "subset": "FD001",
            "version": "anom-FD001-v1",
            "algorithm": "isolation_forest",
            "feature_config": anom_spec.to_dict(),
            "explanation_method": "univariate_z_score",
        },
        extra_json_files={"baseline_stats.json": baseline_stats},
        overwrite=True,
    )

    assert POSTGRES_TEST_URL is not None
    settings = Settings(
        _env_file=None,
        database_url=POSTGRES_TEST_URL,
        dataset_processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        load_models_on_startup=True,
        auth_enabled=False,
    )
    expected_evals = len(last_eval) + len(traj_eval)
    return settings, machine_count, expected_evals


def _resolve_seed_env(tmp_path: Path) -> tuple[Settings, int, int]:
    assert POSTGRES_TEST_URL is not None
    if _use_real_assets():
        return (
            Settings(
                _env_file=None,
                database_url=POSTGRES_TEST_URL,
                load_models_on_startup=True,
                auth_enabled=False,
            ),
            100,
            13196,
        )
    return _build_synthetic_seed_env(tmp_path)


def test_postgres_migrations_constraints_and_idempotent_seed(tmp_path: Path) -> None:
    assert POSTGRES_TEST_URL is not None and POSTGRES_TEST_URL.startswith("postgresql")
    cfg = _alembic_cfg(POSTGRES_TEST_URL)
    settings, expected_machines, expected_evals = _resolve_seed_env(tmp_path)

    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    engine = create_db_engine(POSTGRES_TEST_URL)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar_one() == 1
            tables = set(inspect(engine).get_table_names())
            expected_tables = {
                "machines",
                "simulation_sessions",
                "sensor_readings",
                "model_versions",
                "predictions",
                "anomaly_detections",
                "alerts",
                "machine_latest_state",
                "offline_evaluations",
                "users",
                "oauth_accounts",
                "user_sessions",
                "oauth_states",
                "audit_logs",
            }
            assert expected_tables.issubset(tables)

        session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        with session_factory() as db:
            first = run_seed(db, settings=settings)
            assert first["machines_created"] == expected_machines
            assert first["rul_model_seeded"] == 1
            assert first["anomaly_model_seeded"] == 1
            assert first["offline_evaluations_created"] == expected_evals

            second = run_seed(db, settings=settings)
            assert second["machines_created"] == 0
            assert second["offline_evaluations_created"] == 0

            assert db.execute(select(func.count(Machine.id))).scalar_one() == expected_machines
            assert db.execute(select(func.count(ModelVersion.id))).scalar_one() == 2
            assert (
                db.execute(select(func.count(OfflineEvaluation.id))).scalar_one() == expected_evals
            )

            idle_count = db.execute(
                select(func.count(MachineLatestState.machine_id)).where(
                    MachineLatestState.health_status == "idle_no_data",
                    MachineLatestState.latest_predicted_rul.is_(None),
                    MachineLatestState.latest_anomaly_score.is_(None),
                )
            ).scalar_one()
            assert idle_count == expected_machines

        # Negative constraint checks directly on PostgreSQL
        with session_factory() as db:
            m1 = db.execute(
                select(Machine).where(Machine.machine_code == "FD001-E001")
            ).scalar_one()
            m2 = db.execute(
                select(Machine).where(Machine.machine_code == "FD001-E002")
            ).scalar_one()
            s2 = db.execute(
                select(SimulationSession).where(SimulationSession.machine_id == m2.id)
            ).scalar_one()

            state1 = db.get(MachineLatestState, m1.id)
            assert state1 is not None
            state1.active_session_id = s2.id
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

            db.add(
                SensorReading(
                    session_id=s2.id,
                    machine_id=m1.id,
                    cycle=1,
                    op_setting_1=0.0,
                    op_setting_2=0.0,
                    op_setting_3=100.0,
                    **{f"sensor_{i}": float(i) for i in range(1, 22)},
                )
            )
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

            db.add(
                SimulationSession(
                    machine_id=m1.id,
                    run_number=2,
                    status="running",
                    current_cycle=0,
                    max_available_cycle=m1.max_available_cycle,
                    interval_ms=1000,
                )
            )
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()
    finally:
        engine.dispose()

    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")


def test_postgres_end_to_end_api_concurrency_and_reset(tmp_path: Path) -> None:
    assert POSTGRES_TEST_URL is not None and POSTGRES_TEST_URL.startswith("postgresql")
    cfg = _alembic_cfg(POSTGRES_TEST_URL)
    settings, _, _ = _resolve_seed_env(tmp_path)
    command.upgrade(cfg, "head")

    engine = create_db_engine(POSTGRES_TEST_URL)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with session_factory() as db:
        run_seed(db, settings=settings)

    mgr = ModelManager()
    mgr.load_from_settings(settings)
    assert mgr.is_ready

    app = create_app(settings=settings, model_manager=mgr, init_db=True)
    with TestClient(app) as client:
        assert client.get("/api/v1/health/ready").status_code == 200
        start = client.post("/api/v1/simulator/sessions/FD001-E001/start")
        assert start.status_code == 200
        sess_id = start.json()["session"]["id"]

        payload_c1 = {
            "machine_code": "FD001-E001",
            "session_id": sess_id,
            "cycle": 1,
            **sample_sensor_payload(1),
        }

        def _submit() -> int:
            with TestClient(app) as c:
                return c.post("/api/v1/sensor-readings", json=payload_c1).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            statuses = sorted(pool.map(lambda _: _submit(), range(2)))
        assert statuses == [201, 409]

        assert client.post("/api/v1/simulator/sessions/FD001-E001/pause").status_code == 200
        assert client.post("/api/v1/simulator/sessions/FD001-E001/resume").status_code == 200
        rerun = client.post(
            "/api/v1/machines/FD001-E001/predict",
            json={"session_id": sess_id, "evaluate_alerts": False},
        )
        assert rerun.status_code == 200
        assert rerun.json()["anomaly"]["consecutive_anomaly_count"] is None

        dup = client.post("/api/v1/sensor-readings", json=payload_c1)
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "duplicate_cycle"

        reset = client.post(
            "/api/v1/simulator/sessions/FD001-E001/reset", json={"auto_start": False}
        )
        assert reset.status_code == 200
        new_sess_id = reset.json()["new_session"]["id"]
        assert new_sess_id != sess_id

        m_after = client.get("/api/v1/machines/FD001-E001").json()
        assert m_after["latest_state"]["health_status"] == "idle_no_data"
        assert m_after["latest_state"]["current_cycle"] is None

        with session_factory() as db:
            old_readings = db.execute(
                select(func.count(SensorReading.id)).where(SensorReading.session_id == sess_id)
            ).scalar_one()
            old_preds = db.execute(
                select(func.count(Prediction.id)).where(Prediction.session_id == sess_id)
            ).scalar_one()
            old_anoms = db.execute(
                select(func.count(AnomalyDetection.id)).where(
                    AnomalyDetection.session_id == sess_id
                )
            ).scalar_one()
            assert old_readings == 1
            assert old_preds == 2
            assert old_anoms == 2

    engine.dispose()


def test_postgres_persistence_across_backend_restart(tmp_path: Path) -> None:
    assert POSTGRES_TEST_URL is not None and POSTGRES_TEST_URL.startswith("postgresql")
    cfg = _alembic_cfg(POSTGRES_TEST_URL)
    settings, _, _ = _resolve_seed_env(tmp_path)
    command.upgrade(cfg, "head")

    engine = create_db_engine(POSTGRES_TEST_URL)
    with sessionmaker(bind=engine)() as db:
        run_seed(db, settings=settings)
    engine.dispose()

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "DATABASE_URL": POSTGRES_TEST_URL,
        "DATASET_PROCESSED_DIR": str(settings.dataset_processed_dir),
        "ARTIFACTS_DIR": str(settings.artifacts_dir),
        "LOAD_MODELS_ON_STARTUP": "true",
        "AUTH_ENABLED": "false",
    }

    def _start_uvicorn() -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"{base_url}/api/v1/health/ready", timeout=2.0)
                if r.status_code == 200:
                    return proc
            except httpx.HTTPError:
                time.sleep(0.4)
        proc.terminate()
        raise AssertionError("uvicorn failed to become ready within 30s")

    proc1 = _start_uvicorn()
    try:
        sess = httpx.post(f"{base_url}/api/v1/simulator/sessions/FD001-E002/start", timeout=10.0)
        assert sess.status_code == 200
        sess_id = sess.json()["session"]["id"]
        ingest = httpx.post(
            f"{base_url}/api/v1/sensor-readings",
            json={
                "machine_code": "FD001-E002",
                "session_id": sess_id,
                "cycle": 1,
                **sample_sensor_payload(1),
            },
            timeout=10.0,
        )
        assert ingest.status_code == 201
        expected_rul = ingest.json()["prediction"]["predicted_rul"]
    finally:
        proc1.terminate()
        proc1.wait(timeout=10)

    proc2 = _start_uvicorn()
    try:
        detail = httpx.get(f"{base_url}/api/v1/machines/FD001-E002", timeout=10.0).json()
        assert detail["latest_state"]["current_cycle"] == 1
        assert detail["latest_state"]["latest_predicted_rul"] == pytest.approx(expected_rul)
        readings = httpx.get(
            f"{base_url}/api/v1/machines/FD001-E002/readings",
            params={"session_id": sess_id},
            timeout=10.0,
        ).json()
        assert len(readings["items"]) == 1
        alerts = httpx.get(f"{base_url}/api/v1/alerts", timeout=10.0).json()
        assert isinstance(alerts["items"], list)
    finally:
        proc2.terminate()
        proc2.wait(timeout=10)

    engine = create_db_engine(POSTGRES_TEST_URL)
    with sessionmaker(bind=engine)() as db:
        assert db.execute(select(func.count(Alert.id))).scalar_one() >= 0
    engine.dispose()
