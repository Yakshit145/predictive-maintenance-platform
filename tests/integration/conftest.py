"""Shared integration test fixtures (synthetic fleet + frozen Phase 3 artifacts)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.db.base import Base
from backend.app.db.seed import _upsert_model_version, seed_machines, seed_offline_evaluations
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.model_loader import ModelManager
from ml.features.engineering import build_feature_matrix, fit_feature_spec
from ml.training.registry import save_artifact_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUL_ARTIFACT = PROJECT_ROOT / "artifacts" / "rul" / "rul-FD001-v1"
ANOM_ARTIFACT = PROJECT_ROOT / "artifacts" / "anomaly" / "anom-FD001-v1"


def sample_sensor_payload(cycle: int = 1, spike: bool = False) -> dict[str, Any]:
    """Return realistic FD001-shaped payload using exact baseline-like values (no NASA download)."""
    base_sensors = {
        "sensor_1": 518.67,
        "sensor_2": 642.10,
        "sensor_3": 1585.0,
        "sensor_4": 1400.0,
        "sensor_5": 14.62,
        "sensor_6": 21.61,
        "sensor_7": 554.0,
        "sensor_8": 2388.05,
        "sensor_9": 9048.0,
        "sensor_10": 1.30,
        "sensor_11": 47.25,
        "sensor_12": 522.0,
        "sensor_13": 2388.05,
        "sensor_14": 8135.0,
        "sensor_15": 8.41,
        "sensor_16": 0.03,
        "sensor_17": 392.0,
        "sensor_18": 2388.0,
        "sensor_19": 100.0,
        "sensor_20": 39.0,
        "sensor_21": 23.40,
    }
    if spike:
        base_sensors["sensor_11"] = 48.60
        base_sensors["sensor_4"] = 1442.0
        base_sensors["sensor_12"] = 518.5
        base_sensors["sensor_7"] = 549.5
        base_sensors["sensor_15"] = 8.60
        base_sensors["sensor_2"] = 644.8
        base_sensors["sensor_3"] = 1618.0
    return {
        "op_setting_1": 0.0005,
        "op_setting_2": 0.0001,
        "op_setting_3": 100.0,
        "sensors": base_sensors,
    }


def build_synthetic_model_artifacts(artifacts_dir: Path) -> tuple[Path, Path]:
    """Create SHA-256 verified synthetic RUL & anomaly bundles for clean-clone CI tests."""
    rng = np.random.default_rng(42)
    base = sample_sensor_payload(1)
    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    op_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]

    rows: list[dict[str, Any]] = []
    for idx in range(200):
        row: dict[str, Any] = {
            "engine_id": 1,
            "cycle": idx + 1,
            "op_setting_1": float(base["op_setting_1"] + rng.normal(0.0, 0.0001)),
            "op_setting_2": float(base["op_setting_2"] + rng.normal(0.0, 0.00005)),
            "op_setting_3": float(base["op_setting_3"]),
        }
        for col in sensor_cols:
            val = float(base["sensors"][col])
            scale = max(abs(val) * 0.0002, 0.005)
            row[col] = val + float(rng.normal(0.0, scale))
        rows.append(row)
    healthy_df = pd.DataFrame(rows)

    rul_spec = fit_feature_spec(
        healthy_df,
        candidate_columns=[*op_cols, *sensor_cols],
        feature_mode="instantaneous",
        window_size=1,
        include_cycle=False,
    )
    x_rul = build_feature_matrix(healthy_df, rul_spec)
    y_rul = np.linspace(120.0, 80.0, len(healthy_df))
    rul_model = Ridge(alpha=1.0).fit(x_rul, y_rul)
    rul_dir = artifacts_dir / "rul" / "rul-FD001-v1"
    save_artifact_bundle(
        artifact_dir=rul_dir,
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
            "selection_rationale": "Synthetic clean-clone CI fixture model.",
            "test_set_used_during_selection": False,
        },
        overwrite=True,
    )

    anom_spec = fit_feature_spec(
        healthy_df,
        candidate_columns=sensor_cols,
        feature_mode="instantaneous",
        window_size=1,
        include_cycle=False,
    )
    x_anom = build_feature_matrix(healthy_df, anom_spec)
    anom_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("isolation_forest", IsolationForest(n_estimators=100, random_state=42)),
        ]
    ).fit(x_anom)
    normal_df = pd.DataFrame([{"engine_id": 1, "cycle": 1, **base["sensors"]}])
    normal_score = float(
        -anom_pipe.decision_function(build_feature_matrix(normal_df, anom_spec))[0]
    )
    spike_row = sample_sensor_payload(1, spike=True)
    spike_df = pd.DataFrame([{"engine_id": 1, "cycle": 1, **spike_row["sensors"]}])
    spike_score = float(-anom_pipe.decision_function(build_feature_matrix(spike_df, anom_spec))[0])
    assert spike_score > normal_score, (normal_score, spike_score)
    # Place threshold cleanly between healthy center score and spike score (fixture calibration).
    threshold = (normal_score + spike_score) / 2.0
    baseline_stats = {
        s: {
            "mean": float(healthy_df[s].mean()),
            "std": max(float(healthy_df[s].std(ddof=0)), 1e-6),
        }
        for s in anom_spec.base_columns
    }
    anom_dir = artifacts_dir / "anomaly" / "anom-FD001-v1"
    save_artifact_bundle(
        artifact_dir=anom_dir,
        model=anom_pipe,
        preprocessor={
            "feature_spec": anom_spec.to_dict(),
            "threshold": threshold,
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
    return rul_dir, anom_dir


def resolve_test_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Use real frozen Phase 3 artifacts locally, or synthetic verified bundles in clean CI."""
    if os.getenv("PDM_FORCE_SYNTHETIC_SEED") != "1" and (
        RUL_ARTIFACT.is_dir() and ANOM_ARTIFACT.is_dir()
    ):
        return PROJECT_ROOT / "artifacts", RUL_ARTIFACT, ANOM_ARTIFACT
    syn_root = tmp_path / "synthetic_artifacts"
    rul_dir, anom_dir = build_synthetic_model_artifacts(syn_root)
    return syn_root, rul_dir, anom_dir


@pytest.fixture()
def api_env(tmp_path: Path):
    """Isolated SQLite DB + real frozen (or clean-clone synthetic) artifacts + 3-machine fleet."""
    artifacts_dir, rul_dir, anom_dir = resolve_test_artifacts(tmp_path)

    db_url = f"sqlite:///{tmp_path / 'api_test.db'}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    settings = Settings(
        _env_file=None,
        database_url=db_url,
        artifacts_dir=artifacts_dir,
        active_rul_version="rul-FD001-v1",
        active_anomaly_version="anom-FD001-v1",
        load_models_on_startup=False,
        auth_enabled=False,
    )
    manager = ModelManager()
    manager.load_from_settings(settings)

    # Seed 3 synthetic machines + model metadata + synthetic offline eval CSVs
    reports_dir = tmp_path / "ml_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "subset": "FD001",
                "engine_id": 1,
                "cycle": 5,
                "actual_rul": 40.0,
                "predicted_rul": 38.0,
                "residual": -2.0,
            },
            {
                "subset": "FD001",
                "engine_id": 2,
                "cycle": 8,
                "actual_rul": 15.0,
                "predicted_rul": 18.0,
                "residual": 3.0,
            },
        ]
    ).to_csv(reports_dir / "rul_test_last_cycle_predictions_FD001.csv", index=False)

    with session_local() as db:
        seed_machines(db, {1: 4, 2: 10, 3: 10}, subset="FD001", default_interval_ms=1000)
        rul_mv = _upsert_model_version(db, rul_dir, "FD001")
        _upsert_model_version(db, anom_dir, "FD001")
        seed_offline_evaluations(db, rul_mv, "FD001", reports_dir)
        db.commit()

    app = create_app(settings=settings, model_manager=manager, init_db=False)

    def _override_db():
        with session_local() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    with TestClient(app) as client:
        yield client, session_local, manager, settings
    engine.dispose()
