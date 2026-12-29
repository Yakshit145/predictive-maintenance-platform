"""Unit tests for healthy baseline filtering, anomaly scoring, and CV pipeline smoke."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.features.engineering import build_feature_matrix, fit_feature_spec
from ml.training.train_anomaly import (
    compute_baseline_sensor_stats,
    filter_healthy_baseline,
    score_anomaly_rows,
)
from ml.training.train_rul import ModelCandidate, evaluate_candidate_cv


def _make_fleet(n_engines: int = 10, max_cycles: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for eid in range(1, n_engines + 1):
        for c in range(1, max_cycles + 1):
            deg = (c / max_cycles) ** 2
            row = {
                "engine_id": eid,
                "cycle": c,
                "op_setting_1": float(rng.normal(0.0, 0.001)),
                "op_setting_2": float(rng.normal(0.0, 0.0002)),
                "op_setting_3": 100.0,
            }
            for s in range(1, 22):
                if s in (1, 5, 10, 16, 18, 19):
                    row[f"sensor_{s}"] = 100.0
                else:
                    row[f"sensor_{s}"] = float(10.0 + deg * s + rng.normal(0.0, 0.1))
            row["raw_rul"] = max_cycles - c
            rows.append(row)
    return pd.DataFrame(rows)


def test_filter_healthy_baseline_modes() -> None:
    df = _make_fleet(n_engines=4, max_cycles=40)
    by_cycle = filter_healthy_baseline(df, "cycle_max", 10)
    assert by_cycle["cycle"].max() == 10
    assert len(by_cycle) == 40

    by_rul = filter_healthy_baseline(df, "rul_min", 30)
    assert by_rul["raw_rul"].min() == 30
    assert len(by_rul) == 40

    by_pct = filter_healthy_baseline(df, "lifecycle_pct", 0.25)
    assert len(by_pct) == 40

    with pytest.raises(ValueError, match="Unsupported baseline_mode"):
        filter_healthy_baseline(df, "invalid", 10)


def test_anomaly_score_direction_and_deviation_ranking() -> None:
    df = _make_fleet(n_engines=6, max_cycles=40)
    healthy = filter_healthy_baseline(df, "cycle_max", 10)
    sensors = ("sensor_2", "sensor_3", "sensor_4")
    spec = fit_feature_spec(healthy, candidate_columns=sensors)
    stats = compute_baseline_sensor_stats(healthy, spec.base_columns)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("isolation_forest", IsolationForest(n_estimators=50, random_state=42)),
        ]
    )
    pipe.fit(build_feature_matrix(healthy, spec))
    preproc = {
        "feature_spec": spec.to_dict(),
        "threshold": 0.05,
        "baseline_stats": stats,
    }

    normal_row = healthy.iloc[[0]].copy()
    extreme_row = healthy.iloc[[0]].copy()
    extreme_row["sensor_4"] = 500.0  # Huge univariate spike

    scores = score_anomaly_rows(
        pd.concat([normal_row, extreme_row], ignore_index=True),
        model=pipe,
        preprocessor=preproc,
        top_k=3,
    )
    # Higher score = more anomalous, and sensor_4 must rank #1 contributor
    assert scores[1]["anomaly_score"] > scores[0]["anomaly_score"]
    assert scores[1]["raw_model_score"] == pytest.approx(-scores[1]["anomaly_score"])
    assert scores[1]["top_deviations"][0]["sensor"] == "sensor_4"
    assert scores[1]["top_deviations"][0]["z_score"] > 100.0


def test_rul_cv_smoke_evaluates_capped_against_uncapped_raw_rul() -> None:
    df = _make_fleet(n_engines=10, max_cycles=40)
    candidate = ModelCandidate(
        candidate_id="ridge__capped_125__temp_w5",
        algorithm="ridge",
        target_strategy="capped_125",
        feature_mode="causal_temporal",
        window_size=5,
        params={"alpha": 1.0},
    )
    res = evaluate_candidate_cv(df, candidate=candidate, n_splits=5, rul_cap=20)
    assert res["overall_uncapped"]["n_samples"] == len(df)
    assert res["near_eol_le_20"]["n_samples"] == 210  # 10 engines * cycles with raw_rul 0..20
    assert res["overall_uncapped"]["rmse"] >= 0.0
    assert res["avg_dropped_columns"] == pytest.approx(7.0)  # op_setting_3 + 6 constant sensors
