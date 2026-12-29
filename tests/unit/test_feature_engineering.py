"""Unit tests for leakage-free, strictly causal feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.features.engineering import (
    FeatureSpec,
    build_feature_matrix,
    build_last_row_features,
    fit_feature_spec,
)


def _synthetic_engines() -> pd.DataFrame:
    rows = []
    for eid, base in ((1, 10.0), (2, 50.0)):
        for c in range(1, 7):
            rows.append(
                {
                    "engine_id": eid,
                    "cycle": c,
                    "sensor_a": base + c * 2.0,
                    "sensor_b": base - c * 0.5,
                    "sensor_const": 100.0,
                }
            )
    return pd.DataFrame(rows)


def test_fit_feature_spec_drops_constant_columns_and_roundtrips() -> None:
    df = _synthetic_engines()
    spec = fit_feature_spec(
        df,
        candidate_columns=("sensor_a", "sensor_b", "sensor_const"),
        feature_mode="causal_temporal",
        window_size=3,
        include_cycle=False,
    )
    assert spec.base_columns == ("sensor_a", "sensor_b")
    assert spec.dropped_columns == ("sensor_const",)
    assert spec.requires_temporal_history is True
    assert len(spec.output_columns) == 8  # 2 base + 2*3 temporal

    restored = FeatureSpec.from_dict(spec.to_dict())
    assert restored == spec


def test_instantaneous_spec_flags_no_temporal_history() -> None:
    df = _synthetic_engines()
    spec = fit_feature_spec(
        df,
        candidate_columns=("sensor_a", "sensor_b"),
        feature_mode="instantaneous",
        window_size=1,
    )
    assert spec.requires_temporal_history is False
    mat = build_feature_matrix(df, spec)
    assert list(mat.columns) == ["sensor_a", "sensor_b"]
    assert mat.isna().sum().sum() == 0


def test_temporal_features_are_strictly_causal_no_future_leakage() -> None:
    df = _synthetic_engines()
    spec = fit_feature_spec(
        df,
        candidate_columns=("sensor_a", "sensor_b"),
        feature_mode="causal_temporal",
        window_size=3,
    )
    baseline = build_feature_matrix(df, spec)

    mutated = df.copy()
    # Wildly corrupt future cycles (> 3) of engine 1 and ALL of engine 2.
    mutated.loc[(mutated["engine_id"] == 1) & (mutated["cycle"] > 3), "sensor_a"] = 99999.0
    mutated.loc[mutated["engine_id"] == 2, "sensor_a"] = -88888.0
    after = build_feature_matrix(mutated, spec)

    mask = (df["engine_id"] == 1) & (df["cycle"] <= 3)
    pd.testing.assert_frame_equal(baseline.loc[mask], after.loc[mask])


def test_cycle_1_has_no_nans_and_exact_rolling_values() -> None:
    df = _synthetic_engines()
    spec = fit_feature_spec(
        df,
        candidate_columns=("sensor_a",),
        feature_mode="causal_temporal",
        window_size=3,
    )
    mat = build_feature_matrix(df, spec)
    assert mat.isna().sum().sum() == 0

    # Engine 1: sensor_a = [12, 14, 16, 18, 20, 22]
    assert mat.loc[0, "sensor_a_roll_mean_3"] == pytest.approx(12.0)
    assert mat.loc[0, "sensor_a_roll_std_3"] == pytest.approx(0.0)
    assert mat.loc[0, "sensor_a_delta_1"] == pytest.approx(0.0)

    # Cycle 3 window = [12, 14, 16] -> mean=14, sample std=2, delta=2
    assert mat.loc[2, "sensor_a_roll_mean_3"] == pytest.approx(14.0)
    assert mat.loc[2, "sensor_a_roll_std_3"] == pytest.approx(np.std([12, 14, 16], ddof=1))
    assert mat.loc[2, "sensor_a_delta_1"] == pytest.approx(2.0)


def test_shuffled_input_preserves_index_alignment_and_single_row_helper() -> None:
    df = _synthetic_engines()
    spec = fit_feature_spec(
        df,
        candidate_columns=("sensor_a",),
        feature_mode="causal_temporal",
        window_size=3,
    )
    expected = build_feature_matrix(df, spec)
    shuffled = df.sample(frac=1.0, random_state=7)
    actual = build_feature_matrix(shuffled, spec).loc[df.index]
    pd.testing.assert_frame_equal(expected, actual)

    e1_hist = df[df["engine_id"] == 1].iloc[:4]
    last_row = build_last_row_features(e1_hist, spec)
    assert last_row.shape == (1, len(spec.output_columns))
    assert last_row.loc[0, "sensor_a_roll_mean_3"] == pytest.approx(16.0)
