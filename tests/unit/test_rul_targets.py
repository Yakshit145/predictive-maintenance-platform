"""Unit tests for train and test RUL target construction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml.data.config import DatasetValidationError
from ml.data.loader import load_rul_file, load_trajectory_file
from ml.data.targets import add_train_rul_targets, build_test_rul_tables

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def test_train_rul_raw_and_capped() -> None:
    train_df = load_trajectory_file(SAMPLE_DIR / "sample_train.txt", role="train")
    labeled = add_train_rul_targets(train_df, cap_cycles=2)

    e1 = labeled[labeled["engine_id"] == 1].reset_index(drop=True)
    assert list(e1["raw_rul"]) == [3, 2, 1, 0]
    assert list(e1["capped_rul"]) == [2, 2, 1, 0]

    e2 = labeled[labeled["engine_id"] == 2].reset_index(drop=True)
    assert list(e2["raw_rul"]) == [2, 1, 0]
    assert list(e2["capped_rul"]) == [2, 1, 0]


def test_train_rul_rejects_invalid_cap_or_empty_df() -> None:
    train_df = load_trajectory_file(SAMPLE_DIR / "sample_train.txt", role="train")
    with pytest.raises(DatasetValidationError, match="cap_cycles"):
        add_train_rul_targets(train_df, cap_cycles=0)
    with pytest.raises(DatasetValidationError, match="empty"):
        add_train_rul_targets(pd.DataFrame())


def test_test_rul_reconstruction_never_assumes_last_cycle_is_zero() -> None:
    test_df = load_trajectory_file(SAMPLE_DIR / "sample_test.txt", role="test")
    rul_df = load_rul_file(SAMPLE_DIR / "sample_rul.txt")

    last_cycle, trajectory = build_test_rul_tables(test_df, rul_df)

    # Engine 1: observed cycles 1..3, final_rul = 15
    assert int(last_cycle.loc[last_cycle["engine_id"] == 1, "cycle"].iloc[0]) == 3
    assert int(last_cycle.loc[last_cycle["engine_id"] == 1, "actual_rul"].iloc[0]) == 15
    e1_traj = trajectory[trajectory["engine_id"] == 1].reset_index(drop=True)
    assert list(e1_traj["actual_rul"]) == [17, 16, 15]

    # Engine 2: observed cycles 1..2, final_rul = 42
    assert int(last_cycle.loc[last_cycle["engine_id"] == 2, "cycle"].iloc[0]) == 2
    assert int(last_cycle.loc[last_cycle["engine_id"] == 2, "actual_rul"].iloc[0]) == 42
    e2_traj = trajectory[trajectory["engine_id"] == 2].reset_index(drop=True)
    assert list(e2_traj["actual_rul"]) == [43, 42]
