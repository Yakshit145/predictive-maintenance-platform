"""Remaining Useful Life (RUL) label construction for train and test subsets.

Rules enforced:
- Training trajectories run to simulated failure: raw_rul = max_cycle(engine) - cycle.
  Optionally adds piecewise-linear capped target column without overwriting raw_rul.
- Test trajectories are truncated BEFORE failure: RUL_FD00X.txt provides actual_rul
  at the final observed cycle (T_obs). Earlier cycles satisfy:
  actual_rul(t) = actual_rul(T_obs) + (T_obs - t).
  Never assume T_obs represents failure (RUL = 0).
"""

from __future__ import annotations

import pandas as pd

from ml.data.config import DatasetValidationError
from ml.data.loader import validate_test_rul_alignment


def add_train_rul_targets(train_df: pd.DataFrame, cap_cycles: int | None = None) -> pd.DataFrame:
    """Return a copy of train_df with raw_rul (and optional capped_rul) attached."""
    if train_df.empty:
        raise DatasetValidationError("Cannot compute train RUL on an empty DataFrame.")
    if cap_cycles is not None and cap_cycles <= 0:
        raise DatasetValidationError(f"cap_cycles must be > 0, got {cap_cycles}")

    result = train_df.copy()
    max_cycle_per_engine = result.groupby("engine_id")["cycle"].transform("max")
    raw_rul = (max_cycle_per_engine - result["cycle"]).astype("int64")

    if (raw_rul < 0).any():
        raise DatasetValidationError("Computed negative raw_rul in training data.")

    result["raw_rul"] = raw_rul
    if cap_cycles is not None:
        result["capped_rul"] = raw_rul.clip(upper=cap_cycles).astype("int64")
    return result


def build_test_rul_tables(
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct separate offline evaluation label tables for truncated test engines.

    Returns:
        (last_cycle_labels, trajectory_labels)
        - last_cycle_labels: Official benchmark evaluation rows (one row per engine at T_obs).
        - trajectory_labels: Diagnostic rows reconstructing actual_rul(t) for t <= T_obs.
    """
    validate_test_rul_alignment(test_df, rul_df)

    obs_bounds = (
        test_df.groupby("engine_id", as_index=False)["cycle"]
        .max()
        .rename(columns={"cycle": "final_observed_cycle"})
    )
    last_cycle_labels = (
        obs_bounds.merge(rul_df[["engine_id", "final_rul"]], on="engine_id", how="inner")
        .rename(
            columns={
                "final_observed_cycle": "cycle",
                "final_rul": "actual_rul",
            }
        )
        .sort_values("engine_id", kind="mergesort")
        .reset_index(drop=True)
    )

    trajectory_labels = (
        test_df[["engine_id", "cycle"]]
        .merge(obs_bounds, on="engine_id", how="inner")
        .merge(rul_df[["engine_id", "final_rul"]], on="engine_id", how="inner")
    )
    trajectory_labels["actual_rul"] = (
        trajectory_labels["final_rul"]
        + (trajectory_labels["final_observed_cycle"] - trajectory_labels["cycle"])
    ).astype("int64")

    trajectory_labels = (
        trajectory_labels[["engine_id", "cycle", "actual_rul"]]
        .sort_values(["engine_id", "cycle"], kind="mergesort")
        .reset_index(drop=True)
    )
    return last_cycle_labels, trajectory_labels
