"""Strictly causal feature engineering for NASA C-MAPSS trajectories.

Design guarantees:
- Zero future leakage: all rolling/difference features are backward-looking per engine_id.
  Modifying row (t + 1) can never alter features computed at row t.
- Shared offline/online contract: exact same transformation code is intended for both
  Phase 3 training/evaluation and Phase 4 FastAPI runtime inference.
- Single-observation safety: FeatureSpec explicitly declares requires_temporal_history
  and window_size so callers never silently pass single rows into temporal models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import pandas as pd

FeatureMode = Literal["instantaneous", "causal_temporal"]


@dataclass(frozen=True)
class FeatureSpec:
    """Serializable contract describing the exact feature transformation."""

    base_columns: tuple[str, ...]
    feature_mode: FeatureMode
    window_size: int
    include_cycle: bool
    output_columns: tuple[str, ...]
    dropped_columns: tuple[str, ...]
    min_std_threshold: float

    @property
    def requires_temporal_history(self) -> bool:
        return self.feature_mode == "causal_temporal" and self.window_size > 1

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["requires_temporal_history"] = self.requires_temporal_history
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureSpec:
        return cls(
            base_columns=tuple(data["base_columns"]),
            feature_mode=data["feature_mode"],
            window_size=int(data["window_size"]),
            include_cycle=bool(data["include_cycle"]),
            output_columns=tuple(data["output_columns"]),
            dropped_columns=tuple(data["dropped_columns"]),
            min_std_threshold=float(data["min_std_threshold"]),
        )


def select_informative_columns(
    train_df: pd.DataFrame,
    candidate_columns: tuple[str, ...],
    min_std: float = 1e-6,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Select non-constant columns using training data ONLY.

    Returns:
        (kept_columns, dropped_columns)
    """
    if train_df.empty:
        raise ValueError("train_df must be non-empty when selecting informative columns.")
    kept: list[str] = []
    dropped: list[str] = []
    for col in candidate_columns:
        std_val = float(train_df[col].std(ddof=0))
        if std_val <= min_std:
            dropped.append(col)
        else:
            kept.append(col)
    if not kept:
        raise ValueError("All candidate columns were dropped as constant/near-constant.")
    return tuple(kept), tuple(dropped)


def compute_output_columns(
    base_columns: tuple[str, ...],
    feature_mode: FeatureMode,
    window_size: int,
    include_cycle: bool = False,
) -> tuple[str, ...]:
    """Return deterministic ordered feature column names for a configuration."""
    if feature_mode == "causal_temporal" and window_size < 2:
        raise ValueError(f"causal_temporal mode requires window_size >= 2, got {window_size}")
    if feature_mode == "instantaneous" and window_size != 1:
        raise ValueError(f"instantaneous mode requires window_size == 1, got {window_size}")

    cols: list[str] = []
    if include_cycle:
        cols.append("cycle")
    cols.extend(base_columns)
    if feature_mode == "causal_temporal":
        for col in base_columns:
            cols.append(f"{col}_roll_mean_{window_size}")
            cols.append(f"{col}_roll_std_{window_size}")
            cols.append(f"{col}_delta_1")
    return tuple(cols)


def fit_feature_spec(
    train_df: pd.DataFrame,
    candidate_columns: tuple[str, ...],
    feature_mode: FeatureMode = "instantaneous",
    window_size: int = 1,
    include_cycle: bool = False,
    min_std_threshold: float = 1e-6,
) -> FeatureSpec:
    """Fit a FeatureSpec strictly on the provided training split."""
    kept, dropped = select_informative_columns(
        train_df=train_df,
        candidate_columns=candidate_columns,
        min_std=min_std_threshold,
    )
    output_columns = compute_output_columns(
        base_columns=kept,
        feature_mode=feature_mode,
        window_size=window_size,
        include_cycle=include_cycle,
    )
    return FeatureSpec(
        base_columns=kept,
        feature_mode=feature_mode,
        window_size=window_size,
        include_cycle=include_cycle,
        output_columns=output_columns,
        dropped_columns=dropped,
        min_std_threshold=min_std_threshold,
    )


def build_feature_matrix(
    df: pd.DataFrame,
    spec: FeatureSpec,
    group_col: str = "engine_id",
) -> pd.DataFrame:
    """Compute strictly causal features aligned to df's row order.

    Input must contain group_col, 'cycle', and all columns in spec.base_columns.
    """
    required = {group_col, "cycle", *spec.base_columns}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {missing}")
    if df.empty:
        return pd.DataFrame(columns=list(spec.output_columns), dtype="float64")

    # Sort deterministically by (group_col, cycle) so rolling/diff are always causal,
    # then restore original index ordering before returning.
    ordered = df.sort_values([group_col, "cycle"], kind="mergesort")
    feature_data: dict[str, pd.Series] = {}

    if spec.include_cycle:
        feature_data["cycle"] = ordered["cycle"].astype("float64")
    for col in spec.base_columns:
        feature_data[col] = ordered[col].astype("float64")

    if spec.feature_mode == "causal_temporal":
        grouped = ordered.groupby(group_col, sort=False)
        for col in spec.base_columns:
            series_grp = grouped[col]
            roll_mean = (
                series_grp.rolling(window=spec.window_size, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            # Sample std is undefined on a 1-row window (cycle 1); fill with 0.0 cleanly.
            roll_std = (
                series_grp.rolling(window=spec.window_size, min_periods=1)
                .std(ddof=1)
                .reset_index(level=0, drop=True)
                .fillna(0.0)
            )
            delta_1 = series_grp.diff(periods=1).fillna(0.0)
            feature_data[f"{col}_roll_mean_{spec.window_size}"] = roll_mean.astype("float64")
            feature_data[f"{col}_roll_std_{spec.window_size}"] = roll_std.astype("float64")
            feature_data[f"{col}_delta_1"] = delta_1.astype("float64")

    features = pd.DataFrame(feature_data, index=ordered.index)
    features = features.loc[df.index, list(spec.output_columns)]
    return features.astype("float64")


def build_last_row_features(
    history_df: pd.DataFrame,
    spec: FeatureSpec,
    group_col: str = "engine_id",
) -> pd.DataFrame:
    """Compute causal features for the latest cycle in a single trajectory history."""
    if history_df.empty:
        raise ValueError("history_df must contain at least one observation.")
    if history_df[group_col].nunique() != 1:
        raise ValueError("history_df must represent a single engine/session trajectory.")
    ordered = history_df.sort_values("cycle", kind="mergesort")
    matrix = build_feature_matrix(ordered, spec=spec, group_col=group_col)
    return matrix.iloc[[-1]].reset_index(drop=True)
