"""Unsupervised Isolation Forest anomaly detection training on healthy train baseline.

STRICT RULES:
- Unsupervised ONLY: never invents anomaly labels and never reads test data.
- Score convention: anomaly_score = -decision_function(X) so HIGHER = MORE ANOMALOUS.
- Explains detections using univariate standardized z-score deviations relative to the
  healthy training baseline (explicitly NOT exact Isolation Forest Shapley attributions).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.data.config import (
    PROJECT_ROOT,
    SENSOR_COLUMNS,
    load_dataset_config,
)
from ml.features.engineering import build_feature_matrix, fit_feature_spec
from ml.training.registry import save_artifact_bundle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def filter_healthy_baseline(
    df: pd.DataFrame,
    baseline_mode: str,
    baseline_value: float,
) -> pd.DataFrame:
    """Select healthy baseline rows strictly according to the justified rule."""
    if baseline_mode == "cycle_max":
        mask = df["cycle"] <= int(baseline_value)
    elif baseline_mode == "rul_min":
        mask = df["raw_rul"] >= float(baseline_value)
    elif baseline_mode == "lifecycle_pct":
        max_cycle = df.groupby("engine_id")["cycle"].transform("max")
        mask = (df["cycle"] / max_cycle) <= float(baseline_value)
    else:
        raise ValueError(
            f"Unsupported baseline_mode '{baseline_mode}'. "
            "Use 'cycle_max', 'rul_min', or 'lifecycle_pct'."
        )
    subset = df.loc[mask].copy()
    if subset.empty:
        raise ValueError("Healthy baseline filter produced zero rows.")
    return subset


def compute_baseline_sensor_stats(
    healthy_df: pd.DataFrame,
    columns: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for col in columns:
        series = healthy_df[col].astype("float64")
        std_val = float(series.std(ddof=1))
        stats[col] = {
            "mean": float(series.mean()),
            "std": std_val if std_val > 1e-12 else 1e-12,
            "median": float(series.median()),
            "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    return stats


def score_anomaly_rows(
    df: pd.DataFrame,
    model: Pipeline,
    preprocessor: dict[str, Any],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Score observations and attach top-k univariate z-score sensor deviations."""
    from ml.features.engineering import FeatureSpec

    spec = FeatureSpec.from_dict(preprocessor["feature_spec"])
    threshold = float(preprocessor["threshold"])
    baseline_stats: dict[str, dict[str, float]] = preprocessor["baseline_stats"]

    x_mat = build_feature_matrix(df, spec=spec)
    raw_scores = model.decision_function(x_mat)
    # Negate so HIGHER score always means MORE anomalous.
    anomaly_scores = -raw_scores

    results: list[dict[str, Any]] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        raw_s = float(raw_scores[idx])
        anom_s = float(anomaly_scores[idx])
        deviations: list[dict[str, Any]] = []
        for sensor in spec.base_columns:
            st = baseline_stats[sensor]
            val = float(row[sensor])
            z_score = (val - st["mean"]) / st["std"]
            deviations.append(
                {
                    "sensor": sensor,
                    "value": val,
                    "baseline_mean": st["mean"],
                    "baseline_std": st["std"],
                    "z_score": float(z_score),
                    "abs_z_score": float(abs(z_score)),
                }
            )
        deviations.sort(key=lambda item: item["abs_z_score"], reverse=True)
        top_devs = [
            {k: v for k, v in item.items() if k != "abs_z_score"} for item in deviations[:top_k]
        ]

        results.append(
            {
                "raw_model_score": raw_s,
                "anomaly_score": anom_s,
                "threshold_used": threshold,
                "is_anomaly": bool(anom_s >= threshold),
                "top_deviations": top_devs,
            }
        )
    return results


def train_and_save_anomaly_model(
    version: str,
    baseline_mode: str,
    baseline_value: float,
    baseline_rationale: str,
    subset: str | None = None,
    threshold_percentile: float = 99.0,
    n_splits: int = 5,
    n_estimators: int = 200,
    overwrite: bool = False,
) -> Path:
    cfg = load_dataset_config(subset=subset)
    train_csv = cfg.processed_dir / f"train_{cfg.subset}_validated.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Missing validated train CSV: {train_csv}")

    train_df = pd.read_csv(train_csv)
    splitter = GroupKFold(n_splits=n_splits)
    groups = train_df["engine_id"].to_numpy()

    oof_healthy_scores: list[float] = []
    oof_mid_scores: list[float] = []
    oof_late_scores: list[float] = []
    oof_healthy_engine_scores: list[tuple[int, float]] = []

    for tr_idx, val_idx in splitter.split(train_df, groups=groups):
        tr_df = train_df.iloc[tr_idx]
        val_df = train_df.iloc[val_idx]

        tr_healthy = filter_healthy_baseline(tr_df, baseline_mode, baseline_value)
        val_healthy = filter_healthy_baseline(val_df, baseline_mode, baseline_value)
        val_mid = val_df[(val_df["raw_rul"] > 50) & (val_df["raw_rul"] <= 100)]
        val_late = val_df[val_df["raw_rul"] <= 30]

        spec = fit_feature_spec(
            train_df=tr_healthy,
            candidate_columns=SENSOR_COLUMNS,
            feature_mode="instantaneous",
            window_size=1,
            include_cycle=False,
            min_std_threshold=1e-6,
        )
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=n_estimators,
                        contamination="auto",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(build_feature_matrix(tr_healthy, spec=spec))

        h_scores = -pipe.decision_function(build_feature_matrix(val_healthy, spec=spec))
        oof_healthy_scores.extend(h_scores.tolist())
        for eid, sc in zip(val_healthy["engine_id"].to_numpy(), h_scores, strict=True):
            oof_healthy_engine_scores.append((int(eid), float(sc)))
        if not val_mid.empty:
            oof_mid_scores.extend(
                (-pipe.decision_function(build_feature_matrix(val_mid, spec=spec))).tolist()
            )
        if not val_late.empty:
            oof_late_scores.extend(
                (-pipe.decision_function(build_feature_matrix(val_late, spec=spec))).tolist()
            )

    # Set threshold strictly from OUT-OF-FOLD healthy validation score distribution.
    threshold = float(np.percentile(np.asarray(oof_healthy_scores), threshold_percentile))

    healthy_arr = np.asarray(oof_healthy_scores)
    mid_arr = np.asarray(oof_mid_scores)
    late_arr = np.asarray(oof_late_scores)

    cv_diagnostics = {
        "n_splits": n_splits,
        "threshold_percentile_oof_healthy": threshold_percentile,
        "threshold_used": threshold,
        "score_direction": "higher_is_more_anomalous (-decision_function)",
        "oof_healthy_row_count": int(len(healthy_arr)),
        "oof_healthy_score_mean": float(healthy_arr.mean()),
        "oof_healthy_score_std": float(healthy_arr.std()),
        "oof_healthy_flagged_rate": float((healthy_arr >= threshold).mean()),
        "oof_mid_life_50_100_flagged_rate": float((mid_arr >= threshold).mean())
        if mid_arr.size
        else None,
        "oof_late_le_30_flagged_rate": float((late_arr >= threshold).mean())
        if late_arr.size
        else None,
        "unsupervised_note": (
            "FD001 has no ground-truth anomaly labels. Flagged rates by RUL band are "
            "unsupervised sensitivity sanity checks, NOT classification precision/recall/F1."
        ),
    }

    # Fit final unsupervised model strictly on healthy baseline rows of full train_FD001.
    full_healthy = filter_healthy_baseline(train_df, baseline_mode, baseline_value)
    final_spec = fit_feature_spec(
        train_df=full_healthy,
        candidate_columns=SENSOR_COLUMNS,
        feature_mode="instantaneous",
        window_size=1,
        include_cycle=False,
        min_std_threshold=1e-6,
    )
    final_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination="auto",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    final_pipeline.fit(build_feature_matrix(full_healthy, spec=final_spec))
    baseline_stats = compute_baseline_sensor_stats(full_healthy, final_spec.base_columns)

    preprocessor_payload = {
        "feature_spec": final_spec.to_dict(),
        "threshold": threshold,
        "score_direction": "higher_is_more_anomalous",
        "baseline_rule": {"mode": baseline_mode, "value": baseline_value},
        "baseline_stats": baseline_stats,
    }
    manifest_fields = {
        "model_type": "anomaly_detector",
        "subset": cfg.subset,
        "version": version,
        "algorithm": "isolation_forest",
        "hyperparameters": {
            "n_estimators": n_estimators,
            "contamination": "auto",
            "random_state": 42,
        },
        "baseline_rule": {
            "mode": baseline_mode,
            "value": baseline_value,
            "healthy_row_count": int(len(full_healthy)),
            "healthy_engine_count": int(full_healthy["engine_id"].nunique()),
            "fraction_of_train": float(len(full_healthy) / len(train_df)),
            "rationale": baseline_rationale,
        },
        "feature_config": final_spec.to_dict(),
        "threshold_used": threshold,
        "threshold_percentile": threshold_percentile,
        "score_direction": "higher_is_more_anomalous (-decision_function)",
        "explanation_method": (
            "univariate_z_score_vs_healthy_training_baseline (not TreeSHAP attribution)"
        ),
        "cv_diagnostics": cv_diagnostics,
        "test_set_used_during_training": False,
    }

    artifact_dir = PROJECT_ROOT / "artifacts" / "anomaly" / version
    saved_dir = save_artifact_bundle(
        artifact_dir=artifact_dir,
        model=final_pipeline,
        preprocessor=preprocessor_payload,
        manifest_fields=manifest_fields,
        extra_json_files={"baseline_stats.json": baseline_stats},
        overwrite=overwrite,
    )

    reports_dir = cfg.processed_dir / "ml_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / f"anomaly_cv_diagnostics_{cfg.subset}.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest_fields, handle, indent=2)

    logger.info("Frozen anomaly artifact saved to %s (threshold=%.5f)", saved_dir, threshold)
    return saved_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train unsupervised Isolation Forest anomaly model."
    )
    parser.add_argument("--subset", default=None)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--baseline-mode",
        choices=["cycle_max", "rul_min", "lifecycle_pct"],
        required=True,
    )
    parser.add_argument("--baseline-value", type=float, required=True)
    parser.add_argument("--threshold-percentile", type=float, default=99.0)
    parser.add_argument("--rationale", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    train_and_save_anomaly_model(
        version=args.version,
        baseline_mode=args.baseline_mode,
        baseline_value=args.baseline_value,
        baseline_rationale=args.rationale,
        subset=args.subset,
        threshold_percentile=args.threshold_percentile,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
