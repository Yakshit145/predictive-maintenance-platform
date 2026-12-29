"""Engine-grouped CV benchmarking and artifact freezing for FD001 RUL models.

STRICT LEAKAGE RULES:
- Reads ONLY train_<subset>_validated.csv. Never loads test data or RUL_<subset>.txt.
- Uses GroupKFold(n_splits=5) grouped strictly by engine_id.
- Fits informative-column selection and scaling strictly inside each training fold.
- Evaluates ALL models (both raw_linear and capped_125 trained) against true UNCAPPED raw_rul.
- Separates benchmarking (`--mode benchmark`) from freezing the selected model (`--mode finalize`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.data.config import (
    OP_SETTING_COLUMNS,
    PROJECT_ROOT,
    SENSOR_COLUMNS,
    load_dataset_config,
)
from ml.features.engineering import (
    FeatureMode,
    build_feature_matrix,
    fit_feature_spec,
)
from ml.training.metrics import compute_regression_metrics, evaluate_with_near_eol_slice
from ml.training.registry import save_artifact_bundle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

CANDIDATE_RAW_COLUMNS: tuple[str, ...] = OP_SETTING_COLUMNS + SENSOR_COLUMNS


@dataclass(frozen=True)
class ModelCandidate:
    candidate_id: str
    algorithm: str
    target_strategy: str  # "raw_linear" | "capped_125"
    feature_mode: FeatureMode  # "instantaneous" | "causal_temporal"
    window_size: int
    params: dict[str, Any]


def _build_estimator(algorithm: str, params: dict[str, Any]) -> Pipeline:
    if algorithm == "ridge":
        est: Any = Ridge(**params)
    elif algorithm == "random_forest":
        est = RandomForestRegressor(**params)
    elif algorithm == "hist_gbr":
        est = HistGradientBoostingRegressor(**params)
    elif algorithm == "xgboost":
        from xgboost import XGBRegressor

        est = XGBRegressor(**params)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return Pipeline([("scaler", StandardScaler()), ("regressor", est)])


def build_candidate_grid(window_size: int = 10) -> list[ModelCandidate]:
    """Construct the approved comparison grid: 2 targets x 2 feature sets x 4 algorithms."""
    algos: list[tuple[str, dict[str, Any]]] = [
        ("ridge", {"alpha": 10.0}),
        (
            "random_forest",
            {
                "n_estimators": 200,
                "max_depth": 12,
                "min_samples_leaf": 4,
                "random_state": 42,
                "n_jobs": -1,
            },
        ),
        (
            "hist_gbr",
            {
                "max_iter": 250,
                "learning_rate": 0.05,
                "max_depth": 6,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "random_state": 42,
            },
        ),
        (
            "xgboost",
            {
                "n_estimators": 250,
                "learning_rate": 0.05,
                "max_depth": 4,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
                "objective": "reg:squarederror",
                "random_state": 42,
                "n_jobs": -1,
            },
        ),
    ]

    # Verify XGBoost availability transparently (do not silently drop without logging).
    try:
        import xgboost  # noqa: F401
    except ImportError:
        logger.warning("xgboost is not installed; skipping xgboost candidates.")
        algos = [item for item in algos if item[0] != "xgboost"]

    candidates: list[ModelCandidate] = []
    for target in ("raw_linear", "capped_125"):
        for feat_mode, w_size in (("instantaneous", 1), ("causal_temporal", window_size)):
            feat_tag = "inst" if feat_mode == "instantaneous" else f"temp_w{w_size}"
            for algo, params in algos:
                cid = f"{algo}__{target}__{feat_tag}"
                candidates.append(
                    ModelCandidate(
                        candidate_id=cid,
                        algorithm=algo,
                        target_strategy=target,
                        feature_mode=feat_mode,
                        window_size=w_size,
                        params=params,
                    )
                )
    return candidates


def evaluate_candidate_cv(
    train_df: pd.DataFrame,
    candidate: ModelCandidate,
    n_splits: int = 5,
    rul_cap: int = 125,
) -> dict[str, Any]:
    """Run strict engine-grouped CV for a single candidate."""
    splitter = GroupKFold(n_splits=n_splits)
    groups = train_df["engine_id"].to_numpy()
    y_true_uncapped = train_df["raw_rul"].to_numpy(dtype=np.float64)
    y_target = (
        y_true_uncapped
        if candidate.target_strategy == "raw_linear"
        else np.minimum(y_true_uncapped, float(rul_cap))
    )

    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    fold_rmses: list[float] = []
    fold_near_eol_rmses: list[float] = []
    dropped_counts: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splitter.split(train_df, y_target, groups)):
        tr_df = train_df.iloc[tr_idx]
        val_df = train_df.iloc[val_idx]

        # Fit feature selection strictly inside this training fold.
        spec = fit_feature_spec(
            train_df=tr_df,
            candidate_columns=CANDIDATE_RAW_COLUMNS,
            feature_mode=candidate.feature_mode,
            window_size=candidate.window_size,
            include_cycle=False,
            min_std_threshold=1e-6,
        )
        dropped_counts.append(len(spec.dropped_columns))

        x_tr = build_feature_matrix(tr_df, spec=spec)
        x_val = build_feature_matrix(val_df, spec=spec)
        pipeline = _build_estimator(candidate.algorithm, candidate.params)
        pipeline.fit(x_tr, y_target[tr_idx])

        # Clip negative RUL predictions at 0.0 (RUL cannot be negative physically).
        preds = np.clip(pipeline.predict(x_val), a_min=0.0, a_max=None)
        oof_preds[val_idx] = preds

        fold_metrics = compute_regression_metrics(y_true_uncapped[val_idx], preds)
        fold_rmses.append(float(fold_metrics["rmse"]))

        near_mask = y_true_uncapped[val_idx] <= float(rul_cap)
        near_metrics = compute_regression_metrics(
            y_true_uncapped[val_idx][near_mask],
            preds[near_mask],
        )
        fold_near_eol_rmses.append(float(near_metrics["rmse"]))
        logger.debug(
            "%s fold %d: rmse=%.3f near_eol_rmse=%.3f",
            candidate.candidate_id,
            fold_idx,
            fold_metrics["rmse"],
            near_metrics["rmse"],
        )

    oof_summary = evaluate_with_near_eol_slice(
        y_true_uncapped=y_true_uncapped,
        y_pred=oof_preds,
        slice_max_rul=float(rul_cap),
    )

    return {
        "candidate_id": candidate.candidate_id,
        "algorithm": candidate.algorithm,
        "target_strategy": candidate.target_strategy,
        "feature_mode": candidate.feature_mode,
        "window_size": candidate.window_size,
        "params": candidate.params,
        "n_splits": n_splits,
        "avg_dropped_columns": float(np.mean(dropped_counts)),
        "fold_rmse_mean": float(np.mean(fold_rmses)),
        "fold_rmse_std": float(np.std(fold_rmses, ddof=0)),
        "fold_near_eol_rmse_mean": float(np.mean(fold_near_eol_rmses)),
        "fold_near_eol_rmse_std": float(np.std(fold_near_eol_rmses, ddof=0)),
        **oof_summary,
    }


def run_benchmark(subset: str | None = None, window_size: int = 10, n_splits: int = 5) -> Path:
    cfg = load_dataset_config(subset=subset)
    train_csv = cfg.processed_dir / f"train_{cfg.subset}_validated.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Missing validated train CSV: {train_csv}")

    train_df = pd.read_csv(train_csv)
    grid = build_candidate_grid(window_size=window_size)
    logger.info(
        "Running %d-fold engine-grouped CV benchmark across %d candidates on %s...",
        n_splits,
        len(grid),
        cfg.subset,
    )

    results: list[dict[str, Any]] = []
    for candidate in grid:
        logger.info("Evaluating candidate: %s", candidate.candidate_id)
        results.append(
            evaluate_candidate_cv(
                train_df=train_df,
                candidate=candidate,
                n_splits=n_splits,
                rul_cap=cfg.rul_cap_cycles,
            )
        )

    out_dir = cfg.processed_dir / "ml_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"rul_cv_benchmark_{cfg.subset}.json"
    csv_path = out_dir / f"rul_cv_benchmark_{cfg.subset}.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "subset": cfg.subset,
                "n_splits": n_splits,
                "rul_cap_cycles": cfg.rul_cap_cycles,
                "evaluation_note": (
                    "All candidates (raw_linear and capped_125) are evaluated strictly "
                    "against true UNCAPPED raw_rul using engine-grouped GroupKFold CV."
                ),
                "results": results,
            },
            handle,
            indent=2,
        )

    flat_rows = []
    near_key = f"near_eol_le_{cfg.rul_cap_cycles}"
    for r in results:
        ov = r["overall_uncapped"]
        ne = r[near_key]
        flat_rows.append(
            {
                "candidate_id": r["candidate_id"],
                "algorithm": r["algorithm"],
                "target_strategy": r["target_strategy"],
                "feature_mode": r["feature_mode"],
                "window_size": r["window_size"],
                "overall_mae": round(ov["mae"], 4),
                "overall_rmse": round(ov["rmse"], 4),
                "overall_r2": round(ov["r2"], 4),
                "overall_phm_sum": round(ov["nasa_phm_score"], 2),
                "overall_phm_mean": round(ov["nasa_phm_mean"], 4),
                "near_eol_mae": round(ne["mae"], 4),
                "near_eol_rmse": round(ne["rmse"], 4),
                "near_eol_r2": round(ne["r2"], 4),
                "near_eol_phm_sum": round(ne["nasa_phm_score"], 2),
                "near_eol_phm_mean": round(ne["nasa_phm_mean"], 4),
                "fold_rmse_mean": round(r["fold_rmse_mean"], 4),
                "fold_rmse_std": round(r["fold_rmse_std"], 4),
                "fold_near_eol_rmse_mean": round(r["fold_near_eol_rmse_mean"], 4),
                "fold_near_eol_rmse_std": round(r["fold_near_eol_rmse_std"], 4),
            }
        )
    summary_df = (
        pd.DataFrame(flat_rows).sort_values("near_eol_rmse", ascending=True).reset_index(drop=True)
    )
    summary_df.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info("Saved CV benchmark results to %s and %s", json_path, csv_path)
    return json_path


def finalize_selected_model(
    candidate_id: str,
    version: str,
    selection_rationale: str,
    subset: str | None = None,
    window_size: int = 10,
    overwrite: bool = False,
) -> Path:
    """Refit the frozen chosen candidate on full train_FD001 and persist artifact bundle."""
    cfg = load_dataset_config(subset=subset)
    train_csv = cfg.processed_dir / f"train_{cfg.subset}_validated.csv"
    bench_json = cfg.processed_dir / "ml_reports" / f"rul_cv_benchmark_{cfg.subset}.json"
    if not train_csv.exists() or not bench_json.exists():
        raise FileNotFoundError("Run --mode benchmark first before --mode finalize.")

    with bench_json.open("r", encoding="utf-8") as handle:
        bench_data = json.load(handle)

    cv_entry = next(
        (item for item in bench_data["results"] if item["candidate_id"] == candidate_id),
        None,
    )
    if cv_entry is None:
        raise ValueError(f"Candidate '{candidate_id}' not found in {bench_json}")

    grid_map = {c.candidate_id: c for c in build_candidate_grid(window_size=window_size)}
    if candidate_id not in grid_map:
        raise ValueError(f"Candidate '{candidate_id}' not found in build_candidate_grid.")
    candidate = grid_map[candidate_id]

    train_df = pd.read_csv(train_csv)
    spec = fit_feature_spec(
        train_df=train_df,
        candidate_columns=CANDIDATE_RAW_COLUMNS,
        feature_mode=candidate.feature_mode,
        window_size=candidate.window_size,
        include_cycle=False,
        min_std_threshold=1e-6,
    )
    x_train = build_feature_matrix(train_df, spec=spec)
    y_train_raw = train_df["raw_rul"].to_numpy(dtype=np.float64)
    y_train_fit = (
        y_train_raw
        if candidate.target_strategy == "raw_linear"
        else np.minimum(y_train_raw, float(cfg.rul_cap_cycles))
    )

    pipeline = _build_estimator(candidate.algorithm, candidate.params)
    pipeline.fit(x_train, y_train_fit)

    artifact_dir = PROJECT_ROOT / "artifacts" / "rul" / version
    manifest_fields = {
        "model_type": "rul_regressor",
        "subset": cfg.subset,
        "version": version,
        "candidate_id": candidate.candidate_id,
        "algorithm": candidate.algorithm,
        "hyperparameters": candidate.params,
        "target_strategy": candidate.target_strategy,
        "rul_cap_cycles": cfg.rul_cap_cycles if candidate.target_strategy == "capped_125" else None,
        "clip_predictions_min": 0.0,
        "feature_config": spec.to_dict(),
        "train_row_count": int(len(train_df)),
        "train_engine_count": int(train_df["engine_id"].nunique()),
        "cv_metrics": {
            "n_splits": cv_entry["n_splits"],
            "overall_uncapped": cv_entry["overall_uncapped"],
            f"near_eol_le_{cfg.rul_cap_cycles}": cv_entry[f"near_eol_le_{cfg.rul_cap_cycles}"],
            "fold_rmse_mean": cv_entry["fold_rmse_mean"],
            "fold_rmse_std": cv_entry["fold_rmse_std"],
            "fold_near_eol_rmse_mean": cv_entry["fold_near_eol_rmse_mean"],
            "fold_near_eol_rmse_std": cv_entry["fold_near_eol_rmse_std"],
        },
        "selection_rationale": selection_rationale,
        "test_set_used_during_selection": False,
    }
    preprocessor_payload = {"feature_spec": spec.to_dict(), "clip_min": 0.0}

    saved_dir = save_artifact_bundle(
        artifact_dir=artifact_dir,
        model=pipeline,
        preprocessor=preprocessor_payload,
        manifest_fields=manifest_fields,
        overwrite=overwrite,
    )
    logger.info("Frozen RUL model artifact saved to %s", saved_dir)
    return saved_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RUL CV benchmarking & artifact freezing CLI.")
    parser.add_argument("--mode", choices=["benchmark", "finalize"], required=True)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--candidate", default=None, help="Candidate ID for --mode finalize.")
    parser.add_argument("--version", default=None, help="Artifact version for --mode finalize.")
    parser.add_argument("--rationale", default="", help="Selection rationale for manifest.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "benchmark":
        run_benchmark(subset=args.subset, window_size=args.window_size, n_splits=args.n_splits)
        return 0

    if not args.candidate or not args.version:
        parser.error("--candidate and --version are required for --mode finalize")
    finalize_selected_model(
        candidate_id=args.candidate,
        version=args.version,
        selection_rationale=args.rationale,
        subset=args.subset,
        window_size=args.window_size,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
