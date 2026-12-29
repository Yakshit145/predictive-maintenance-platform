"""One-time final evaluation of frozen RUL and anomaly artifacts on test_FD001.

STRICT SEPARATION:
- Reads frozen model bundles from artifacts/ after SHA-256 verification.
- Never tunes hyperparameters, alters thresholds, or selects models.
- Reports official last-cycle benchmark (n=100 engines at T_obs) separately from
  the diagnostic full-trajectory evaluation (n=13,096 rows).
- Saves all offline test outputs inside data/processed/ml_reports/ (never mixed with
  operational test sensor files).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.data.config import PROJECT_ROOT, load_dataset_config
from ml.features.engineering import FeatureSpec, build_feature_matrix
from ml.training.metrics import evaluate_with_near_eol_slice
from ml.training.registry import load_artifact_bundle
from ml.training.train_anomaly import score_anomaly_rows

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _generate_eval_plots(
    bench_json: dict[str, Any],
    last_cycle_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    threshold: float,
    out_dir: Path,
) -> list[str]:
    sns.set_theme(style="whitegrid")
    created: list[str] = []

    # 5. CV benchmark comparison bar chart (near-EOL RMSE vs overall RMSE)
    rows = []
    near_key = f"near_eol_le_{bench_json['rul_cap_cycles']}"
    for r in bench_json["results"]:
        rows.append(
            {
                "candidate": r["candidate_id"],
                "overall_rmse": r["overall_uncapped"]["rmse"],
                "near_eol_rmse": r[near_key]["rmse"],
            }
        )
    cdf = pd.DataFrame(rows).sort_values("near_eol_rmse")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    y = np.arange(len(cdf))
    h = 0.38
    ax.barh(y - h / 2, cdf["near_eol_rmse"], height=h, label="Near-EOL RMSE (RUL<=125)")
    ax.barh(y + h / 2, cdf["overall_rmse"], height=h, label="Overall Uncapped RMSE")
    ax.set_yticks(y)
    ax.set_yticklabels(cdf["candidate"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (cycles, lower is better)")
    ax.set_title("FD001 5-Fold Engine-Grouped CV Benchmark (Raw vs Capped-125, Inst vs Temporal)")
    ax.legend()
    fig.tight_layout()
    p5 = out_dir / "05_rul_cv_comparison.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    created.append(str(p5))

    # 6. Test Actual vs Predicted RUL (official last-cycle benchmark, n=100)
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.scatter(
        last_cycle_df["actual_rul"],
        last_cycle_df["predicted_rul"],
        alpha=0.8,
        color="#2563eb",
        edgecolor="white",
        linewidth=0.5,
    )
    max_val = max(
        float(last_cycle_df["actual_rul"].max()),
        float(last_cycle_df["predicted_rul"].max()),
    )
    ax.plot([0, max_val], [0, max_val], linestyle="--", color="#dc2626", label="Ideal (y = x)")
    ax.set_title("FD001 Final Test Evaluation: Actual vs Predicted RUL (n=100 at T_obs)")
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.legend()
    fig.tight_layout()
    p6 = out_dir / "06_test_actual_vs_predicted.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    created.append(str(p6))

    # 7. Test Residuals (predicted - actual) histogram + vs actual RUL
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.histplot(last_cycle_df["residual"], bins=18, kde=True, ax=axes[0], color="#0f766e")
    axes[0].axvline(0, color="#dc2626", linestyle="--")
    axes[0].set_title("Residual Distribution (Predicted - Actual, n=100)")
    axes[0].set_xlabel("Residual (cycles)")

    axes[1].scatter(last_cycle_df["actual_rul"], last_cycle_df["residual"], alpha=0.8)
    axes[1].axhline(0, color="#dc2626", linestyle="--")
    axes[1].set_title("Residuals vs Actual RUL (n=100 at T_obs)")
    axes[1].set_xlabel("Actual RUL (cycles)")
    axes[1].set_ylabel("Residual (cycles)")
    fig.tight_layout()
    p7 = out_dir / "07_test_residuals.png"
    fig.savefig(p7, dpi=140)
    plt.close(fig)
    created.append(str(p7))

    # 8. Unsupervised Anomaly Score by RUL bin on test trajectory (diagnostic only)
    merged = traj_df[["engine_id", "cycle", "actual_rul"]].merge(
        anomaly_df[["engine_id", "cycle", "anomaly_score"]],
        on=["engine_id", "cycle"],
        how="inner",
    )
    merged["rul_bin"] = pd.cut(
        merged["actual_rul"],
        bins=[-1, 25, 50, 75, 100, 125, 150, 200, 1000],
        labels=["0-25", "26-50", "51-75", "76-100", "101-125", "126-150", "151-200", "201+"],
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.boxplot(data=merged, x="rul_bin", y="anomaly_score", ax=ax, color="#93c5fd")
    ax.axhline(threshold, color="#dc2626", linestyle="--", label=f"Threshold={threshold:.4f}")
    ax.set_title("Test Diagnostic: Unsupervised Anomaly Score vs True RUL Bin (No Labels)")
    ax.set_xlabel("True Test RUL Bin (cycles)")
    ax.set_ylabel("Anomaly Score (higher = more anomalous)")
    ax.legend()
    fig.tight_layout()
    p8 = out_dir / "08_anomaly_score_by_rul.png"
    fig.savefig(p8, dpi=140)
    plt.close(fig)
    created.append(str(p8))

    return created


def run_final_evaluation(
    rul_version: str,
    anomaly_version: str,
    subset: str | None = None,
) -> Path:
    cfg = load_dataset_config(subset=subset)
    test_csv = cfg.processed_dir / f"test_{cfg.subset}_validated.csv"
    last_labels_csv = cfg.processed_dir / f"test_{cfg.subset}_last_cycle_labels.csv"
    traj_labels_csv = cfg.processed_dir / f"test_{cfg.subset}_trajectory_labels.csv"
    bench_json_path = cfg.processed_dir / "ml_reports" / f"rul_cv_benchmark_{cfg.subset}.json"

    for p in (test_csv, last_labels_csv, traj_labels_csv, bench_json_path):
        if not p.exists():
            raise FileNotFoundError(f"Required evaluation input missing: {p}")

    rul_dir = PROJECT_ROOT / "artifacts" / "rul" / rul_version
    anom_dir = PROJECT_ROOT / "artifacts" / "anomaly" / anomaly_version

    rul_model, rul_preproc, rul_manifest = load_artifact_bundle(rul_dir)
    anom_model, anom_preproc, anom_manifest = load_artifact_bundle(anom_dir)

    test_df = pd.read_csv(test_csv)
    last_labels = pd.read_csv(last_labels_csv)
    traj_labels = pd.read_csv(traj_labels_csv)

    # Causal feature computation over test observations ONLY (no RUL columns present).
    rul_spec = FeatureSpec.from_dict(rul_preproc["feature_spec"])
    x_test = build_feature_matrix(test_df, spec=rul_spec)
    clip_min = float(rul_preproc.get("clip_min", 0.0))
    test_preds = np.clip(rul_model.predict(x_test), a_min=clip_min, a_max=None)

    traj_pred_df = test_df[["engine_id", "cycle"]].copy()
    traj_pred_df["predicted_rul"] = test_preds
    traj_eval = traj_labels.merge(traj_pred_df, on=["engine_id", "cycle"], how="inner")
    traj_eval["residual"] = traj_eval["predicted_rul"] - traj_eval["actual_rul"]

    last_eval = last_labels.merge(traj_pred_df, on=["engine_id", "cycle"], how="inner")
    last_eval["residual"] = last_eval["predicted_rul"] - last_eval["actual_rul"]

    last_metrics = evaluate_with_near_eol_slice(
        y_true_uncapped=last_eval["actual_rul"].to_numpy(),
        y_pred=last_eval["predicted_rul"].to_numpy(),
        slice_max_rul=float(cfg.rul_cap_cycles),
    )
    traj_metrics = evaluate_with_near_eol_slice(
        y_true_uncapped=traj_eval["actual_rul"].to_numpy(),
        y_pred=traj_eval["predicted_rul"].to_numpy(),
        slice_max_rul=float(cfg.rul_cap_cycles),
    )

    out_dir = cfg.processed_dir / "ml_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_eval.to_csv(
        out_dir / f"rul_test_last_cycle_predictions_{cfg.subset}.csv",
        index=False,
        encoding="utf-8",
    )
    traj_eval.to_csv(
        out_dir / f"rul_test_trajectory_predictions_{cfg.subset}.csv",
        index=False,
        encoding="utf-8",
    )

    eval_report = {
        "subset": cfg.subset,
        "rul_model_version": rul_version,
        "rul_candidate_id": rul_manifest["candidate_id"],
        "rul_algorithm": rul_manifest["algorithm"],
        "rul_target_strategy": rul_manifest["target_strategy"],
        "feature_mode": rul_spec.feature_mode,
        "window_size": rul_spec.window_size,
        "test_evaluation_official_last_cycle": last_metrics,
        "test_evaluation_diagnostic_full_trajectory": traj_metrics,
        "note": (
            "Model was frozen from train-only GroupKFold CV before running this evaluation. "
            "Official benchmark is last-cycle evaluation (n=100 test engines at T_obs)."
        ),
    }
    report_path = out_dir / f"rul_test_evaluation_{cfg.subset}.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(eval_report, handle, indent=2)

    # Descriptive unsupervised anomaly diagnostic on test trajectory (NO invented labels!)
    anom_rows = score_anomaly_rows(test_df, anom_model, anom_preproc, top_k=5)
    anom_df = test_df[["engine_id", "cycle"]].copy()
    anom_df["anomaly_score"] = [r["anomaly_score"] for r in anom_rows]
    anom_df["is_anomaly"] = [r["is_anomaly"] for r in anom_rows]
    anom_merged = anom_df.merge(traj_labels, on=["engine_id", "cycle"], how="inner")

    def _band_rate(low: int, high: int) -> dict[str, Any]:
        sub = anom_merged[(anom_merged["actual_rul"] >= low) & (anom_merged["actual_rul"] <= high)]
        return {
            "n_rows": int(len(sub)),
            "flagged_rate": float(sub["is_anomaly"].mean()) if len(sub) else None,
            "mean_score": float(sub["anomaly_score"].mean()) if len(sub) else None,
        }

    anom_diag = {
        "subset": cfg.subset,
        "anomaly_model_version": anomaly_version,
        "threshold_used": float(anom_preproc["threshold"]),
        "baseline_rule": anom_manifest["baseline_rule"],
        "overall_flagged_rate": float(anom_merged["is_anomaly"].mean()),
        "descriptive_rates_by_true_rul_band": {
            "rul_gt_125": _band_rate(126, 10_000),
            "rul_51_125": _band_rate(51, 125),
            "rul_21_50": _band_rate(21, 50),
            "rul_le_20": _band_rate(0, 20),
        },
        "limitation_note": (
            "Descriptive sensitivity diagnostic only. FD001 has no ground-truth anomaly labels, "
            "so precision, recall, and F1 are intentionally NOT reported."
        ),
    }
    with (out_dir / f"anomaly_test_diagnostic_{cfg.subset}.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(anom_diag, handle, indent=2)

    with bench_json_path.open("r", encoding="utf-8") as handle:
        bench_json = json.load(handle)
    plots = _generate_eval_plots(
        bench_json=bench_json,
        last_cycle_df=last_eval,
        traj_df=traj_eval,
        anomaly_df=anom_df,
        threshold=float(anom_preproc["threshold"]),
        out_dir=out_dir,
    )
    logger.info("Final evaluation complete. Report=%s, plots=%d", report_path, len(plots))
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-time final evaluation on test_FD001.")
    parser.add_argument("--subset", default=None)
    parser.add_argument("--rul-version", required=True)
    parser.add_argument("--anomaly-version", required=True)
    args = parser.parse_args(argv)
    run_final_evaluation(
        rul_version=args.rul_version,
        anomaly_version=args.anomaly_version,
        subset=args.subset,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
