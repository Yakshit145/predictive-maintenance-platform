"""Reproducible train-only EDA and data-driven healthy-baseline study for C-MAPSS.

STRICT LEAKAGE RULE: Reads ONLY train_<subset>_validated.csv. Never reads test data
or RUL_<subset>.txt.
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
from scipy.stats import ks_2samp

from ml.data.config import (
    OP_SETTING_COLUMNS,
    SENSOR_COLUMNS,
    load_dataset_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _cohens_d(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Pooled standardized mean difference |mean(b) - mean(a)| / pooled_std."""
    var_a = np.var(sample_a, ddof=1) if len(sample_a) > 1 else 0.0
    var_b = np.var(sample_b, ddof=1) if len(sample_b) > 1 else 0.0
    pooled = np.sqrt(
        ((len(sample_a) - 1) * var_a + (len(sample_b) - 1) * var_b)
        / (len(sample_a) + len(sample_b) - 2)
    )
    if pooled <= 1e-12:
        return 0.0
    return float(abs(np.mean(sample_b) - np.mean(sample_a)) / pooled)


def compute_train_summary_table(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive stats and RUL correlations on train data only."""
    rows: list[dict[str, Any]] = []
    for col in (*OP_SETTING_COLUMNS, *SENSOR_COLUMNS):
        series = train_df[col]
        std_val = float(series.std(ddof=0))
        if std_val <= 1e-12:
            pearson_r = 0.0
            spearman_r = 0.0
        else:
            pearson_r = float(series.corr(train_df["raw_rul"], method="pearson"))
            spearman_r = float(series.corr(train_df["raw_rul"], method="spearman"))
        rows.append(
            {
                "column": col,
                "nunique": int(series.nunique()),
                "mean": float(series.mean()),
                "std": std_val,
                "min": float(series.min()),
                "median": float(series.median()),
                "max": float(series.max()),
                "pearson_r_raw_rul": pearson_r,
                "spearman_r_raw_rul": spearman_r,
                "abs_spearman_r": abs(spearman_r),
                "is_constant": bool(std_val <= 1e-12),
                "is_near_constant": bool(std_val <= 1e-6),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_spearman_r", ascending=False).reset_index(drop=True)


def compute_healthy_baseline_study(
    train_df: pd.DataFrame,
    informative_sensors: list[str],
) -> dict[str, Any]:
    """Compare candidate healthy-baseline definitions using KS drift & effect size."""
    # Reference pool: earliest 10 cycles of every training engine (strictly normal operation
    # per NASA C-MAPSS readme: "engine is operating normally at the start of each time series").
    ref_df = train_df[train_df["cycle"] <= 10]

    def _drift_against_ref(candidate_df: pd.DataFrame) -> dict[str, float]:
        ks_vals = []
        d_vals = []
        for col in informative_sensors:
            a = ref_df[col].to_numpy()
            b = candidate_df[col].to_numpy()
            ks_vals.append(float(ks_2samp(a, b).statistic))
            d_vals.append(_cohens_d(a, b))
        return {
            "n_rows": int(len(candidate_df)),
            "n_engines": int(candidate_df["engine_id"].nunique()),
            "fraction_of_train": float(len(candidate_df) / len(train_df)),
            "mean_ks": float(np.mean(ks_vals)),
            "max_ks": float(np.max(ks_vals)),
            "mean_cohens_d": float(np.mean(d_vals)),
            "max_cohens_d": float(np.max(d_vals)),
        }

    # 1. Fixed early-cycle windows (incremental drift check)
    early_cycle_windows: list[dict[str, Any]] = []
    for k in (15, 20, 30, 40, 50, 60, 80, 100):
        sub = train_df[train_df["cycle"] <= k]
        early_cycle_windows.append({"window": f"cycle<={k}", "k": k, **_drift_against_ref(sub)})

    # 2. Disjoint cycle bands (detect exact cycle zone where drift accelerates)
    cycle_bands: list[dict[str, Any]] = []
    for low, high in ((1, 15), (16, 30), (31, 45), (46, 60), (61, 80), (81, 100), (101, 130)):
        sub = train_df[(train_df["cycle"] >= low) & (train_df["cycle"] <= high)]
        if len(sub) > 0:
            cycle_bands.append({"band": f"{low}-{high}", **_drift_against_ref(sub)})

    # 3. Disjoint RUL bins (compare high-RUL vs mid/low-RUL distributions)
    rul_bins_spec = [
        ("201+", 201, 10_000),
        ("176-200", 176, 200),
        ("151-175", 151, 175),
        ("126-150", 126, 150),
        ("101-125", 101, 125),
        ("76-100", 76, 100),
        ("51-75", 51, 75),
        ("26-50", 26, 50),
        ("0-25", 0, 25),
    ]
    rul_bins: list[dict[str, Any]] = []
    for label, lo, hi in rul_bins_spec:
        sub = train_df[(train_df["raw_rul"] >= lo) & (train_df["raw_rul"] <= hi)]
        if len(sub) > 0:
            rul_bins.append({"rul_bin": label, **_drift_against_ref(sub)})

    # 4. Relative lifecycle percentage bands
    df_rel = train_df.copy()
    max_c = df_rel.groupby("engine_id")["cycle"].transform("max")
    df_rel["life_frac"] = df_rel["cycle"] / max_c
    lifecycle_bins: list[dict[str, Any]] = []
    for start in range(0, 100, 10):
        lo = start / 100.0
        hi = (start + 10) / 100.0
        sub = (
            df_rel[(df_rel["life_frac"] >= lo) & (df_rel["life_frac"] <= hi)]
            if start == 0
            else df_rel[(df_rel["life_frac"] > lo) & (df_rel["life_frac"] <= hi)]
        )
        lifecycle_bins.append({"pct_band": f"{start}-{start + 10}%", **_drift_against_ref(sub)})

    # 5. Summary of engine coverage for fixed early-cycle cutoffs & high-RUL cutoffs
    rul_cutoffs: list[dict[str, Any]] = []
    for r_min in (100, 125, 150, 175):
        sub = train_df[train_df["raw_rul"] > r_min]
        rul_cutoffs.append(
            {"cutoff": f"raw_rul>{r_min}", "r_min": r_min, **_drift_against_ref(sub)}
        )

    # Identify min engine length so we know which fixed cycle covers 100% of engines
    min_engine_len = int(train_df.groupby("engine_id")["cycle"].max().min())

    return {
        "reference_definition": "train cycles 1..10 (all 100 train engines)",
        "informative_sensors_evaluated": informative_sensors,
        "min_train_engine_length": min_engine_len,
        "early_cycle_windows": early_cycle_windows,
        "cycle_bands": cycle_bands,
        "rul_bins": rul_bins,
        "rul_cutoffs": rul_cutoffs,
        "lifecycle_pct_bins": lifecycle_bins,
    }


def _generate_plots(
    train_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    baseline_study: dict[str, Any],
    out_dir: Path,
) -> list[str]:
    sns.set_theme(style="whitegrid")
    created: list[str] = []

    # 1. Engine lifecycle length distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lengths = train_df.groupby("engine_id")["cycle"].max()
    sns.histplot(lengths, bins=20, kde=True, ax=ax, color="#2563eb")
    ax.axvline(
        lengths.median(), color="#dc2626", linestyle="--", label=f"Median={lengths.median():.1f}"
    )
    ax.set_title("FD001 Training Engine Run-to-Failure Lengths (n=100 engines)")
    ax.set_xlabel("Failure Cycle")
    ax.set_ylabel("Engine Count")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "01_engine_lifecycle_distribution.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    created.append(str(p1))

    # 2. Top-6 correlated sensor trends vs raw RUL
    top_sensors = (
        summary_df[(summary_df["column"].str.startswith("sensor_")) & (~summary_df["is_constant"])]
        .head(6)["column"]
        .tolist()
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    binned = train_df.assign(rul_bin=(train_df["raw_rul"] // 10) * 10)
    for ax, sensor in zip(axes.flat, top_sensors, strict=True):
        stats = binned.groupby("rul_bin")[sensor].agg(
            q25=lambda s: s.quantile(0.25),
            med="median",
            q75=lambda s: s.quantile(0.75),
        )
        ax.plot(stats.index, stats["med"], color="#1d4ed8", linewidth=1.8, label="Median")
        ax.fill_between(stats.index, stats["q25"], stats["q75"], color="#93c5fd", alpha=0.45)
        ax.invert_xaxis()
        ax.set_title(f"{sensor} vs RUL")
        ax.set_xlabel("Remaining Useful Life (cycles)")
        ax.set_ylabel("Sensor Reading")
    fig.suptitle("FD001 Train: Top-6 Informative Sensors by |Spearman r| vs RUL (Median & IQR)")
    fig.tight_layout()
    p2 = out_dir / "02_sensor_degradation_trends.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    created.append(str(p2))

    # 3. Spearman correlation heatmap (informative sensors + raw_rul)
    info_cols = summary_df[~summary_df["is_constant"]]["column"].tolist() + ["raw_rul"]
    corr = train_df[info_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, annot=False)
    ax.set_title("FD001 Train: Spearman Correlation Heatmap (Non-Constant Columns + raw_rul)")
    fig.tight_layout()
    p3 = out_dir / "03_sensor_correlation_heatmap.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    created.append(str(p3))

    # 4. Healthy baseline drift study (disjoint lifecycle % & RUL bins)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pct_df = pd.DataFrame(baseline_study["lifecycle_pct_bins"])
    axes[0].plot(pct_df["pct_band"], pct_df["mean_ks"], marker="o", label="Mean KS")
    axes[0].plot(pct_df["pct_band"], pct_df["max_ks"], marker="s", label="Max KS")
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].set_title("Drift vs Early Ref (cycles 1..10) by Lifecycle Decile")
    axes[0].set_xlabel("Engine Lifecycle Percentage")
    axes[0].set_ylabel("KS Statistic")
    axes[0].legend()

    rul_df = pd.DataFrame(baseline_study["rul_bins"])
    axes[1].plot(rul_df["rul_bin"], rul_df["mean_ks"], marker="o", label="Mean KS")
    axes[1].plot(rul_df["rul_bin"], rul_df["max_ks"], marker="s", label="Max KS")
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].set_title("Drift vs Early Ref (cycles 1..10) by RUL Bin")
    axes[1].set_xlabel("Raw RUL Bin (cycles)")
    axes[1].set_ylabel("KS Statistic")
    axes[1].legend()

    fig.suptitle("FD001 Train: Healthy Baseline Degradation Onset Study")
    fig.tight_layout()
    p4 = out_dir / "04_healthy_baseline_drift_study.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    created.append(str(p4))

    return created


def run_eda(subset: str | None = None) -> Path:
    cfg = load_dataset_config(subset=subset)
    train_csv = cfg.processed_dir / f"train_{cfg.subset}_validated.csv"
    if not train_csv.exists():
        raise FileNotFoundError(
            f"Validated train CSV not found: {train_csv}. Run Phase 2 prepare CLI first."
        )

    out_dir = cfg.processed_dir / f"eda_{cfg.subset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv)
    summary_df = compute_train_summary_table(train_df)
    summary_path = out_dir / "train_summary_stats.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")

    informative_sensors = summary_df[
        (summary_df["column"].str.startswith("sensor_")) & (~summary_df["is_near_constant"])
    ]["column"].tolist()

    baseline_study = compute_healthy_baseline_study(train_df, informative_sensors)
    baseline_path = out_dir / "healthy_baseline_study.json"
    with baseline_path.open("w", encoding="utf-8") as handle:
        json.dump(baseline_study, handle, indent=2)

    plots = _generate_plots(train_df, summary_df, baseline_study, out_dir)
    logger.info("EDA complete for %s. Outputs in %s (%d plots)", cfg.subset, out_dir, len(plots))
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run train-only EDA & healthy-baseline study.")
    parser.add_argument("--subset", default=None, help="Dataset subset (default FD001).")
    args = parser.parse_args(argv)
    run_eda(subset=args.subset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
