"""Phase 2 preprocessing, descriptive inspection report, and validated export.

Note: No ML scalers are fitted and no columns are permanently dropped here.
Feature filtering, scaling, and modeling belong to Phase 3 inside engine-grouped CV
splits to prevent data leakage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ml.data.config import (
    OP_SETTING_COLUMNS,
    SENSOR_COLUMNS,
    DatasetConfig,
)
from ml.data.loader import load_rul_file, load_trajectory_file, validate_test_rul_alignment
from ml.data.targets import add_train_rul_targets, build_test_rul_tables


@dataclass(frozen=True)
class PreprocessResult:
    """Paths and summary produced by running validation & preprocessing."""

    output_files: dict[str, Path]
    report_path: Path
    report: dict[str, Any]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for file provenance."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 64), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize_trajectories(df: pd.DataFrame) -> dict[str, Any]:
    lengths = df.groupby("engine_id")["cycle"].max()
    return {
        "row_count": int(len(df)),
        "engine_count": int(df["engine_id"].nunique()),
        "cycle_length_min": int(lengths.min()),
        "cycle_length_median": float(lengths.median()),
        "cycle_length_max": int(lengths.max()),
        "missing_values": int(df.isna().sum().sum()),
    }


def _find_constant_columns(train_df: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
    """Descriptive report of zero-variance columns computed strictly on train_df."""
    return [col for col in columns if train_df[col].nunique(dropna=False) <= 1]


def run_preprocessing(
    config: DatasetConfig,
    raw_paths: dict[str, Path] | None = None,
) -> PreprocessResult:
    """Load, validate, attach train targets & separate test labels, and export CSVs."""
    train_path = (
        raw_paths[config.subset_files.train_file]
        if raw_paths
        else config.raw_dir / config.subset_files.train_file
    )
    test_path = (
        raw_paths[config.subset_files.test_file]
        if raw_paths
        else config.raw_dir / config.subset_files.test_file
    )
    rul_path = (
        raw_paths[config.subset_files.rul_file]
        if raw_paths
        else config.raw_dir / config.subset_files.rul_file
    )

    train_raw = load_trajectory_file(train_path, role="train")
    test_raw = load_trajectory_file(test_path, role="test")
    rul_df = load_rul_file(rul_path)
    validate_test_rul_alignment(test_raw, rul_df)

    # Train gets raw_rul (and reference capped_rul column); test stays strictly label-free!
    train_processed = add_train_rul_targets(train_raw, cap_cycles=config.rul_cap_cycles)
    train_processed.insert(0, "subset", config.subset)

    test_processed = test_raw.copy()
    test_processed.insert(0, "subset", config.subset)

    last_cycle_labels, trajectory_labels = build_test_rul_tables(test_raw, rul_df)
    last_cycle_labels.insert(0, "subset", config.subset)
    trajectory_labels.insert(0, "subset", config.subset)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    subset_lower = config.subset
    output_files = {
        "train_validated": config.processed_dir / f"train_{subset_lower}_validated.csv",
        "test_validated": config.processed_dir / f"test_{subset_lower}_validated.csv",
        "rul_validated": config.processed_dir / f"rul_{subset_lower}_validated.csv",
        "test_last_cycle_labels": config.processed_dir
        / f"test_{subset_lower}_last_cycle_labels.csv",
        "test_trajectory_labels": config.processed_dir
        / f"test_{subset_lower}_trajectory_labels.csv",
    }

    train_processed.to_csv(output_files["train_validated"], index=False, encoding="utf-8")
    test_processed.to_csv(output_files["test_validated"], index=False, encoding="utf-8")
    rul_df.to_csv(output_files["rul_validated"], index=False, encoding="utf-8")
    last_cycle_labels.to_csv(output_files["test_last_cycle_labels"], index=False, encoding="utf-8")
    trajectory_labels.to_csv(output_files["test_trajectory_labels"], index=False, encoding="utf-8")

    constant_ops = _find_constant_columns(train_raw, OP_SETTING_COLUMNS)
    constant_sensors = _find_constant_columns(train_raw, SENSOR_COLUMNS)

    report: dict[str, Any] = {
        "subset": config.subset,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "raw_file_checksums_sha256": {
            train_path.name: compute_sha256(train_path),
            test_path.name: compute_sha256(test_path),
            rul_path.name: compute_sha256(rul_path),
        },
        "train_summary": {
            **_summarize_trajectories(train_raw),
            "raw_rul_min": int(train_processed["raw_rul"].min()),
            "raw_rul_max": int(train_processed["raw_rul"].max()),
            "reference_cap_cycles": config.rul_cap_cycles,
        },
        "test_summary": {
            **_summarize_trajectories(test_raw),
            "final_rul_min": int(rul_df["final_rul"].min()),
            "final_rul_median": float(rul_df["final_rul"].median()),
            "final_rul_max": int(rul_df["final_rul"].max()),
            "labels_isolated_from_test_csv": True,
        },
        "train_only_inspection": {
            "constant_op_settings": constant_ops,
            "constant_sensors": constant_sensors,
            "note": (
                "Descriptive only. No columns were dropped and no scalers were fitted in Phase 2."
            ),
        },
    }

    report_path = config.processed_dir / f"validation_report_{subset_lower}.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return PreprocessResult(
        output_files=output_files,
        report_path=report_path,
        report=report,
    )
