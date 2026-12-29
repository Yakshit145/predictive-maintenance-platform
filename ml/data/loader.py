"""Whitespace-safe loading and strict schema validation for C-MAPSS text files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.config import (
    EXPECTED_FEATURE_COLUMN_COUNT,
    OP_SETTING_COLUMNS,
    RAW_COLUMNS,
    SENSOR_COLUMNS,
    DatasetValidationError,
)


def _validate_line_token_counts(file_path: Path, expected_cols: int) -> None:
    """Validate whitespace-separated token count on every non-empty line."""
    non_empty_lines = 0
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                non_empty_lines += 1
                token_count = len(stripped.split())
                if token_count != expected_cols:
                    raise DatasetValidationError(
                        f"Unexpected column count in {file_path.name} at line {line_number}: "
                        f"expected {expected_cols}, got {token_count}"
                    )
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(f"Failed to decode {file_path} as UTF-8: {exc}") from exc

    if non_empty_lines == 0:
        raise DatasetValidationError(f"Parsed dataset file has zero rows: {file_path}")


def _read_whitespace_table(file_path: Path, expected_cols: int) -> pd.DataFrame:
    """Read a headerless whitespace-delimited C-MAPSS file with strict column checks."""
    if not file_path.exists():
        raise DatasetValidationError(f"Required dataset file not found: {file_path}")
    if file_path.stat().st_size == 0:
        raise DatasetValidationError(f"Dataset file is empty: {file_path}")

    # Validate exact token counts per non-empty line before DataFrame parsing so extra
    # columns (even columns containing literal "NaN") cannot be silently dropped.
    _validate_line_token_counts(file_path, expected_cols=expected_cols)

    try:
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            engine="python",
            encoding="utf-8",
            skip_blank_lines=True,
        )
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse {file_path}: {exc}") from exc

    if df.empty:
        raise DatasetValidationError(f"Parsed dataset file has zero rows: {file_path}")

    if df.shape[1] != expected_cols:
        raise DatasetValidationError(
            f"Unexpected column count in {file_path.name}: expected {expected_cols}, "
            f"got {df.shape[1]}"
        )
    return df


def _validate_integer_series(
    series: pd.Series, name: str, file_name: str, min_value: int
) -> pd.Series:
    """Ensure a numeric column contains finite integer values >= min_value."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise DatasetValidationError(f"Non-numeric or missing values in '{name}' ({file_name})")
    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise DatasetValidationError(f"Non-finite values in '{name}' ({file_name})")
    if not np.equal(values, np.floor(values)).all():
        raise DatasetValidationError(f"Non-integer values in '{name}' ({file_name})")
    int_series = numeric.astype("int64")
    if (int_series < min_value).any():
        raise DatasetValidationError(
            f"Values below minimum ({min_value}) found in '{name}' ({file_name})"
        )
    return int_series


def load_trajectory_file(file_path: Path, role: str) -> pd.DataFrame:
    """Load and validate a train_FD00X.txt or test_FD00X.txt file."""
    df = _read_whitespace_table(file_path, expected_cols=EXPECTED_FEATURE_COLUMN_COUNT)
    df.columns = list(RAW_COLUMNS)

    df["engine_id"] = _validate_integer_series(df["engine_id"], "engine_id", file_path.name, 1)
    df["cycle"] = _validate_integer_series(df["cycle"], "cycle", file_path.name, 1)

    for col in (*OP_SETTING_COLUMNS, *SENSOR_COLUMNS):
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isna().any():
            raise DatasetValidationError(
                f"Missing or non-numeric values in '{col}' ({file_path.name})"
            )
        values = numeric.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise DatasetValidationError(f"Non-finite values in '{col}' ({file_path.name})")
        df[col] = numeric.astype("float64")

    if df.duplicated(subset=["engine_id", "cycle"]).any():
        raise DatasetValidationError(
            f"Duplicate (engine_id, cycle) rows detected in {role} file: {file_path.name}"
        )

    df = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)

    # Validate each engine's cycles are contiguous starting at 1
    for engine_id, group in df.groupby("engine_id", sort=True):
        cycles = group["cycle"].to_numpy()
        expected = np.arange(1, len(cycles) + 1, dtype=np.int64)
        if not np.array_equal(cycles, expected):
            raise DatasetValidationError(
                f"Non-contiguous or invalid cycle sequence for engine {engine_id} "
                f"in {file_path.name} (starts at {cycles[0]}, ends at {cycles[-1]}, "
                f"count={len(cycles)})"
            )

    return df


def load_rul_file(file_path: Path) -> pd.DataFrame:
    """Load and validate an RUL_FD00X.txt file.

    Row index (1-based) corresponds to test engine_id in ascending order.
    """
    df = _read_whitespace_table(file_path, expected_cols=1)
    rul_values = _validate_integer_series(df.iloc[:, 0], "final_rul", file_path.name, min_value=0)
    return pd.DataFrame(
        {
            "engine_id": np.arange(1, len(rul_values) + 1, dtype=np.int64),
            "final_rul": rul_values.to_numpy(dtype=np.int64),
        }
    )


def validate_test_rul_alignment(test_df: pd.DataFrame, rul_df: pd.DataFrame) -> None:
    """Ensure test engines align exactly 1-to-1 with RUL_FD00X.txt rows."""
    test_engines = np.sort(test_df["engine_id"].unique())
    rul_engines = np.sort(rul_df["engine_id"].unique())

    if len(test_engines) != len(rul_engines):
        raise DatasetValidationError(
            f"Test engine count ({len(test_engines)}) does not match RUL file row count "
            f"({len(rul_engines)})"
        )
    if not np.array_equal(test_engines, rul_engines):
        raise DatasetValidationError(
            "Test engine_id sequence does not match 1-based RUL file ordering."
        )
