"""Unit tests for ml.data.loader whitespace parsing and strict schema validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.data.config import EXPECTED_FEATURE_COLUMN_COUNT, DatasetValidationError
from ml.data.loader import load_rul_file, load_trajectory_file, validate_test_rul_alignment

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def test_load_sample_train_handles_trailing_whitespace() -> None:
    df = load_trajectory_file(SAMPLE_DIR / "sample_train.txt", role="train")
    assert df.shape == (7, EXPECTED_FEATURE_COLUMN_COUNT)
    assert list(df["engine_id"].unique()) == [1, 2]
    assert df["engine_id"].dtype == "int64"
    assert df["cycle"].dtype == "int64"
    assert df["sensor_1"].dtype == "float64"


def test_load_sample_test_and_rul_alignment() -> None:
    test_df = load_trajectory_file(SAMPLE_DIR / "sample_test.txt", role="test")
    rul_df = load_rul_file(SAMPLE_DIR / "sample_rul.txt")
    validate_test_rul_alignment(test_df, rul_df)
    assert list(rul_df["engine_id"]) == [1, 2]
    assert list(rul_df["final_rul"]) == [15, 42]


def test_rejects_wrong_column_count(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_cols.txt"
    bad_file.write_text("1 1 0.1 0.2 100.0\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Unexpected column count"):
        load_trajectory_file(bad_file, role="train")


def test_rejects_duplicate_engine_cycle(tmp_path: Path) -> None:
    row = "1 1 " + " ".join(["0.0"] * 24) + "\n"
    dup_file = tmp_path / "dup.txt"
    dup_file.write_text(row + row, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Duplicate"):
        load_trajectory_file(dup_file, role="train")


def test_rejects_non_contiguous_cycles(tmp_path: Path) -> None:
    row1 = "1 1 " + " ".join(["0.0"] * 24) + "\n"
    row3 = "1 3 " + " ".join(["0.0"] * 24) + "\n"
    gap_file = tmp_path / "gap.txt"
    gap_file.write_text(row1 + row3, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Non-contiguous"):
        load_trajectory_file(gap_file, role="train")


def test_rejects_misaligned_test_and_rul(tmp_path: Path) -> None:
    test_df = load_trajectory_file(SAMPLE_DIR / "sample_test.txt", role="test")
    bad_rul = tmp_path / "bad_rul.txt"
    bad_rul.write_text("15\n", encoding="utf-8")
    rul_df = load_rul_file(bad_rul)
    with pytest.raises(DatasetValidationError, match="does not match RUL file row count"):
        validate_test_rul_alignment(test_df, rul_df)


def test_rejects_negative_rul_value(tmp_path: Path) -> None:
    neg_rul = tmp_path / "neg_rul.txt"
    neg_rul.write_text("10\n-1\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="below minimum"):
        load_rul_file(neg_rul)


def test_rejects_missing_and_empty_files(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="not found"):
        load_trajectory_file(tmp_path / "missing.txt", role="train")
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_rul_file(empty)


def test_accepts_blank_lines_and_trailing_whitespace(tmp_path: Path) -> None:
    row1 = "1 1 " + " ".join(["1.0"] * 24) + "   \n"
    row2 = "1 2 " + " ".join(["2.0"] * 24) + "  \t \n"
    spaced = tmp_path / "spaced.txt"
    spaced.write_text("\n" + row1 + "\n   \n" + row2 + "\n", encoding="utf-8")
    df = load_trajectory_file(spaced, role="train")
    assert df.shape == (2, EXPECTED_FEATURE_COLUMN_COUNT)
    assert list(df["cycle"]) == [1, 2]

    rul_spaced = tmp_path / "rul_spaced.txt"
    rul_spaced.write_text("\n 10  \n\n 25 \t\n", encoding="utf-8")
    rul_df = load_rul_file(rul_spaced)
    assert list(rul_df["final_rul"]) == [10, 25]


def test_rejects_extra_numeric_27th_column(tmp_path: Path) -> None:
    row = "1 1 " + " ".join(["0.0"] * 24) + " 999.0\n"
    bad_file = tmp_path / "extra_num.txt"
    bad_file.write_text(row, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="expected 26, got 27"):
        load_trajectory_file(bad_file, role="train")


def test_rejects_extra_literal_nan_27th_column(tmp_path: Path) -> None:
    row1 = "1 1 " + " ".join(["0.0"] * 24) + " NaN\n"
    row2 = "1 2 " + " ".join(["0.0"] * 24) + " NaN\n"
    bad_file = tmp_path / "extra_nan.txt"
    bad_file.write_text(row1 + row2, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="expected 26, got 27"):
        load_trajectory_file(bad_file, role="train")


def test_rejects_missing_columns_and_malformed_mid_file_row(tmp_path: Path) -> None:
    good_row = "1 1 " + " ".join(["0.0"] * 24) + "\n"
    short_row = "1 2 " + " ".join(["0.0"] * 23) + "\n"
    bad_file = tmp_path / "malformed.txt"
    bad_file.write_text(good_row + "\n" + short_row, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="at line 3: expected 26, got 25"):
        load_trajectory_file(bad_file, role="train")

    bad_rul = tmp_path / "bad_rul_tokens.txt"
    bad_rul.write_text("12\n15 99\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="at line 2: expected 1, got 2"):
        load_rul_file(bad_rul)


def test_rejects_blank_only_file(tmp_path: Path) -> None:
    blanks = tmp_path / "blanks.txt"
    blanks.write_text("   \n\t\n\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="zero rows"):
        load_trajectory_file(blanks, role="train")
