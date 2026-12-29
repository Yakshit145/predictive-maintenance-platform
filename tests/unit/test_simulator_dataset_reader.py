"""Unit tests for read-only simulator dataset loading and strict validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from simulator.app.dataset_reader import (
    SENSOR_COLS,
    DatasetReaderError,
    load_trajectory_dataset,
)


def _build_synthetic_csv(
    path: Path,
    include_subset: bool = True,
    subset_val: str = "FD001",
    engines: dict[int, int] | None = None,
    extra_cols: dict[str, float] | None = None,
) -> Path:
    eng_map = engines or {1: 3, 2: 2}
    rows = []
    for eid, max_c in eng_map.items():
        for cyc in range(1, max_c + 1):
            row: dict[str, object] = {}
            if include_subset:
                row["subset"] = subset_val
            row["engine_id"] = eid
            row["cycle"] = cyc
            row["op_setting_1"] = 0.001 * cyc
            row["op_setting_2"] = 0.0002
            row["op_setting_3"] = 100.0
            for idx, scol in enumerate(SENSOR_COLS, start=1):
                row[scol] = float(idx * 10 + eid + cyc * 0.1)
            if extra_cols:
                row.update(extra_cols)
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def test_loads_valid_csv_with_and_without_subset_column(tmp_path: Path) -> None:
    p_with = _build_synthetic_csv(tmp_path / "with_subset.csv", include_subset=True)
    ds1 = load_trajectory_dataset(p_with, expected_subset="FD001", expected_engine_count=2)
    assert ds1.engine_count == 2
    assert ds1.row_count == 5
    assert ds1.engine_ids == [1, 2]
    assert ds1.max_cycle(1) == 3
    assert ds1.max_cycle(2) == 2

    # Refinement #3: accepts validated CSV without requiring a 'subset' column.
    p_without = _build_synthetic_csv(tmp_path / "without_subset.csv", include_subset=False)
    ds2 = load_trajectory_dataset(p_without, expected_subset="FD001")
    assert ds2.engine_count == 2
    assert ds2.row_count == 5

    obs = ds2.get_observation(1, 2)
    assert obs is not None
    payload = obs.to_ingest_payload(machine_code="FD001-E001", session_id="sess-1")
    assert set(payload["sensors"].keys()) == set(SENSOR_COLS)
    assert payload["cycle"] == 2
    assert payload["source"] == "simulator"
    assert "actual_rul" not in payload
    assert "raw_rul" not in payload


@pytest.mark.parametrize("rul_col", ["actual_rul", "raw_rul", "capped_rul", "final_rul", "RUL"])
def test_rejects_any_rul_ground_truth_column(tmp_path: Path, rul_col: str) -> None:
    csv_path = _build_synthetic_csv(tmp_path / f"bad_{rul_col}.csv", extra_cols={rul_col: 42.0})
    with pytest.raises(DatasetReaderError, match="RUL ground-truth"):
        load_trajectory_dataset(csv_path, expected_subset="FD001")


def test_rejects_wrong_subset_value_when_column_present(tmp_path: Path) -> None:
    csv_path = _build_synthetic_csv(tmp_path / "wrong_sub.csv", subset_val="FD002")
    with pytest.raises(DatasetReaderError, match="Subset identity mismatch"):
        load_trajectory_dataset(csv_path, expected_subset="FD001")


def test_validates_engine_to_machine_code_and_max_cycle_mapping(tmp_path: Path) -> None:
    csv_path = _build_synthetic_csv(tmp_path / "map.csv", engines={1: 3, 2: 2})
    ds = load_trajectory_dataset(csv_path, expected_subset="FD001")
    assert ds.validate_mapping("FD001-E001", 1, 3) is None
    assert "does not match expected" in (ds.validate_mapping("FD001-E002", 1, 3) or "")
    assert "missing from FD001" in (ds.validate_mapping("FD001-E099", 99, 3) or "")
    assert "max_available_cycle mismatch" in (ds.validate_mapping("FD001-E001", 1, 10) or "")


def test_rejects_duplicates_gaps_and_nans(tmp_path: Path) -> None:
    p = _build_synthetic_csv(tmp_path / "ok.csv")
    df = pd.read_csv(p)

    # Duplicate row
    dup_path = tmp_path / "dup.csv"
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(dup_path, index=False)
    with pytest.raises(DatasetReaderError, match="Duplicate"):
        load_trajectory_dataset(dup_path)

    # Cycle gap
    gap_path = tmp_path / "gap.csv"
    gap_df = df.copy()
    gap_df.loc[gap_df["engine_id"] == 1, "cycle"] = [1, 3, 4]
    gap_df.to_csv(gap_path, index=False)
    with pytest.raises(DatasetReaderError, match="Non-contiguous"):
        load_trajectory_dataset(gap_path)

    # NaN sensor value
    nan_path = tmp_path / "nan.csv"
    nan_df = df.copy()
    nan_df.loc[0, "sensor_2"] = float("nan")
    nan_df.to_csv(nan_path, index=False)
    with pytest.raises(DatasetReaderError, match="Missing or non-finite"):
        load_trajectory_dataset(nan_path)
