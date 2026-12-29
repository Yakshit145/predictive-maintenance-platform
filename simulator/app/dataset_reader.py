"""Read-only loader for validated C-MAPSS test trajectories (strictly zero RUL access)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OP_SETTING_COLS: tuple[str, ...] = ("op_setting_1", "op_setting_2", "op_setting_3")
SENSOR_COLS: tuple[str, ...] = tuple(f"sensor_{idx}" for idx in range(1, 22))
REQUIRED_COLUMNS: tuple[str, ...] = ("engine_id", "cycle", *OP_SETTING_COLS, *SENSOR_COLS)
FORBIDDEN_RUL_COLUMNS: frozenset[str] = frozenset(
    {"rul", "raw_rul", "capped_rul", "actual_rul", "final_rul"}
)


class DatasetReaderError(Exception):
    """Raised when the simulator trajectory dataset fails strict validation."""


@dataclass(frozen=True)
class ObservationRow:
    """Single historical sensor snapshot keyed by (engine_id, cycle)."""

    engine_id: int
    cycle: int
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensors: dict[str, float]

    def to_ingest_payload(self, machine_code: str, session_id: str) -> dict[str, Any]:
        """Serialize strictly to FastAPI SensorReadingIngestRequest schema."""
        return {
            "machine_code": machine_code,
            "session_id": session_id,
            "cycle": self.cycle,
            "source": "simulator",
            "op_setting_1": self.op_setting_1,
            "op_setting_2": self.op_setting_2,
            "op_setting_3": self.op_setting_3,
            "sensors": dict(self.sensors),
        }


class TrajectoryDataset:
    """Immutable in-memory index of validated test-engine observations."""

    def __init__(
        self,
        subset: str,
        trajectories: dict[int, dict[int, ObservationRow]],
        max_cycles: dict[int, int],
    ) -> None:
        self._subset = subset.upper()
        self._trajectories = trajectories
        self._max_cycles = max_cycles

    @property
    def subset(self) -> str:
        return self._subset

    @property
    def engine_count(self) -> int:
        return len(self._trajectories)

    @property
    def row_count(self) -> int:
        return sum(len(cycles) for cycles in self._trajectories.values())

    @property
    def engine_ids(self) -> list[int]:
        return sorted(self._trajectories.keys())

    def has_engine(self, engine_id: int) -> bool:
        return engine_id in self._trajectories

    def max_cycle(self, engine_id: int) -> int:
        if engine_id not in self._max_cycles:
            raise KeyError(f"Engine ID {engine_id} not found in loaded {self._subset} dataset.")
        return self._max_cycles[engine_id]

    def expected_machine_code(self, engine_id: int) -> str:
        return f"{self._subset}-E{engine_id:03d}"

    def validate_mapping(
        self,
        machine_code: str,
        source_engine_id: int,
        session_max_cycle: int,
    ) -> str | None:
        """Return error message if mapping is invalid, or None if consistent."""
        if not self.has_engine(source_engine_id):
            return f"source_engine_id {source_engine_id} missing from {self._subset} dataset"
        expected_code = self.expected_machine_code(source_engine_id)
        if machine_code != expected_code:
            return (
                f"machine_code '{machine_code}' does not match expected '{expected_code}' "
                f"for source_engine_id {source_engine_id}"
            )
        local_max = self._max_cycles[source_engine_id]
        if local_max != session_max_cycle:
            return (
                f"max_available_cycle mismatch for {machine_code}: "
                f"dataset={local_max}, backend={session_max_cycle}"
            )
        return None

    def get_observation(self, engine_id: int, cycle: int) -> ObservationRow | None:
        engine_rows = self._trajectories.get(engine_id)
        if engine_rows is None:
            return None
        return engine_rows.get(cycle)


def load_trajectory_dataset(
    csv_path: Path,
    expected_subset: str = "FD001",
    expected_engine_count: int | None = None,
) -> TrajectoryDataset:
    """Load and validate test_FD001_validated.csv read-only.

    Note: A 'subset' column is validated if present, but NOT required if omitted.
    Any ground-truth RUL column is strictly rejected.
    """
    if not csv_path.exists():
        raise DatasetReaderError(f"Trajectory CSV not found: {csv_path}")
    if csv_path.stat().st_size == 0:
        raise DatasetReaderError(f"Trajectory CSV is empty: {csv_path}")

    subset_upper = expected_subset.upper()
    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise DatasetReaderError(f"Trajectory CSV contains zero rows: {csv_path}")

    lower_cols = {col.lower() for col in df.columns}
    forbidden_found = sorted(lower_cols & FORBIDDEN_RUL_COLUMNS)
    if forbidden_found:
        raise DatasetReaderError(
            f"Refusing to load dataset containing RUL ground-truth column(s): {forbidden_found}"
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetReaderError(f"Trajectory CSV missing required columns: {missing_cols}")

    # Validate subset identity if column is present; do not require it if absent.
    if "subset" in df.columns:
        unique_subsets = {str(val).strip().upper() for val in df["subset"].dropna().unique()}
        if df["subset"].isna().any() or unique_subsets != {subset_upper}:
            raise DatasetReaderError(
                f"Subset identity mismatch in {csv_path.name}: expected '{subset_upper}', "
                f"found {sorted(unique_subsets)}"
            )

    for col in ("engine_id", "cycle"):
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=np.float64)).all():
            raise DatasetReaderError(f"Missing or non-finite values in '{col}'")
        if not np.equal(vals.to_numpy(dtype=np.float64), np.floor(vals.to_numpy())).all():
            raise DatasetReaderError(f"Non-integer values in '{col}'")
        df[col] = vals.astype("int64")
        if (df[col] < 1).any():
            raise DatasetReaderError(f"Column '{col}' contains values < 1")

    for col in (*OP_SETTING_COLS, *SENSOR_COLS):
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=np.float64)).all():
            raise DatasetReaderError(f"Missing or non-finite values in '{col}'")
        df[col] = vals.astype("float64")

    if df.duplicated(subset=["engine_id", "cycle"]).any():
        raise DatasetReaderError("Duplicate (engine_id, cycle) rows detected in trajectory CSV")

    df = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)

    trajectories: dict[int, dict[int, ObservationRow]] = {}
    max_cycles: dict[int, int] = {}

    for engine_id_val, group in df.groupby("engine_id", sort=True):
        engine_id = int(engine_id_val)
        cycles_arr = group["cycle"].to_numpy(dtype=np.int64)
        expected_seq = np.arange(1, len(cycles_arr) + 1, dtype=np.int64)
        if not np.array_equal(cycles_arr, expected_seq):
            raise DatasetReaderError(
                f"Non-contiguous cycle sequence for engine_id={engine_id} "
                f"(starts={cycles_arr[0]}, ends={cycles_arr[-1]}, count={len(cycles_arr)})"
            )

        rows_map: dict[int, ObservationRow] = {}
        for row in group.itertuples(index=False):
            sensors_map = {col: float(getattr(row, col)) for col in SENSOR_COLS}
            if not all(math.isfinite(v) for v in sensors_map.values()):
                raise DatasetReaderError(f"Non-finite sensor value for engine_id={engine_id}")
            cycle = int(row.cycle)
            rows_map[cycle] = ObservationRow(
                engine_id=engine_id,
                cycle=cycle,
                op_setting_1=float(row.op_setting_1),
                op_setting_2=float(row.op_setting_2),
                op_setting_3=float(row.op_setting_3),
                sensors=sensors_map,
            )
        trajectories[engine_id] = rows_map
        max_cycles[engine_id] = int(cycles_arr[-1])

    if expected_engine_count is not None and len(trajectories) != expected_engine_count:
        raise DatasetReaderError(
            f"Expected {expected_engine_count} engines in {csv_path.name}, "
            f"found {len(trajectories)}"
        )

    return TrajectoryDataset(subset=subset_upper, trajectories=trajectories, max_cycles=max_cycles)
