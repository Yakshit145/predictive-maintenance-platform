"""Configuration and schema constants for the C-MAPSS data pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "app_config.yaml"

ID_COLUMNS: tuple[str, ...] = ("engine_id", "cycle")
OP_SETTING_COLUMNS: tuple[str, ...] = (
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
)
SENSOR_COLUMNS: tuple[str, ...] = tuple(f"sensor_{idx}" for idx in range(1, 22))
RAW_COLUMNS: tuple[str, ...] = ID_COLUMNS + OP_SETTING_COLUMNS + SENSOR_COLUMNS
EXPECTED_FEATURE_COLUMN_COUNT = len(RAW_COLUMNS)  # 26


class DataPipelineError(Exception):
    """Base exception for data pipeline failures."""


class DatasetDownloadError(DataPipelineError):
    """Raised when downloading or extracting dataset files fails."""


class DatasetValidationError(DataPipelineError):
    """Raised when dataset schema, values, or alignment fail validation."""


@dataclass(frozen=True)
class SubsetFiles:
    """Expected filenames for a C-MAPSS subset."""

    subset: str
    train_file: str
    test_file: str
    rul_file: str


@dataclass(frozen=True)
class DatasetConfig:
    """Resolved dataset configuration combining YAML defaults and environment overrides."""

    archive_url: str
    subset: str
    subset_files: SubsetFiles
    raw_dir: Path
    processed_dir: Path
    interim_dir: Path
    request_timeout_seconds: float
    rul_cap_cycles: int


def _resolve_path(path_value: str | Path, base_dir: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_yaml_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML application configuration strictly."""
    if not config_path.exists():
        raise DataPipelineError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise DataPipelineError(f"Configuration file must contain a YAML mapping: {config_path}")
    return data


def load_dataset_config(
    subset: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> DatasetConfig:
    """Load resolved DatasetConfig using app_config.yaml with env var overrides."""
    env_path = project_root / ".env"
    dotenv_vars = dotenv_values(env_path) if env_path.is_file() else {}

    def _get_env(key: str) -> str | None:
        # Preserve os.environ > .env precedence without mutating global process state.
        if key in os.environ:
            return os.environ[key] or None
        raw = dotenv_vars.get(key)
        return raw or None

    yaml_cfg = load_yaml_config(config_path)

    ds_cfg = yaml_cfg.get("dataset")
    if not isinstance(ds_cfg, dict):
        raise DataPipelineError("Missing 'dataset' section in app_config.yaml")

    selected_subset = (subset or _get_env("DATASET_SUBSET") or ds_cfg["default_subset"]).upper()
    supported = ds_cfg.get("supported_subsets", {})
    if selected_subset not in supported:
        allowed = ", ".join(sorted(supported.keys()))
        raise DataPipelineError(
            f"Unsupported dataset subset '{selected_subset}'. Allowed values: {allowed}"
        )

    files_map = supported[selected_subset]
    subset_files = SubsetFiles(
        subset=selected_subset,
        train_file=files_map["train_file"],
        test_file=files_map["test_file"],
        rul_file=files_map["rul_file"],
    )

    archive_url = _get_env("NASA_DATASET_URL") or ds_cfg["archive_url"]
    # Raw directory precedence: DATASET_RAW_DIR > DATASET_DIR > YAML default.
    # DATASET_PROCESSED_DIR remains independent.
    raw_dir_value = _get_env("DATASET_RAW_DIR") or _get_env("DATASET_DIR") or ds_cfg["raw_dir"]
    raw_dir = _resolve_path(raw_dir_value, project_root)
    processed_dir = _resolve_path(
        _get_env("DATASET_PROCESSED_DIR") or ds_cfg["processed_dir"], project_root
    )
    interim_dir = _resolve_path(ds_cfg.get("interim_dir", "data/interim"), project_root)
    timeout_s = float(ds_cfg.get("request_timeout_seconds", 120))
    rul_cap = int(yaml_cfg.get("ml_defaults", {}).get("rul_cap_cycles", 125))

    return DatasetConfig(
        archive_url=archive_url,
        subset=selected_subset,
        subset_files=subset_files,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        interim_dir=interim_dir,
        request_timeout_seconds=timeout_s,
        rul_cap_cycles=rul_cap,
    )
