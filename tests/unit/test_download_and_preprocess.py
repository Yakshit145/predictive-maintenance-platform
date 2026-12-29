"""Unit tests for safe archive extraction and end-to-end preprocessing exports."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ml.data.config import (
    DataPipelineError,
    DatasetConfig,
    DatasetDownloadError,
    SubsetFiles,
    load_dataset_config,
)
from ml.data.download import extract_subset_files
from ml.data.preprocess import run_preprocessing

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def _make_temp_config(tmp_path: Path) -> DatasetConfig:
    return DatasetConfig(
        archive_url="https://example.invalid/unused.zip",
        subset="FD001",
        subset_files=SubsetFiles(
            subset="FD001",
            train_file="train_FD001.txt",
            test_file="test_FD001.txt",
            rul_file="RUL_FD001.txt",
        ),
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        interim_dir=tmp_path / "interim",
        request_timeout_seconds=10.0,
        rul_cap_cycles=125,
    )


def test_extract_nested_zip_archive(tmp_path: Path) -> None:
    inner_zip = tmp_path / "CMAPSSData.zip"
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.write(SAMPLE_DIR / "sample_train.txt", arcname="train_FD001.txt")
        zf.write(SAMPLE_DIR / "sample_test.txt", arcname="test_FD001.txt")
        zf.write(SAMPLE_DIR / "sample_rul.txt", arcname="RUL_FD001.txt")

    outer_zip = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer_zip, "w") as zf:
        zf.write(inner_zip, arcname="nested/CMAPSSData.zip")

    cfg = _make_temp_config(tmp_path)
    extracted = extract_subset_files(outer_zip, cfg)
    assert set(extracted.keys()) == {"train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"}
    assert all(p.exists() and p.stat().st_size > 0 for p in extracted.values())


def test_extract_blocks_zip_slip(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escaped.txt", "malicious")

    cfg = _make_temp_config(tmp_path)
    with pytest.raises(DatasetDownloadError, match="unsafe zip member path"):
        extract_subset_files(evil_zip, cfg)


def test_run_preprocessing_isolates_test_labels_and_writes_report(tmp_path: Path) -> None:
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(SAMPLE_DIR / "sample_train.txt", arcname="train_FD001.txt")
        zf.write(SAMPLE_DIR / "sample_test.txt", arcname="test_FD001.txt")
        zf.write(SAMPLE_DIR / "sample_rul.txt", arcname="RUL_FD001.txt")

    cfg = _make_temp_config(tmp_path)
    raw_paths = extract_subset_files(archive, cfg)
    result = run_preprocessing(cfg, raw_paths=raw_paths)

    assert result.report_path.exists()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["subset"] == "FD001"
    assert report["train_summary"]["row_count"] == 7
    assert report["test_summary"]["row_count"] == 5
    assert report["test_summary"]["labels_isolated_from_test_csv"] is True
    assert "sensor_1" in report["train_only_inspection"]["constant_sensors"]

    # Ensure operational test CSV contains NO ground-truth RUL columns
    test_csv = pd.read_csv(result.output_files["test_validated"])
    assert "actual_rul" not in test_csv.columns
    assert "raw_rul" not in test_csv.columns
    assert "final_rul" not in test_csv.columns

    # Ensure separate offline label tables exist with exact counts
    last_labels = pd.read_csv(result.output_files["test_last_cycle_labels"])
    traj_labels = pd.read_csv(result.output_files["test_trajectory_labels"])
    assert len(last_labels) == 2
    assert len(traj_labels) == 5


def test_load_dataset_config_rejects_unknown_subset(tmp_path: Path) -> None:
    with pytest.raises(DataPipelineError, match="Unsupported dataset subset"):
        load_dataset_config(subset="FD999", project_root=tmp_path)


def test_load_dataset_config_does_not_leak_dotenv_into_os_environ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    _clear_dataset_env(monkeypatch)
    monkeypatch.delenv("SIMULATOR_API_KEY_HASH", raising=False)
    monkeypatch.delenv("SESSION_SECRET", raising=False)

    dotenv_dir = tmp_path / "from_dotenv"
    env_dir = tmp_path / "from_environ"
    (tmp_path / ".env").write_text(
        f"DATASET_DIR={dotenv_dir.as_posix()}\n"
        "SIMULATOR_API_KEY_HASH=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "SESSION_SECRET=isolated_test_secret_value\n",
        encoding="utf-8",
    )

    cfg = load_dataset_config(project_root=tmp_path)
    assert cfg.raw_dir == dotenv_dir.resolve()
    assert "DATASET_DIR" not in os.environ
    assert "SIMULATOR_API_KEY_HASH" not in os.environ
    assert "SESSION_SECRET" not in os.environ

    # Explicit os.environ still takes precedence over .env
    monkeypatch.setenv("DATASET_DIR", str(env_dir))
    cfg_override = load_dataset_config(project_root=tmp_path)
    assert cfg_override.raw_dir == env_dir.resolve()
    assert "SIMULATOR_API_KEY_HASH" not in os.environ


def _clear_dataset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("DATASET_RAW_DIR", "DATASET_DIR", "DATASET_PROCESSED_DIR", "DATASET_SUBSET"):
        monkeypatch.delenv(var, raising=False)


def test_dataset_dir_no_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_dataset_env(monkeypatch)
    cfg = load_dataset_config(project_root=tmp_path)
    assert cfg.raw_dir == (tmp_path / "data/raw").resolve()
    assert cfg.processed_dir == (tmp_path / "data/processed").resolve()


def test_dataset_dir_only_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_dataset_env(monkeypatch)
    custom_dir = tmp_path / "custom_dataset"
    monkeypatch.setenv("DATASET_DIR", str(custom_dir))
    cfg = load_dataset_config(project_root=tmp_path)
    assert cfg.raw_dir == custom_dir.resolve()
    assert cfg.processed_dir == (tmp_path / "data/processed").resolve()


def test_dataset_raw_dir_only_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_dataset_env(monkeypatch)
    custom_raw = tmp_path / "custom_raw"
    monkeypatch.setenv("DATASET_RAW_DIR", str(custom_raw))
    cfg = load_dataset_config(project_root=tmp_path)
    assert cfg.raw_dir == custom_raw.resolve()
    assert cfg.processed_dir == (tmp_path / "data/processed").resolve()


def test_dataset_raw_dir_wins_over_dataset_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_dataset_env(monkeypatch)
    custom_dir = tmp_path / "fallback_dir"
    custom_raw = tmp_path / "preferred_raw"
    monkeypatch.setenv("DATASET_DIR", str(custom_dir))
    monkeypatch.setenv("DATASET_RAW_DIR", str(custom_raw))
    cfg = load_dataset_config(project_root=tmp_path)
    assert cfg.raw_dir == custom_raw.resolve()
    assert cfg.processed_dir == (tmp_path / "data/processed").resolve()


def test_processed_dir_override_is_independent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_dataset_env(monkeypatch)
    custom_dir = tmp_path / "custom_raw"
    custom_processed = tmp_path / "custom_processed"
    monkeypatch.setenv("DATASET_DIR", str(custom_dir))
    monkeypatch.setenv("DATASET_PROCESSED_DIR", str(custom_processed))
    cfg = load_dataset_config(project_root=tmp_path)
    assert cfg.raw_dir == custom_dir.resolve()
    assert cfg.processed_dir == custom_processed.resolve()


def _build_sample_archive(archive_path: Path, include_readme: bool = False) -> Path:
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(SAMPLE_DIR / "sample_train.txt", arcname="train_FD001.txt")
        zf.write(SAMPLE_DIR / "sample_test.txt", arcname="test_FD001.txt")
        zf.write(SAMPLE_DIR / "sample_rul.txt", arcname="RUL_FD001.txt")
        if include_readme:
            zf.writestr("readme.txt", "sample readme content\n")
    return archive_path


def test_extract_preserves_non_empty_existing_file_without_force(tmp_path: Path) -> None:
    archive = _build_sample_archive(tmp_path / "sample.zip", include_readme=True)
    cfg = _make_temp_config(tmp_path)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    existing_train = cfg.raw_dir / "train_FD001.txt"
    existing_train.write_text("existing-sentinel", encoding="utf-8")
    existing_readme = cfg.raw_dir / "readme.txt"
    existing_readme.write_text("existing-readme", encoding="utf-8")

    extract_subset_files(archive, cfg, force=False)
    assert existing_train.read_text(encoding="utf-8") == "existing-sentinel"
    assert existing_readme.read_text(encoding="utf-8") == "existing-readme"

    extract_subset_files(archive, cfg, force=True)
    assert existing_train.read_text(encoding="utf-8") != "existing-sentinel"
    assert existing_readme.read_text(encoding="utf-8") == "sample readme content\n"


def test_extract_replaces_zero_byte_leftover_without_force(tmp_path: Path) -> None:
    archive = _build_sample_archive(tmp_path / "sample.zip", include_readme=True)
    cfg = _make_temp_config(tmp_path)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    zero_train = cfg.raw_dir / "train_FD001.txt"
    zero_train.write_bytes(b"")
    zero_readme = cfg.raw_dir / "readme.txt"
    zero_readme.write_bytes(b"")

    extract_subset_files(archive, cfg, force=False)
    assert zero_train.stat().st_size > 0
    assert zero_readme.read_text(encoding="utf-8") == "sample readme content\n"


def test_atomic_copy_cleans_temp_file_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ml.data import download as download_mod

    src = tmp_path / "src.txt"
    src.write_text("hello", encoding="utf-8")
    dst = tmp_path / "dst.txt"
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")

    def _boom(_self: Path, _target: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        download_mod._atomic_copy(src, dst)

    assert not dst.exists()
    assert not tmp_dst.exists()
