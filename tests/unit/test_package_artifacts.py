"""Tests for reproducible frozen ML artifact packaging (Phase R5.1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import package_artifacts


def _write_synthetic_artifacts(root: Path) -> None:
    rul_dir = root / "rul" / "rul-FD001-v1"
    anom_dir = root / "anomaly" / "anom-FD001-v1"
    rul_dir.mkdir(parents=True)
    anom_dir.mkdir(parents=True)

    rul_model = b"fake-rul-model-bytes"
    rul_preproc = b"fake-rul-preproc-bytes"
    (rul_dir / "model.joblib").write_bytes(rul_model)
    (rul_dir / "preprocessor.joblib").write_bytes(rul_preproc)
    (rul_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_type": "rul_regressor",
                "checksums_sha256": {
                    "model.joblib": hashlib.sha256(rul_model).hexdigest(),
                    "preprocessor.joblib": hashlib.sha256(rul_preproc).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )

    anom_model = b"fake-anom-model-bytes"
    anom_preproc = b"fake-anom-preproc-bytes"
    anom_stats = b'{"sensor_2":{"mean":1.0,"std":0.1}}'
    (anom_dir / "model.joblib").write_bytes(anom_model)
    (anom_dir / "preprocessor.joblib").write_bytes(anom_preproc)
    (anom_dir / "baseline_stats.json").write_bytes(anom_stats)
    (anom_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_type": "anomaly_detector",
                "checksums_sha256": {
                    "model.joblib": hashlib.sha256(anom_model).hexdigest(),
                    "preprocessor.joblib": hashlib.sha256(anom_preproc).hexdigest(),
                    "baseline_stats.json": hashlib.sha256(anom_stats).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )


def test_packager_is_bit_for_bit_reproducible_and_round_trips(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    _write_synthetic_artifacts(art_dir)

    s1 = package_artifacts.package_frozen_artifacts(
        artifacts_dir=art_dir,
        output_path=tmp_path / "out1.tar.gz",
    )
    s2 = package_artifacts.package_frozen_artifacts(
        artifacts_dir=art_dir,
        output_path=tmp_path / "out2.tar.gz",
    )
    assert s1["file_count"] == 7
    assert s1["ARTIFACTS_ARCHIVE_SHA256"] == s2["ARTIFACTS_ARCHIVE_SHA256"]
    assert (tmp_path / "out1.tar.gz").read_bytes() == (tmp_path / "out2.tar.gz").read_bytes()


def test_packager_rejects_corrupted_artifact_checksum(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    _write_synthetic_artifacts(art_dir)
    (art_dir / "rul" / "rul-FD001-v1" / "model.joblib").write_bytes(b"tampered")

    with pytest.raises(package_artifacts.ArtifactPackagingError, match="SHA-256 mismatch"):
        package_artifacts.package_frozen_artifacts(
            artifacts_dir=art_dir,
            output_path=tmp_path / "bad.tar.gz",
        )
    assert not (tmp_path / "bad.tar.gz").exists()
