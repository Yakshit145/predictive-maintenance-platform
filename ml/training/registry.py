"""Versioned model artifact persistence with SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn


class ArtifactIntegrityError(Exception):
    """Raised when a model artifact is missing, tampered with, or fails checksum verification."""


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 64), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_library_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import xgboost

        versions["xgboost"] = xgboost.__version__
    except ImportError:
        versions["xgboost"] = "not_installed"
    return versions


def save_artifact_bundle(
    artifact_dir: Path,
    model: Any,
    preprocessor: dict[str, Any],
    manifest_fields: dict[str, Any],
    extra_json_files: dict[str, dict[str, Any]] | None = None,
    overwrite: bool = False,
) -> Path:
    """Save model.joblib, preprocessor.joblib, manifest.json (and optional JSON files)."""
    if artifact_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Artifact directory already exists (refusing to overwrite): {artifact_dir}"
        )

    tmp_dir = artifact_dir.parent / f".{artifact_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        model_path = tmp_dir / "model.joblib"
        preproc_path = tmp_dir / "preprocessor.joblib"
        joblib.dump(model, model_path)
        joblib.dump(preprocessor, preproc_path)

        checksums = {
            "model.joblib": compute_sha256(model_path),
            "preprocessor.joblib": compute_sha256(preproc_path),
        }

        if extra_json_files:
            for filename, payload in extra_json_files.items():
                out_path = tmp_dir / filename
                with out_path.open("w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                checksums[filename] = compute_sha256(out_path)

        manifest = {
            **manifest_fields,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "library_versions": runtime_library_versions(),
            "checksums_sha256": checksums,
        }
        manifest_path = tmp_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

        if artifact_dir.exists():
            shutil.rmtree(artifact_dir)
        tmp_dir.replace(artifact_dir)
        return artifact_dir
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def load_artifact_bundle(artifact_dir: Path) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 checksums and load (model, preprocessor, manifest)."""
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        raise ArtifactIntegrityError(f"Missing manifest.json in {artifact_dir}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    checksums: dict[str, str] = manifest.get("checksums_sha256", {})
    for filename in ("model.joblib", "preprocessor.joblib"):
        file_path = artifact_dir / filename
        if not file_path.exists():
            raise ArtifactIntegrityError(f"Missing {filename} in {artifact_dir}")
        expected = checksums.get(filename)
        if not expected:
            raise ArtifactIntegrityError(f"Missing checksum entry for {filename} in manifest.json")
        actual = compute_sha256(file_path)
        if actual != expected:
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for {file_path}: expected {expected}, got {actual}"
            )

    model = joblib.load(artifact_dir / "model.joblib")
    preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
    return model, preprocessor, manifest
