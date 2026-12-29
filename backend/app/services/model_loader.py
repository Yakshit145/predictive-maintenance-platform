"""Startup loader and integrity verifier for frozen Phase 3 ML model bundles."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.errors import ModelUnavailableError
from ml.features.engineering import FeatureSpec
from ml.training.registry import ArtifactIntegrityError, compute_sha256, load_artifact_bundle

logger = logging.getLogger(__name__)


@dataclass
class LoadedBundle:
    """In-memory verified model bundle plus parsed FeatureSpec."""

    version: str
    artifact_dir: Path
    model: Any
    preprocessor: dict[str, Any]
    manifest: dict[str, Any]
    feature_spec: FeatureSpec


class ModelManager:
    """Holds active frozen RUL and anomaly model bundles loaded once at startup."""

    def __init__(self) -> None:
        self.rul_bundle: LoadedBundle | None = None
        self.anomaly_bundle: LoadedBundle | None = None
        self.load_errors: dict[str, str] = {}

    @staticmethod
    def _verify_extra_checksums(artifact_dir: Path, manifest: dict[str, Any]) -> None:
        checksums: dict[str, str] = manifest.get("checksums_sha256", {})
        for filename, expected_hash in checksums.items():
            if filename in {"model.joblib", "preprocessor.joblib"}:
                continue
            file_path = artifact_dir / filename
            if not file_path.exists():
                raise ArtifactIntegrityError(f"Missing extra artifact file {file_path}")
            actual = compute_sha256(file_path)
            if actual != expected_hash:
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for {file_path}: expected {expected_hash}, got {actual}"
                )

    @staticmethod
    def _verify_manifest_pin(artifact_dir: Path, expected_manifest_sha256: str | None) -> None:
        if not expected_manifest_sha256:
            return
        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactIntegrityError(f"Missing manifest file for pinned check: {manifest_path}")
        actual = compute_sha256(manifest_path).lower()
        expected = expected_manifest_sha256.strip().lower()
        if actual != expected:
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for manifest {manifest_path}: expected {expected}, got {actual}"
            )

    @classmethod
    def _load_one(
        cls,
        artifact_dir: Path,
        expected_type: str,
        expected_manifest_sha256: str | None = None,
    ) -> LoadedBundle:
        # Verify optional pinned manifest digest BEFORE unpickling any joblib artifact.
        cls._verify_manifest_pin(artifact_dir, expected_manifest_sha256)
        model, preproc, manifest = load_artifact_bundle(artifact_dir)
        cls._verify_extra_checksums(artifact_dir, manifest)

        if manifest.get("model_type") != expected_type:
            raise ArtifactIntegrityError(
                f"Expected model_type='{expected_type}', got '{manifest.get('model_type')}'"
            )
        spec_dict = preproc.get("feature_spec")
        if not isinstance(spec_dict, dict):
            raise ArtifactIntegrityError(f"Missing feature_spec in preprocessor for {artifact_dir}")
        feature_spec = FeatureSpec.from_dict(spec_dict)
        return LoadedBundle(
            version=str(manifest["version"]),
            artifact_dir=artifact_dir,
            model=model,
            preprocessor=preproc,
            manifest=manifest,
            feature_spec=feature_spec,
        )

    def load_from_settings(self, settings: Settings) -> None:
        """Attempt to load both frozen artifacts, recording explicit readiness errors."""
        self.load_errors.clear()
        try:
            self.rul_bundle = self._load_one(
                settings.active_rul_artifact_dir,
                "rul_regressor",
                expected_manifest_sha256=settings.expected_rul_manifest_sha256,
            )
            logger.info(
                "Loaded frozen RUL model %s (%s, %d features)",
                self.rul_bundle.version,
                self.rul_bundle.feature_spec.feature_mode,
                len(self.rul_bundle.feature_spec.output_columns),
            )
        except Exception as exc:
            self.rul_bundle = None
            self.load_errors["rul_model"] = str(exc)
            logger.error(
                "Failed to load RUL model from %s: %s", settings.active_rul_artifact_dir, exc
            )

        try:
            self.anomaly_bundle = self._load_one(
                settings.active_anomaly_artifact_dir,
                "anomaly_detector",
                expected_manifest_sha256=settings.expected_anomaly_manifest_sha256,
            )
            logger.info(
                "Loaded frozen anomaly model %s (threshold=%.6f, %d features)",
                self.anomaly_bundle.version,
                float(self.anomaly_bundle.preprocessor["threshold"]),
                len(self.anomaly_bundle.feature_spec.output_columns),
            )
        except Exception as exc:
            self.anomaly_bundle = None
            self.load_errors["anomaly_model"] = str(exc)
            logger.error(
                "Failed to load anomaly model from %s: %s",
                settings.active_anomaly_artifact_dir,
                exc,
            )

    def require_rul_bundle(self) -> LoadedBundle:
        if self.rul_bundle is None:
            detail = self.load_errors.get("rul_model", "not loaded")
            raise ModelUnavailableError(f"Active RUL model is unavailable: {detail}")
        return self.rul_bundle

    def require_anomaly_bundle(self) -> LoadedBundle:
        if self.anomaly_bundle is None:
            detail = self.load_errors.get("anomaly_model", "not loaded")
            raise ModelUnavailableError(f"Active anomaly model is unavailable: {detail}")
        return self.anomaly_bundle

    @property
    def is_ready(self) -> bool:
        return self.rul_bundle is not None and self.anomaly_bundle is not None
