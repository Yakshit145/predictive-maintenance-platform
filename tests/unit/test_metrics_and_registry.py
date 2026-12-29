"""Unit tests for regression metrics, NASA PHM08 score, and SHA-256 artifact registry."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from ml.training.metrics import (
    compute_regression_metrics,
    evaluate_with_near_eol_slice,
    nasa_phm_score,
)
from ml.training.registry import (
    ArtifactIntegrityError,
    load_artifact_bundle,
    save_artifact_bundle,
)


def test_nasa_phm_score_exact_and_asymmetric() -> None:
    y_true = np.array([50.0, 50.0])
    y_perfect = np.array([50.0, 50.0])
    assert nasa_phm_score(y_true, y_perfect) == pytest.approx(0.0)

    early = nasa_phm_score(np.array([50.0]), np.array([40.0]))  # d = -10
    late = nasa_phm_score(np.array([50.0]), np.array([60.0]))  # d = +10
    assert early == pytest.approx(math.exp(10.0 / 13.0) - 1.0)
    assert late == pytest.approx(math.exp(10.0 / 10.0) - 1.0)
    assert late > early  # Late overestimation penalized more heavily!


def test_compute_metrics_and_near_eol_slice() -> None:
    y_true = np.array([10.0, 50.0, 150.0, 200.0])
    y_pred = np.array([12.0, 48.0, 125.0, 125.0])
    summary = evaluate_with_near_eol_slice(y_true, y_pred, slice_max_rul=125.0)
    assert summary["overall_uncapped"]["n_samples"] == 4
    assert summary["near_eol_le_125"]["n_samples"] == 2
    assert summary["near_eol_le_125"]["mae"] == pytest.approx(2.0)
    assert summary["overall_uncapped"]["mae"] > summary["near_eol_le_125"]["mae"]

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_regression_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_registry_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0])
    model = Ridge(alpha=0.0).fit(x, y)

    bundle_dir = tmp_path / "rul" / "v1"
    save_artifact_bundle(
        artifact_dir=bundle_dir,
        model=model,
        preprocessor={"clip_min": 0.0},
        manifest_fields={"version": "v1", "algorithm": "ridge"},
    )

    loaded_model, loaded_preproc, manifest = load_artifact_bundle(bundle_dir)
    assert manifest["version"] == "v1"
    assert loaded_preproc["clip_min"] == 0.0
    assert loaded_model.predict(np.array([[5.0]]))[0] == pytest.approx(10.0, abs=1e-6)

    # Refuse overwrite without flag
    with pytest.raises(FileExistsError):
        save_artifact_bundle(bundle_dir, model, {"clip_min": 0.0}, {"version": "v1"})

    # Tamper with model.joblib -> must fail SHA-256 verification!
    model_file = bundle_dir / "model.joblib"
    model_file.write_bytes(model_file.read_bytes() + b"corrupt")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        load_artifact_bundle(bundle_dir)
