"""Unit & API tests for the read-only RUL CV benchmark endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.services.model_loader import ModelManager

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_GENERATED_BENCHMARK = (
    PROJECT_ROOT / "data" / "processed" / "ml_reports" / "rul_cv_benchmark_FD001.json"
)
VERSIONED_BENCHMARK = PROJECT_ROOT / "backend" / "app" / "data" / "rul_cv_benchmark_FD001.json"


def _make_client(
    benchmark_dir: Path,
    artifacts_dir: Path,
    model_manager: ModelManager | None = None,
) -> TestClient:
    cfg = Settings(
        _env_file=None,
        database_url="sqlite:///:memory:",
        benchmark_data_dir=benchmark_dir,
        artifacts_dir=artifacts_dir,
        load_models_on_startup=False,
        auth_enabled=False,
    )
    app = create_app(settings=cfg, model_manager=model_manager or ModelManager(), init_db=False)
    return TestClient(app)


def _synthetic_benchmark() -> dict[str, Any]:
    return {
        "subset": "FD001",
        "n_splits": 5,
        "rul_cap_cycles": 125,
        "evaluation_note": "Synthetic CV evaluation note.",
        "results": [
            {
                "candidate_id": "ridge__raw_linear__inst",
                "algorithm": "ridge",
                "target_strategy": "raw_linear",
                "feature_mode": "instantaneous",
                "window_size": 1,
                "params": {"alpha": 10.0},
                "n_splits": 5,
                "avg_dropped_columns": 7.0,
                "fold_rmse_mean": 44.22,
                "fold_rmse_std": 2.91,
                "fold_near_eol_rmse_mean": 33.92,
                "fold_near_eol_rmse_std": 4.54,
                "overall_uncapped": {
                    "n_samples": 100,
                    "mae": 33.218329152490824,
                    "rmse": 44.31966443982118,
                    "r2": 0.5859858208905129,
                    "nasa_phm_score": 1000.5,
                    "nasa_phm_mean": 10.005,
                },
                "near_eol_le_125": {
                    "n_samples": 60,
                    "mae": 27.22,
                    "rmse": 34.22,
                    "r2": 0.11,
                    "nasa_phm_score": 500.25,
                    "nasa_phm_mean": 8.3375,
                },
            },
            {
                "candidate_id": "xgboost__capped_125__inst",
                "algorithm": "xgboost",
                "target_strategy": "capped_125",
                "feature_mode": "instantaneous",
                "window_size": 1,
                "params": {"n_estimators": 250},
                "n_splits": 5,
                "avg_dropped_columns": 7.0,
                "fold_rmse_mean": 50.75,
                "fold_rmse_std": 2.48,
                "fold_near_eol_rmse_mean": 20.71,
                "fold_near_eol_rmse_std": 1.29,
                "overall_uncapped": {
                    "n_samples": 100,
                    "mae": 34.37,
                    "rmse": 50.81,
                    "r2": 0.45,
                    "nasa_phm_score": 2000.0,
                    "nasa_phm_mean": 20.0,
                },
                "near_eol_le_125": {
                    "n_samples": 60,
                    "mae": 15.080572911795405,
                    "rmse": 20.74661162171644,
                    "r2": 0.6746417180857904,
                    "nasa_phm_score": 300.0,
                    "nasa_phm_mean": 5.0,
                },
            },
        ],
    }


def test_versioned_benchmark_matches_original_and_has_no_test_leakage() -> None:
    assert VERSIONED_BENCHMARK.is_file(), "Sanitized versioned benchmark JSON must exist."
    versioned_data = json.loads(VERSIONED_BENCHMARK.read_text(encoding="utf-8"))
    assert versioned_data["subset"] == "FD001"
    assert len(versioned_data["results"]) == 16

    if REAL_GENERATED_BENCHMARK.is_file():
        original_data = json.loads(REAL_GENERATED_BENCHMARK.read_text(encoding="utf-8"))
        assert versioned_data == original_data

    client = _make_client(PROJECT_ROOT / "backend" / "app" / "data", PROJECT_ROOT / "artifacts")
    resp = client.get("/api/v1/models/benchmarks/rul", params={"subset": "FD001"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["evaluation_scope"] == "cross_validation_train_only"
    assert body["candidate_count"] == 16
    assert body["candidates"][0]["candidate_id"] == "xgboost__capped_125__inst"

    # Cross-reference real frozen manifest only when gitignored artifacts are present locally.
    real_manifest = PROJECT_ROOT / "artifacts" / "rul" / "rul-FD001-v1" / "manifest.json"
    if real_manifest.is_file():
        assert body["selection"]["selected_model_version"] == "rul-FD001-v1"
        assert body["selection"]["selected_candidate_id"] == "xgboost__capped_125__inst"
        assert body["selection"]["selection_verified_in_benchmark"] is True
        assert body["selection"]["test_set_used_during_selection"] is False
        assert sum(1 for c in body["candidates"] if c["is_selected"]) == 1
    else:
        assert body["selection"]["selection_source"] is None
        assert all(not c["is_selected"] for c in body["candidates"])

    serialized = json.dumps(body).lower()
    assert "actual_rul" not in serialized
    assert "test_predictions" not in serialized
    assert "rul_fd001" not in serialized
    assert "per_fold_metrics" in body["unavailable_fields"]


def test_benchmark_manifest_cross_reference_synthetic(tmp_path: Path) -> None:
    """Clean-clone safe test verifying manifest cross-reference without gitignored artifacts."""
    art_dir = tmp_path / "artifacts" / "rul" / "rul-FD001-v1"
    art_dir.mkdir(parents=True)
    (art_dir / "manifest.json").write_text(
        json.dumps(
            {
                "subset": "FD001",
                "version": "rul-FD001-v1",
                "candidate_id": "xgboost__capped_125__inst",
                "selection_rationale": "Synthetic selection rationale for CI.",
                "test_set_used_during_selection": False,
            }
        ),
        encoding="utf-8",
    )

    client = _make_client(PROJECT_ROOT / "backend" / "app" / "data", tmp_path / "artifacts")
    resp = client.get("/api/v1/models/benchmarks/rul", params={"subset": "FD001"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["selection"]["selected_model_version"] == "rul-FD001-v1"
    assert body["selection"]["selected_candidate_id"] == "xgboost__capped_125__inst"
    assert body["selection"]["selection_source"] == "active_rul_manifest"
    assert body["selection"]["selection_verified_in_benchmark"] is True
    assert body["selection"]["test_set_used_during_selection"] is False
    assert sum(1 for c in body["candidates"] if c["is_selected"]) == 1


def test_benchmark_sort_and_missing_manifest(tmp_path: Path) -> None:
    bdir = tmp_path / "bench"
    bdir.mkdir()
    (bdir / "rul_cv_benchmark_FD001.json").write_text(
        json.dumps(_synthetic_benchmark()), encoding="utf-8"
    )
    client = _make_client(bdir, tmp_path / "no_artifacts")

    r_near = client.get("/api/v1/models/benchmarks/rul?sort_by=near_eol_rmse")
    assert r_near.status_code == 200
    body_near = r_near.json()
    assert body_near["candidates"][0]["candidate_id"] == "xgboost__capped_125__inst"
    assert body_near["candidates"][0]["near_eol_le_125"]["rmse"] == 20.74661162171644
    assert body_near["selection"]["selected_candidate_id"] is None
    assert body_near["selection"]["selection_source"] is None
    assert all(not c["is_selected"] for c in body_near["candidates"])

    r_overall = client.get("/api/v1/models/benchmarks/rul?sort_by=overall_rmse")
    assert r_overall.status_code == 200
    assert r_overall.json()["candidates"][0]["candidate_id"] == "ridge__raw_linear__inst"


@pytest.mark.parametrize(
    ("filename", "payload", "expected_status", "expected_code"),
    [
        (None, None, 404, "benchmark_not_found"),
        ("rul_cv_benchmark_FD001.json", "{not-json", 503, "benchmark_invalid"),
        ("rul_cv_benchmark_FD001.json", json.dumps({"results": []}), 503, "benchmark_invalid"),
        (
            "rul_cv_benchmark_FD001.json",
            json.dumps({**_synthetic_benchmark(), "actual_rul": [1, 2]}),
            503,
            "benchmark_invalid",
        ),
    ],
)
def test_benchmark_errors_and_validation(
    tmp_path: Path,
    filename: str | None,
    payload: str | None,
    expected_status: int,
    expected_code: str,
) -> None:
    bdir = tmp_path / "bench"
    bdir.mkdir()
    if filename and payload is not None:
        (bdir / filename).write_text(payload, encoding="utf-8")

    client = _make_client(bdir, tmp_path / "no_artifacts")
    resp = client.get("/api/v1/models/benchmarks/rul?subset=FD001")
    assert resp.status_code == expected_status
    assert resp.json()["error"]["code"] == expected_code


def test_benchmark_rejects_path_traversal_subset(tmp_path: Path) -> None:
    client = _make_client(tmp_path, tmp_path / "no_artifacts")
    resp = client.get("/api/v1/models/benchmarks/rul", params={"subset": "../secret"})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "request_validation_error"
