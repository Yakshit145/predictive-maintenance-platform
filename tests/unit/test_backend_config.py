"""Unit tests for backend Settings validation, hardening, health sanitization, and CORS."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.core.logging import JsonLogFormatter
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.model_loader import ModelManager
from backend.app.services.rul_service import classify_health_status
from ml.training.registry import ArtifactIntegrityError


def test_default_settings_valid() -> None:
    s = Settings(_env_file=None)
    assert s.rul_healthy_min == 50.0
    assert s.rul_warning_min == 20.0
    assert s.anomaly_consecutive_required == 2
    assert s.anomaly_alert_severity == "warning"
    assert s.alert_cooldown_cycles == 0
    assert s.app_env == "development"
    assert s.effective_expose_health_details is True
    assert s.cors_allow_methods == ("GET", "POST", "PATCH", "OPTIONS")
    assert s.cors_allow_headers == (
        "Content-Type",
        "X-Request-ID",
        "Authorization",
        "X-Simulator-API-Key",
    )
    assert s.db_connect_timeout_s == 5
    assert s.db_pool_size == 5
    assert s.db_max_overflow == 10
    assert s.db_pool_recycle_s == 1800


def test_rejects_critical_anomaly_alert_severity() -> None:
    with pytest.raises(ValidationError, match="cannot be 'critical'"):
        Settings(_env_file=None, anomaly_alert_severity="critical")  # type: ignore[arg-type]


def test_rejects_invalid_rul_threshold_order() -> None:
    with pytest.raises(ValidationError, match="strictly less than"):
        Settings(_env_file=None, rul_warning_min=50.0, rul_healthy_min=50.0)
    with pytest.raises(ValidationError, match="strictly less than"):
        Settings(_env_file=None, rul_warning_min=60.0, rul_healthy_min=50.0)


def test_health_status_boundaries() -> None:
    s = Settings(_env_file=None, rul_healthy_min=50.0, rul_warning_min=20.0)
    assert classify_health_status(50.01, s) == "healthy"
    assert classify_health_status(50.0, s) == "warning"
    assert classify_health_status(20.01, s) == "warning"
    assert classify_health_status(20.0, s) == "critical"
    assert classify_health_status(0.0, s) == "critical"


@pytest.mark.parametrize(
    "bad_url",
    [
        "postgresql+psycopg://pdm_user:CHANGE_ME_LOCAL_ONLY@db:5432/pdm_db",
        "postgresql+psycopg://pdm_user:changeme@db:5432/pdm_db",
        "postgresql+psycopg://pdm_user@db:5432/pdm_db",
        "postgresql+psycopg://pdm_user:placeholder@db:5432/pdm_db",
    ],
)
def test_production_rejects_empty_or_placeholder_db_password(bad_url: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, app_env="production", database_url=bad_url)
    msg = str(exc_info.value)
    assert "must not use an empty or placeholder password" in msg
    assert "CHANGE_ME_LOCAL_ONLY" not in msg


def test_production_accepts_strong_password_and_hides_health_details() -> None:
    prod_kwargs = {
        "_env_file": None,
        "app_env": "production",
        "database_url": "postgresql+psycopg://pdm_user:Strong_Rnd_Pass_987!@db:5432/pdm_db",
        "session_secret": "a" * 40,
        "expected_rul_manifest_sha256": "b" * 64,
        "expected_anomaly_manifest_sha256": "c" * 64,
        "simulator_api_key_hash": "d" * 64,
    }
    s = Settings(**prod_kwargs)
    assert s.effective_expose_health_details is False
    override = Settings(**prod_kwargs, expose_health_details=True)
    assert override.effective_expose_health_details is True


def test_manifest_sha256_setting_validation() -> None:
    valid_upper = "A" * 64
    s = Settings(
        _env_file=None,
        expected_rul_manifest_sha256=f"  {valid_upper}  ",
        expected_anomaly_manifest_sha256="   ",
    )
    assert s.expected_rul_manifest_sha256 == "a" * 64
    assert s.expected_anomaly_manifest_sha256 is None

    with pytest.raises(ValidationError, match="64 hexadecimal characters"):
        Settings(_env_file=None, expected_rul_manifest_sha256="not-a-sha256")


def test_postgres_engine_applies_pool_and_timeout_settings() -> None:
    with patch("backend.app.db.session.create_engine") as mock_create:
        create_db_engine(
            "postgresql+psycopg://u:p@localhost:5432/db",
            connect_timeout_s=8,
            pool_size=7,
            max_overflow=14,
            pool_recycle_s=900,
        )
        _, kwargs = mock_create.call_args
        assert kwargs["pool_pre_ping"] is True
        assert kwargs["pool_size"] == 7
        assert kwargs["max_overflow"] == 14
        assert kwargs["pool_recycle"] == 900
        assert kwargs["connect_args"] == {"connect_timeout": 8}


def test_manifest_pin_verification_fails_before_unpickling(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({"version": "test-v1"}), encoding="utf-8")
    good_digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    bad_digest = "0" * 64

    # Matching pin proceeds normally
    ModelManager._verify_manifest_pin(tmp_path, good_digest)

    # Mismatched pin raises BEFORE load_artifact_bundle is called
    with (
        patch("backend.app.services.model_loader.load_artifact_bundle") as mock_load,
        pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch for manifest"),
    ):
        ModelManager._load_one(tmp_path, "rul_regressor", expected_manifest_sha256=bad_digest)
    mock_load.assert_not_called()

    # Missing manifest raises cleanly
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ArtifactIntegrityError, match="Missing manifest file"):
        ModelManager._verify_manifest_pin(empty_dir, good_digest)


def test_health_ready_sanitizes_errors_in_production_and_logs_internally() -> None:
    cfg = Settings(
        _env_file=None,
        app_env="production",
        database_url="postgresql+psycopg://pdm_user:Strong_Rnd_Pass_987!@db:5432/pdm_db",
        session_secret="a" * 40,
        simulator_api_key_hash="d" * 64,
        load_models_on_startup=False,
    )
    mgr = ModelManager()
    mgr.load_errors["rul_model"] = "/secret/internal/path/rul/model.joblib tampered"
    mgr.load_errors["anomaly_model"] = "/secret/internal/path/anom/model.joblib missing"
    app = create_app(settings=cfg, model_manager=mgr, init_db=False)

    log_buf = io.StringIO()
    handler = logging.StreamHandler(log_buf)
    handler.setFormatter(JsonLogFormatter())
    health_logger = logging.getLogger("backend.app.api.v1.health")
    health_logger.addHandler(handler)

    broken_db = MagicMock()
    broken_db.execute.side_effect = RuntimeError("FATAL: password failed for host secret-db:5432")

    def _override_db():
        yield broken_db

    app.dependency_overrides[get_db] = _override_db

    try:
        with TestClient(app) as client:
            resp = client.get("/api/v1/health/ready")
    finally:
        health_logger.removeHandler(handler)

    logged = log_buf.getvalue()
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["database"]["error"] == "database_unavailable"
    assert body["rul_model"]["error"] == "model_unavailable"
    assert body["anomaly_model"]["error"] == "model_unavailable"
    assert "secret-db" not in resp.text
    assert "/secret/internal/path" not in resp.text
    # Full detail MUST still be logged internally as structured JSON
    assert "secret-db:5432" in logged
    assert "/secret/internal/path/rul/model.joblib" in logged
    assert "health_ready_db_error" in logged


def test_cors_restricts_methods_and_headers() -> None:
    cfg = Settings(
        _env_file=None,
        dashboard_origins="http://localhost:8501",
        load_models_on_startup=False,
    )
    app = create_app(settings=cfg, model_manager=ModelManager(), init_db=False)
    with TestClient(app) as client:
        ok = client.options(
            "/api/v1/health/live",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "Content-Type, X-Request-ID",
            },
        )
        assert ok.status_code == 200
        allow_methods = ok.headers.get("access-control-allow-methods", "")
        assert "PATCH" in allow_methods
        assert "DELETE" not in allow_methods
        assert "*" not in allow_methods

        bad = client.options(
            "/api/v1/health/live",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "DELETE",
            },
        )
        assert bad.status_code == 400


def test_dashboard_error_hint_is_environment_neutral() -> None:
    source = (
        Path(__file__).resolve().parents[2] / "dashboard" / "app" / "components" / "feedback.py"
    ).read_text(encoding="utf-8")
    assert ".venv\\Scripts\\python.exe" not in source
    assert "BACKEND_API_URL" in source
