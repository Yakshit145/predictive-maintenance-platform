"""Phase D2 production hardening tests: security headers, hosts, proxy trust, backup & scanner."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.api.deps import get_client_ip
from backend.app.core.config import Settings
from backend.app.main import create_app
from scripts import check_secrets

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "app_env": "development",
        "database_url": "sqlite:///:memory:",
        "load_models_on_startup": False,
        "auth_enabled": False,
    }
    base.update(overrides)
    return Settings(**base)


def test_security_headers_and_no_store_on_sensitive_paths() -> None:
    app = create_app(
        settings=_make_settings(hsts_enabled=True, security_headers_enabled=True),
        init_db=False,
    )
    with TestClient(app) as client:
        live = client.get("/api/v1/health/live")
        assert live.status_code == 200
        assert live.headers["X-Content-Type-Options"] == "nosniff"
        assert live.headers["X-Frame-Options"] == "DENY"
        assert live.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "camera=()" in live.headers["Permissions-Policy"]
        assert "max-age=31536000" in live.headers["Strict-Transport-Security"]

        # Auth/assistant/admin responses carry Cache-Control: no-store.
        asst = client.get("/api/v1/assistant/status")
        assert asst.headers.get("Cache-Control") == "no-store"


def test_trusted_host_middleware_enforces_configured_hosts() -> None:
    app = create_app(
        settings=_make_settings(allowed_hosts="pdm.example.com,backend,127.0.0.1"),
        init_db=False,
    )
    with TestClient(app) as client:
        ok = client.get("/api/v1/health/live", headers={"Host": "pdm.example.com"})
        assert ok.status_code == 200
        bad = client.get("/api/v1/health/live", headers={"Host": "evil.attacker.example"})
        assert bad.status_code == 400


def test_api_docs_disabled_in_production_and_configurable() -> None:
    prod_settings = _make_settings(
        app_env="production",
        database_url="postgresql+psycopg://pdm_user:SuperStrongPass99!@db:5432/pdm",
        auth_enabled=True,
        session_secret="s" * 40,
        expected_rul_manifest_sha256="1" * 64,
        expected_anomaly_manifest_sha256="2" * 64,
        simulator_api_key_hash="3" * 64,
    )
    assert prod_settings.effective_enable_api_docs is False
    prod_app = create_app(settings=prod_settings, init_db=False)
    with TestClient(prod_app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

    dev_app = create_app(settings=_make_settings(enable_api_docs=True), init_db=False)
    with TestClient(dev_app) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_trusted_proxy_ip_extraction_defeats_spoofing() -> None:
    def _fake_request(peer_ip: str, xff: str | None, trusted_cidrs: str) -> SimpleNamespace:
        cfg = _make_settings(trusted_proxy_cidrs=trusted_cidrs)
        headers = {"X-Forwarded-For": xff} if xff is not None else {}
        return SimpleNamespace(
            client=SimpleNamespace(host=peer_ip),
            headers=headers,
            app=SimpleNamespace(state=SimpleNamespace(settings=cfg)),
        )

    # No trusted proxy configured -> ignore X-Forwarded-For completely.
    assert get_client_ip(_fake_request("203.0.113.5", "198.51.100.1", "")) == "203.0.113.5"

    # Untrusted peer spoofing X-Forwarded-For -> ignore header completely.
    assert (
        get_client_ip(_fake_request("203.0.113.9", "198.51.100.1", "172.30.0.10/32"))
        == "203.0.113.9"
    )

    # Trusted proxy with single real client IP.
    assert (
        get_client_ip(_fake_request("172.30.0.10", "198.51.100.42", "172.30.0.10/32"))
        == "198.51.100.42"
    )

    # Trusted proxy with attacker-prepended spoofed hop -> pick rightmost untrusted IP.
    assert (
        get_client_ip(
            _fake_request(
                "172.30.0.10",
                "10.0.0.99, 198.51.100.42, 172.30.0.10",
                "172.30.0.10/32",
            )
        )
        == "198.51.100.42"
    )

    # Invalid CIDR rejected at Settings validation time.
    with pytest.raises(ValidationError, match="TRUSTED_PROXY_CIDRS"):
        _make_settings(trusted_proxy_cidrs="not-a-cidr")


def test_secret_scanner_detects_google_and_other_synthetic_keys() -> None:
    # Construct synthetic keys dynamically so the test file itself never looks like a secret.
    google_aiza = "AI" + "za" + "A" * 35
    google_aq = "AQ." + "Ab8" + "B" * 24
    openai_sk = "sk-" + "proj-" + "C" * 36
    gh_tok = "gh" + "p_" + "D" * 36
    aws_key = "AK" + "IA" + "E" * 16
    priv_hdr = "-----BEGIN " + "PRIVATE KEY-----"

    assert "google_ai_studio_key" in check_secrets.scan_text_for_secrets(google_aiza)
    assert "google_aq_api_key" in check_secrets.scan_text_for_secrets(google_aq)
    assert "openai_compatible_key" in check_secrets.scan_text_for_secrets(openai_sk)
    assert "github_token" in check_secrets.scan_text_for_secrets(gh_tok)
    assert "aws_access_key" in check_secrets.scan_text_for_secrets(aws_key)
    assert "private_key" in check_secrets.scan_text_for_secrets(priv_hdr)
    assert check_secrets.scan_text_for_secrets("normal safe code sample") == []

    assert check_secrets.is_forbidden_tracked_path(".env") is True
    assert check_secrets.is_forbidden_tracked_path(".env.prod") is True
    assert check_secrets.is_forbidden_tracked_path(".env.example") is False
    assert check_secrets.is_forbidden_tracked_path("data/raw/train_FD001.txt") is True
    assert check_secrets.is_forbidden_tracked_path("data/raw/.gitkeep") is False
    assert check_secrets.is_forbidden_tracked_path("artifacts/rul/model.joblib") is True


def test_backup_script_and_production_overlay_safety_guarantees() -> None:
    script = (REPO_ROOT / "scripts" / "backup_postgres.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script
    assert "umask 077" in script
    assert "pg_dump" in script
    assert "pg_restore --list" in script
    assert "trap cleanup EXIT" in script
    for forbidden in ("DROP TABLE", "DROP DATABASE", "TRUNCATE ", "down -v", "volume rm"):
        assert forbidden not in script

    # Syntax-check backup script when a real bash binary exists (skip WSL shim).
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    bash_path = str(git_bash) if git_bash.is_file() else shutil.which("bash")
    if bash_path and "windowsapps" not in bash_path.lower():
        proc = subprocess.run(
            [bash_path, "-n", str(REPO_ROOT / "scripts" / "backup_postgres.sh")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    caddy = (REPO_ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert "Strict-Transport-Security" in caddy
    assert "handle /api/*" in caddy
    assert "flush_interval -1" in caddy
    assert "Authorization delete" in caddy
    assert "@blocked_docs" in caddy

    prod = (REPO_ROOT / "compose.prod.yaml").read_text(encoding="utf-8")
    assert 'APP_ENV: "production"' in prod
    assert 'AUTH_ENABLED: "true"' in prod
    assert "--proxy-headers" in prod
    assert "--forwarded-allow-ips" in prod
    assert "!reset []" in prod
    assert "caddy_data:" in prod
