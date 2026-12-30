"""Phase R2 tests: Render Blueprint, safe artifact bootstrap, Argon2id guard & st.secrets."""

from __future__ import annotations

import hashlib
import io
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from backend.app.cli import fetch_artifacts
from backend.app.core import security
from dashboard.app import config as dash_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_tar_gz(entries: list[tuple[str, bytes | None, str]]) -> bytes:
    """Build an in-memory .tar.gz with ('file' | 'symlink' | 'dir') entries."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name=name)
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                tf.addfile(info)
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            else:
                payload = data or b""
                info.type = tarfile.REGTYPE
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_render_blueprint_schema_and_free_tier_constraints() -> None:
    raw = yaml.safe_load((REPO_ROOT / "render.yaml").read_text(encoding="utf-8"))
    assert "databases" not in raw
    assert "workers" not in raw
    services = raw["services"]
    assert len(services) == 1
    svc = services[0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "docker"
    assert svc["plan"] == "free"
    assert svc["dockerfilePath"] == "./docker/Dockerfile.backend"
    assert svc["healthCheckPath"] == "/api/v1/health/live"
    assert svc["numInstances"] == 1
    assert svc["dockerCommand"] == "sh backend/start_render.sh"
    assert "startCommand" not in svc
    assert "disks" not in svc

    # Verify the referenced startup script enforces LF, fail-closed bootstrap, and single worker.
    start_script_path = REPO_ROOT / "backend" / "start_render.sh"
    assert start_script_path.is_file()
    raw_bytes = start_script_path.read_bytes()
    assert b"\r" not in raw_bytes, "backend/start_render.sh must use LF line endings."
    script_text = raw_bytes.decode("utf-8")
    assert "set -e" in script_text
    fetch_idx = script_text.index("python -m backend.app.cli.fetch_artifacts")
    uvicorn_idx = script_text.index("exec uvicorn backend.app.main:app")
    assert fetch_idx < uvicorn_idx
    assert "--host 0.0.0.0" in script_text
    assert '--port "${PORT:-10000}"' in script_text
    assert "--workers 1" in script_text
    assert "--no-access-log" in script_text
    assert "--proxy-headers" in script_text
    assert '--forwarded-allow-ips="*"' in script_text

    env_map = {item["key"]: item for item in svc["envVars"]}
    assert env_map["APP_ENV"]["value"] == "production"
    assert env_map["AUTH_ENABLED"]["value"] == "true"
    assert env_map["ENABLE_API_DOCS"]["value"] == "false"
    assert env_map["ASSISTANT_ENABLED"]["value"] == "false"
    assert env_map["ASSISTANT_PROVIDER"]["value"] == "disabled"
    for secret_key in (
        "DATABASE_URL",
        "SESSION_SECRET",
        "SIMULATOR_API_KEY_HASH",
        "GEMINI_API_KEY",
        "ARTIFACTS_DOWNLOAD_TOKEN",
    ):
        assert env_map[secret_key].get("sync") is False
        assert "value" not in env_map[secret_key]


def test_fetch_artifacts_opt_in_noop_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARTIFACTS_ARCHIVE_URL", raising=False)
    assert fetch_artifacts.fetch_artifacts_if_configured() == 0


def test_fetch_artifacts_rejects_insecure_url_and_bad_checksum() -> None:
    with pytest.raises(fetch_artifacts.ArtifactBootstrapError, match="https://"):
        fetch_artifacts.download_archive_bytes("http://example.com/a.tar.gz")
    with pytest.raises(fetch_artifacts.ArtifactBootstrapError, match="embedded credentials"):
        fetch_artifacts.download_archive_bytes("https://user:pass@example.com/a.tar.gz")

    archive = _build_tar_gz([("artifacts/rul/rul-FD001-v1/manifest.json", b"{}", "file")])
    with pytest.raises(fetch_artifacts.ArtifactBootstrapError, match="64-character"):
        fetch_artifacts.safe_extract_artifacts_tar(
            archive,
            expected_sha256="bad",
            target_artifacts_dir=Path("/tmp/unused"),
        )
    with pytest.raises(fetch_artifacts.ArtifactBootstrapError, match="SHA-256 mismatch"):
        fetch_artifacts.safe_extract_artifacts_tar(
            archive,
            expected_sha256="0" * 64,
            target_artifacts_dir=Path("/tmp/unused"),
        )


def test_fetch_artifacts_blocks_traversal_symlinks_and_disallowed_prefixes(
    tmp_path: Path,
) -> None:
    for bad_entries in (
        [("artifacts/rul/../../escape.txt", b"x", "file")],
        [("/etc/passwd", b"x", "file")],
        [("artifacts/rul/rul-FD001-v1/evil_link", None, "symlink")],
        [("data/raw/train_FD001.txt", b"x", "file")],
    ):
        archive = _build_tar_gz(bad_entries)
        digest = hashlib.sha256(archive).hexdigest()
        with pytest.raises(fetch_artifacts.ArtifactBootstrapError):
            fetch_artifacts.safe_extract_artifacts_tar(
                archive,
                expected_sha256=digest,
                target_artifacts_dir=tmp_path / "out",
            )


def test_fetch_artifacts_extracts_valid_archive_safely(tmp_path: Path) -> None:
    archive = _build_tar_gz(
        [
            ("artifacts/rul/rul-FD001-v1/manifest.json", b'{"ok":true}', "file"),
            ("artifacts/anomaly/anom-FD001-v1/manifest.json", b'{"ok":true}', "file"),
        ]
    )
    digest = hashlib.sha256(archive).hexdigest()
    extracted = fetch_artifacts.safe_extract_artifacts_tar(
        archive,
        expected_sha256=digest,
        target_artifacts_dir=tmp_path / "artifacts",
    )
    assert extracted == [
        "anomaly/anom-FD001-v1/manifest.json",
        "rul/rul-FD001-v1/manifest.json",
    ]
    assert (tmp_path / "artifacts" / "rul" / "rul-FD001-v1" / "manifest.json").is_file()
    assert (tmp_path / "artifacts" / "anomaly" / "anom-FD001-v1" / "manifest.json").is_file()


def test_argon2_semaphore_bounds_concurrency_without_weakening_params() -> None:
    assert security._PASSWORD_HASHER.memory_cost == 65536
    assert security._PASSWORD_HASHER.time_cost == 2
    assert security._PASSWORD_HASHER.parallelism == 2

    lock = threading.Lock()
    active = 0
    peak = 0

    class _TrackingHasher:
        def hash(self, password: str) -> str:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.04)
                return f"hash:{password}"
            finally:
                with lock:
                    active -= 1

        def verify(self, target: str, password: str) -> bool:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.04)
                return target == f"hash:{password}"
            finally:
                with lock:
                    active -= 1

        def check_needs_rehash(self, _target: str) -> bool:
            return False

    with (
        patch.object(security, "_PASSWORD_HASHER", _TrackingHasher()),
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        hashes = list(pool.map(security.hash_password, [f"pw-{i}" for i in range(6)]))
        checks = list(
            pool.map(
                lambda pair: security.verify_password(pair[0], pair[1]),
                [(f"pw-{i}", hashes[i]) for i in range(6)],
            )
        )
    assert peak <= 2
    assert all(valid for valid, _rehash in checks)


def test_dashboard_settings_reads_streamlit_secrets_without_overriding_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dash_config.get_dashboard_settings.cache_clear()
    monkeypatch.delenv("BACKEND_API_URL", raising=False)
    monkeypatch.setenv("DASHBOARD_API_TIMEOUT_S", "45")
    fake_secrets = {
        "BACKEND_API_URL": "https://pdm-backend.onrender.com/",
        "DASHBOARD_API_TIMEOUT_S": "99",
        "DASHBOARD_AUTH_ENABLED": "true",
    }
    try:
        with patch.object(dash_config, "_read_streamlit_secrets", return_value=fake_secrets):
            cfg = dash_config.get_dashboard_settings()
        assert cfg.backend_api_url == "https://pdm-backend.onrender.com"
        assert cfg.dashboard_api_timeout_s == 45.0
        assert cfg.dashboard_auth_enabled is True
    finally:
        dash_config.get_dashboard_settings.cache_clear()
