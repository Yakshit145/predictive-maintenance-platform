"""Phase E2.1 focused security audit tests: HKDF rotation, CSRF, bootstrap, config, audit."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.core.errors import ConfigurationError, ConflictError
from backend.app.core.security import decrypt_secret, encrypt_secret, login_rate_limiter
from backend.app.db.base import Base
from backend.app.db.models import AuditLog, User
from backend.app.db.seed import seed_machines
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.auth_service import bootstrap_admin_user
from backend.app.services.oauth_service import handle_google_callback, start_google_oauth


class _FakeKey:
    def __init__(self, key: Any) -> None:
        self.key = key


class _FakeJwks:
    def __init__(self, pub: Any) -> None:
        self._pub = pub

    def get_signing_key_from_jwt(self, _t: str) -> _FakeKey:
        return _FakeKey(self._pub)


def _setup_app(tmp_path: Path, **overrides: Any):
    login_rate_limiter.reset()
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{tmp_path / 'audit_e21.db'}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    with session_local() as db:
        seed_machines(db, {1: 4}, subset="FD001", default_interval_ms=1000)
        db.commit()

    sim_key = "e21-sim-key-secret-value-at-least-32-chars"
    cfg_kwargs: dict[str, Any] = {
        "_env_file": None,
        "database_url": db_url,
        "load_models_on_startup": False,
        "auth_enabled": True,
        "session_secret": "old-session-secret-material-32-chars-minimum-0001",
        "dashboard_origins": "http://localhost:8501,http://127.0.0.1:8501",
        "simulator_api_key_hash": hashlib.sha256(sim_key.encode("utf-8")).hexdigest(),
    }
    cfg_kwargs.update(overrides)
    settings = Settings(**cfg_kwargs)
    app = create_app(settings=settings, init_db=False)

    def _override_db():
        with session_local() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app), session_local, settings, sim_key, engine


def test_oauth_pkce_hkdf_no_google_secret_fallback_and_key_rotation(tmp_path: Path) -> None:
    # 1) Missing SESSION_SECRET fails clearly even when GOOGLE_CLIENT_SECRET is set!
    no_secret_settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'no_sec.db'}",
        session_secret=None,
        google_client_id="gid.apps.googleusercontent.com",
        google_client_secret="gsecret-must-never-be-encryption-key-12345",
        google_redirect_uri="http://127.0.0.1:8000/api/v1/auth/google/callback",
    )
    _, sl_no, _, _, eng_no = _setup_app(tmp_path / "no_sec_db")
    try:
        with sl_no() as db, pytest.raises(ConfigurationError, match="SESSION_SECRET"):
            start_google_oauth(db, settings=no_secret_settings)
    finally:
        eng_no.dispose()

    # 2) Short secret rejected by HKDF key derivation
    with pytest.raises(ValueError, match="32 characters"):
        encrypt_secret("verifier", "too-short")

    # 3) Key rotation decrypts in-flight ciphertext using SESSION_SECRET_PREVIOUS
    old_secret = "old-session-secret-material-32-chars-minimum-0001"
    new_secret = "new-session-secret-material-32-chars-minimum-0002"
    ct = encrypt_secret("my-pkce-verifier", old_secret)
    with pytest.raises(ValueError, match="Unable to decrypt"):
        decrypt_secret(ct, new_secret)
    assert decrypt_secret(ct, new_secret, previous_secret_material=old_secret) == "my-pkce-verifier"

    # 4) Full OAuth callback succeeds across SESSION_SECRET rotation
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks = _FakeJwks(priv.public_key())
    client, sl, settings, _, eng = _setup_app(
        tmp_path / "rot",
        session_secret=old_secret,
        google_client_id="gid.apps.googleusercontent.com",
        google_client_secret="gsecret-12345",
        google_redirect_uri="http://127.0.0.1:8000/api/v1/auth/google/callback",
    )
    try:
        with sl() as db:
            url, _ = start_google_oauth(db, settings=settings)
            qs = parse_qs(urlparse(url).query)
            rotated = settings.model_copy(
                update={"session_secret": new_secret, "session_secret_previous": old_secret}
            )
            token = jwt.encode(
                {
                    "iss": "https://accounts.google.com",
                    "aud": settings.google_client_id,
                    "sub": "sub-rot-1",
                    "email": "rot@example.com",
                    "email_verified": True,
                    "nonce": qs["nonce"][0],
                    "exp": int(time.time()) + 300,
                },
                priv,
                algorithm="RS256",
            )
            user, _, _ = handle_google_callback(
                db,
                code="c",
                state=qs["state"][0],
                settings=rotated,
                token_exchanger=lambda **_kw: {"id_token": token},
                jwks_client=jwks,
            )
            assert user.email == "rot@example.com"
    finally:
        client.close()
        eng.dispose()


def test_cookie_csrf_protection_and_bearer_bypass(tmp_path: Path) -> None:
    client, sl, settings, _, eng = _setup_app(tmp_path)
    try:
        with sl() as db:
            bootstrap_admin_user(db, email="adm@example.com", password="AdminStrongPassword!99")

        login = client.post(
            "/api/v1/auth/login",
            json={"email": "adm@example.com", "password": "AdminStrongPassword!99"},
        )
        assert login.status_code == 200
        tok = login.json()["session_token"]
        # TestClient automatically stores the HttpOnly session cookie!
        assert settings.session_cookie_name in client.cookies

        # 1) Missing Origin & Referer on cookie-authenticated POST -> 403 csrf_origin_missing
        miss = client.post("/api/v1/simulator/sessions/FD001-E001/start")
        assert miss.status_code == 403
        assert miss.json()["error"]["code"] == "csrf_origin_missing"

        # 2) Evil cross-origin cookie-authenticated POST -> 403 csrf_origin_denied
        evil = client.post(
            "/api/v1/simulator/sessions/FD001-E001/start",
            headers={"Origin": "https://evil.example.com"},
        )
        assert evil.status_code == 403
        assert evil.json()["error"]["code"] == "csrf_origin_denied"

        # 3) Cookie-authenticated PATCH cross-origin -> 403 csrf_origin_denied
        evil_patch = client.patch(
            "/api/v1/admin/users/1/role",
            json={"role": "user"},
            headers={"Origin": "https://evil.example.com"},
        )
        assert evil_patch.status_code == 403
        assert evil_patch.json()["error"]["code"] == "csrf_origin_denied"

        # 4) Valid allowed dashboard Origin on cookie-authenticated POST -> 200
        ok_origin = client.post(
            "/api/v1/simulator/sessions/FD001-E001/start",
            headers={"Origin": "http://localhost:8501"},
        )
        assert ok_origin.status_code == 200

        # 5) Valid Referer fallback on cookie-authenticated POST -> 200
        ok_ref = client.post(
            "/api/v1/simulator/sessions/FD001-E001/pause",
            headers={"Referer": "http://127.0.0.1:8501/simulation-control"},
        )
        assert ok_ref.status_code == 200

        # 6) Bearer-token POST without Origin/Referer succeeds cleanly (no CSRF needed)
        client.cookies.clear()
        ok_bearer = client.post(
            "/api/v1/simulator/sessions/FD001-E001/resume",
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert ok_bearer.status_code == 200

        # Verify CSRF denials were audited cleanly
        with sl() as db:
            csrf_logs = (
                db.execute(select(AuditLog).where(AuditLog.action == "auth.csrf_denied"))
                .scalars()
                .all()
            )
            assert len(csrf_logs) == 3
            assert tok not in str([lg.event_metadata for lg in csrf_logs])
    finally:
        client.close()
        eng.dispose()


def test_admin_bootstrap_safety_idempotency_and_concurrency(tmp_path: Path) -> None:
    client, sl, _, _, eng = _setup_app(tmp_path)
    try:
        # Register ordinary user first
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "normal@example.com",
                "password": "NormalUserPassword!1",
                "display_name": "Normal User",
            },
        )
        assert reg.status_code == 201

        with sl() as db:
            # 1) Refuses to silently promote existing ordinary user
            with pytest.raises(ConflictError, match="ordinary user account"):
                bootstrap_admin_user(db, email="normal@example.com", password="NewPassword!999")
            u_check = db.execute(
                select(User).where(User.email == "normal@example.com")
            ).scalar_one()
            assert u_check.role == "user"

            # 2) Initial admin created cleanly
            adm, created1 = bootstrap_admin_user(
                db, email="first.admin@example.com", password="FirstAdminPassword!1"
            )
            assert created1 is True
            orig_hash = adm.password_hash

            # 3) Repeated call is idempotent and does NOT overwrite password
            adm2, created2 = bootstrap_admin_user(
                db, email="first.admin@example.com", password="DifferentPassword!2"
            )
            assert created2 is False
            assert adm2.id == adm.id
            assert adm2.password_hash == orig_hash

            # 4) Refuses creating a second distinct admin without explicit flag
            with pytest.raises(ConflictError, match="active administrator already exists"):
                bootstrap_admin_user(
                    db, email="second.admin@example.com", password="SecondAdminPassword!1"
                )

        # 5) Concurrent bootstrap calls for the same admin converge cleanly
        def _worker(_i: int) -> tuple[int, bool]:
            with sl() as s:
                a, c = bootstrap_admin_user(
                    s, email="first.admin@example.com", password="FirstAdminPassword!1"
                )
                return a.id, c

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(4)))
        assert all(uid == adm.id and created is False for uid, created in results)
    finally:
        client.close()
        eng.dispose()


def test_production_unsafe_config_combinations_and_denied_audit_logging(tmp_path: Path) -> None:
    strong_db = "postgresql+psycopg://pdm_user:SuperStrongSecret99!@db:5432/pdm"
    strong_sec = "x" * 40

    # Wildcard CORS rejected in production
    with pytest.raises(ValueError, match="wildcard"):
        Settings(
            _env_file=None,
            app_env="production",
            database_url=strong_db,
            session_secret=strong_sec,
            dashboard_origins="*",
        )

    # SameSite=None without Secure rejected in production
    with pytest.raises(ValueError, match="SameSite=None"):
        Settings(
            _env_file=None,
            app_env="production",
            database_url=strong_db,
            session_secret=strong_sec,
            session_cookie_samesite="none",
            session_cookie_secure=False,
        )

    # Verify anonymous, user->admin, and simulator->admin denials are each audited cleanly once
    client, sl, _, sim_key, eng = _setup_app(tmp_path)
    try:
        assert client.get("/api/v1/admin/users").status_code == 401
        assert client.get("/api/v1/dashboard/overview").status_code == 401
        assert (
            client.get("/api/v1/admin/users", headers={"X-Simulator-API-Key": sim_key}).status_code
            == 403
        )
        with sl() as db:
            denied = (
                db.execute(select(AuditLog).where(AuditLog.action == "auth.permission_denied"))
                .scalars()
                .all()
            )
            assert len(denied) == 3
            blob = str([d.event_metadata for d in denied])
            assert sim_key not in blob
    finally:
        client.close()
        eng.dispose()
