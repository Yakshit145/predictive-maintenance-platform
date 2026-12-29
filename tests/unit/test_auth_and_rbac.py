"""Comprehensive Phase E2 tests: Argon2id, sessions, rate limit, RBAC, OAuth, simulator, audit."""

from __future__ import annotations

import hashlib
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.core.security import login_rate_limiter, sanitize_metadata, sha256_hex
from backend.app.db.base import Base, utc_now
from backend.app.db.models import AuditLog, OAuthState, User, UserSession
from backend.app.db.seed import seed_machines
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.auth_service import bootstrap_admin_user
from backend.app.services.oauth_service import handle_google_callback, start_google_oauth


class _FakeSigningKey:
    def __init__(self, key: Any) -> None:
        self.key = key


class _FakeJwksClient:
    def __init__(self, public_key: Any) -> None:
        self._public_key = public_key

    def get_signing_key_from_jwt(self, _token: str) -> _FakeSigningKey:
        return _FakeSigningKey(self._public_key)


def _make_auth_env(tmp_path: Path, **setting_overrides: Any):
    login_rate_limiter.reset()
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{tmp_path / 'auth_test.db'}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    with session_local() as db:
        seed_machines(db, {1: 5}, subset="FD001", default_interval_ms=1000)
        db.commit()

    sim_key = "sim-test-secret-key-at-least-32-chars"
    sim_hash = hashlib.sha256(sim_key.encode("utf-8")).hexdigest()
    defaults: dict[str, Any] = {
        "_env_file": None,
        "database_url": db_url,
        "load_models_on_startup": False,
        "auth_enabled": True,
        "session_secret": "test-session-secret-key-with-sufficient-entropy-12345",
        "simulator_api_key_hash": sim_hash,
        "login_rate_limit_attempts": 5,
        "login_rate_limit_window_s": 60,
    }
    defaults.update(setting_overrides)
    settings = Settings(**defaults)
    app = create_app(settings=settings, init_db=False)

    def _override_db():
        with session_local() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)
    return client, session_local, settings, sim_key, engine


def _register(
    client: TestClient, email: str, password: str = "StrongPass!123", name: str = "Alice"
):
    return client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": name},
    )


def test_production_config_rejects_auth_disabled_and_weak_session_secret() -> None:
    with pytest.raises(ValueError, match="AUTH_ENABLED"):
        Settings(
            _env_file=None,
            app_env="production",
            database_url="postgresql+psycopg://pdm_user:SuperStrongSecretPass99!@db:5432/pdm",
            auth_enabled=False,
            session_secret="a" * 40,
        )
    with pytest.raises(ValueError, match="SESSION_SECRET"):
        Settings(
            _env_file=None,
            app_env="production",
            database_url="postgresql+psycopg://pdm_user:SuperStrongSecretPass99!@db:5432/pdm",
            auth_enabled=True,
            session_secret="short",
        )


def test_registration_login_session_lifecycle_and_no_raw_tokens_stored(tmp_path: Path) -> None:
    client, session_local, settings, _, engine = _make_auth_env(tmp_path)
    try:
        # 1) Registration normalizes email, returns token once, sets HttpOnly cookie, hides hash
        reg = _register(client, "  Alice@Example.COM ", name="Alice Operator")
        assert reg.status_code == 201
        body = reg.json()
        assert body["user"]["email"] == "alice@example.com"
        assert body["user"]["role"] == "user"
        assert body["user"]["email_verified"] is False
        assert "password_hash" not in body["user"]
        raw_token = body["session_token"]
        assert len(raw_token) >= 40
        assert "httponly" in reg.headers.get("set-cookie", "").lower()
        assert "samesite=lax" in reg.headers.get("set-cookie", "").lower()

        # Verify raw token is NEVER persisted — only SHA-256 hash!
        with session_local() as db:
            user = db.execute(select(User).where(User.email == "alice@example.com")).scalar_one()
            assert user.password_hash is not None
            assert user.password_hash.startswith("$argon2id$")
            assert "StrongPass!123" not in user.password_hash
            sess = db.execute(select(UserSession)).scalar_one()
            assert sess.session_token_hash == sha256_hex(raw_token)
            assert sess.session_token_hash != raw_token

        # 2) Duplicate email rejected
        dup = _register(client, "alice@example.com")
        assert dup.status_code == 409

        # 3) Wrong password and unknown email produce identical generic message
        bad_pw = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "WrongPassword!"},
        )
        bad_em = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "WrongPassword!"},
        )
        assert bad_pw.status_code == 401 and bad_em.status_code == 401
        assert bad_pw.json()["error"]["message"] == bad_em.json()["error"]["message"]

        # 4) Valid login + /me + /sessions
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "StrongPass!123"},
        )
        assert login.status_code == 200
        tok = login.json()["session_token"]
        headers = {"Authorization": f"Bearer {tok}"}
        me = client.get("/api/v1/auth/me", headers=headers)
        assert me.status_code == 200 and me.json()["email"] == "alice@example.com"

        sessions_list = client.get("/api/v1/auth/sessions", headers=headers).json()["items"]
        assert len(sessions_list) == 2

        # 5) Logout revokes active session immediately
        out = client.post("/api/v1/auth/logout", headers=headers)
        assert out.status_code == 200
        assert client.get("/api/v1/auth/me", headers=headers).status_code == 401

        # 6) Expired session rejected
        tok_exp = _register(client, "exp@example.com").json()["session_token"]
        with session_local() as db:
            row = db.execute(
                select(UserSession).where(UserSession.session_token_hash == sha256_hex(tok_exp))
            ).scalar_one()
            row.expires_at = utc_now() - timedelta(minutes=5)
            db.commit()
        assert (
            client.get(
                "/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_exp}"}
            ).status_code
            == 401
        )

        # 7) Rate limit triggers 429
        for _ in range(settings.login_rate_limit_attempts):
            client.post(
                "/api/v1/auth/login",
                json={"email": "ratelim@example.com", "password": "WrongPassword!"},
            )
        rl = client.post(
            "/api/v1/auth/login",
            json={"email": "ratelim@example.com", "password": "WrongPassword!"},
        )
        assert rl.status_code == 429

        # 8) Audit log contains register/login/logout/denied and NEVER leaks passwords or tokens
        with session_local() as db:
            logs = db.execute(select(AuditLog)).scalars().all()
            actions = {lg.action for lg in logs}
            assert {"auth.register", "auth.login", "auth.logout"}.issubset(actions)
            dump = str([lg.event_metadata for lg in logs])
            assert "StrongPass!123" not in dump
            assert raw_token not in dump
            assert tok not in dump
    finally:
        client.close()
        engine.dispose()


def test_rbac_self_escalation_last_admin_protection_and_audit(tmp_path: Path) -> None:
    client, session_local, _, sim_key, engine = _make_auth_env(tmp_path)
    try:
        # Anonymous access blocked on protected operational and admin endpoints
        assert client.get("/api/v1/dashboard/overview").status_code == 401
        assert client.get("/api/v1/admin/users").status_code == 401
        assert client.post("/api/v1/simulator/sessions/FD001-E001/start").status_code == 401
        assert client.post("/api/v1/alerts/1/resolve").status_code == 401
        # Health endpoints remain public
        assert client.get("/api/v1/health/live").status_code == 200

        # Self-registration with extra role="admin" is ignored (always "user")
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob@example.com",
                "password": "StrongPass!123",
                "display_name": "Bob",
                "role": "admin",
            },
        )
        assert reg.status_code == 201
        bob_id = reg.json()["user"]["id"]
        assert reg.json()["user"]["role"] == "user"
        bob_headers = {"Authorization": f"Bearer {reg.json()['session_token']}"}

        # User allowed on normal read routes
        assert client.get("/api/v1/dashboard/overview", headers=bob_headers).status_code == 200
        assert client.get("/api/v1/machines", headers=bob_headers).status_code == 200
        assert client.get("/api/v1/alerts", headers=bob_headers).status_code == 200

        # User denied on admin, privileged simulator control, and manual alert resolve
        assert client.get("/api/v1/admin/users", headers=bob_headers).status_code == 403
        assert client.get("/api/v1/admin/audit-logs", headers=bob_headers).status_code == 403
        assert (
            client.patch(
                f"/api/v1/admin/users/{bob_id}/role",
                json={"role": "admin"},
                headers=bob_headers,
            ).status_code
            == 403
        )
        assert (
            client.post("/api/v1/simulator/sessions/FD001-E001/start", headers=bob_headers)
        ).status_code == 403
        assert client.post("/api/v1/alerts/1/resolve", headers=bob_headers).status_code == 403

        # Bootstrap single admin account
        with session_local() as db:
            admin, created = bootstrap_admin_user(
                db, email="admin@example.com", password="AdminStrongPassword!99"
            )
            assert created is True and admin.role == "admin"
            admin_id = admin.id

        admin_login = client.post(
            "/api/v1/auth/login",
            json={"email": "admin@example.com", "password": "AdminStrongPassword!99"},
        )
        assert admin_login.status_code == 200
        admin_headers = {"Authorization": f"Bearer {admin_login.json()['session_token']}"}

        # Admin can list users, control simulator, read audit logs
        users_resp = client.get("/api/v1/admin/users", headers=admin_headers)
        assert users_resp.status_code == 200 and users_resp.json()["total"] == 2
        assert (
            client.post(
                "/api/v1/simulator/sessions/FD001-E001/start", headers=admin_headers
            ).status_code
            == 200
        )

        # Last active admin protection (cannot demote or deactivate)
        assert (
            client.patch(
                f"/api/v1/admin/users/{admin_id}/role",
                json={"role": "user"},
                headers=admin_headers,
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{admin_id}/status",
                json={"is_active": False},
                headers=admin_headers,
            ).status_code
            == 409
        )

        # Admin deactivates Bob -> Bob's active session immediately fails & login fails
        deact = client.patch(
            f"/api/v1/admin/users/{bob_id}/status",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert deact.status_code == 200 and deact.json()["is_active"] is False
        assert client.get("/api/v1/auth/me", headers=bob_headers).status_code == 401
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "bob@example.com", "password": "StrongPass!123"},
            ).status_code
            == 401
        )

        # Simulator key isolation (fresh cookie jar — proves key alone is strictly scoped)
        client.cookies.clear()
        sim_headers = {"X-Simulator-API-Key": sim_key}
        bad_sim = {"X-Simulator-API-Key": "wrong-key"}
        assert (
            client.get("/api/v1/simulator/sessions/active", headers=sim_headers).status_code == 200
        )
        assert client.get("/api/v1/simulator/sessions/active", headers=bad_sim).status_code == 401
        # Simulator key CANNOT hit admin or normal user routes!
        assert client.get("/api/v1/admin/users", headers=sim_headers).status_code == 403
        assert client.get("/api/v1/dashboard/overview", headers=sim_headers).status_code == 403
        assert (
            client.post(
                "/api/v1/simulator/sessions/FD001-E001/start", headers=sim_headers
            ).status_code
            == 403
        )
        # Normal user and admin CANNOT ingest sensor readings!
        fake_reading = {
            "machine_code": "FD001-E001",
            "session_id": "missing",
            "cycle": 1,
            "op_setting_1": 0.0,
            "op_setting_2": 0.0,
            "op_setting_3": 100.0,
            "sensors": {f"sensor_{i}": float(i) for i in range(1, 22)},
        }
        assert (
            client.post("/api/v1/sensor-readings", json=fake_reading, headers=bob_headers)
        ).status_code == 401
        assert (
            client.post("/api/v1/sensor-readings", json=fake_reading, headers=admin_headers)
        ).status_code == 401

        # Audit logs record denied & admin actions
        audit_resp = client.get("/api/v1/admin/audit-logs?limit=200", headers=admin_headers).json()
        actions = {row["action"] for row in audit_resp["items"]}
        assert "auth.permission_denied" in actions
        assert "admin.user_status_update" in actions
        assert "admin.user_role_update" in actions
    finally:
        client.close()
        engine.dispose()


def test_google_oauth_pkce_state_nonce_and_account_link_safety(tmp_path: Path) -> None:
    # Missing Google credentials returns clean 503
    client_no_g, _, _, _, eng_no_g = _make_auth_env(tmp_path / "no_google")
    try:
        assert client_no_g.get("/api/v1/auth/google/start").status_code == 503
    finally:
        client_no_g.close()
        eng_no_g.dispose()

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = priv.public_key()
    fake_jwks = _FakeJwksClient(pub)

    redirect_uri = "http://127.0.0.1:8000/api/v1/auth/google/callback"
    client, session_local, settings, _, engine = _make_auth_env(
        tmp_path / "google",
        google_client_id="test-google-client-id.apps.googleusercontent.com",
        google_client_secret="test-google-secret",
        google_redirect_uri=redirect_uri,
    )
    try:
        from urllib.parse import parse_qs, urlparse

        with session_local() as db:
            auth_url, ttl_s = start_google_oauth(db, settings=settings)
            assert ttl_s == settings.oauth_state_ttl_s
            qs = parse_qs(urlparse(auth_url).query)
            state = qs["state"][0]
            nonce = qs["nonce"][0]
            assert qs["code_challenge_method"] == ["S256"]

            def _sign_token(**overrides: Any) -> str:
                claims = {
                    "iss": "https://accounts.google.com",
                    "aud": settings.google_client_id,
                    "sub": "google-sub-12345",
                    "email": "oauth.user@example.com",
                    "email_verified": True,
                    "name": "OAuth User",
                    "nonce": nonce,
                    "exp": int(time.time()) + 300,
                }
                claims.update(overrides)
                return jwt.encode(claims, priv, algorithm="RS256")

            # Valid callback creates OAuth user & opaque session
            user, sess, raw_tok = handle_google_callback(
                db,
                code="valid-code",
                state=state,
                settings=settings,
                token_exchanger=lambda **_kw: {"id_token": _sign_token()},
                jwks_client=fake_jwks,
            )
            assert user.email == "oauth.user@example.com"
            assert user.email_verified is True
            assert user.password_hash is None
            assert len(raw_tok) >= 40 and sess.session_token_hash == sha256_hex(raw_tok)

            # Replayed state rejected!
            from backend.app.core.errors import ConflictError, UnauthorizedError

            with pytest.raises(UnauthorizedError, match="already been used"):
                handle_google_callback(
                    db,
                    code="valid-code",
                    state=state,
                    settings=settings,
                    token_exchanger=lambda **_kw: {"id_token": _sign_token()},
                    jwks_client=fake_jwks,
                )

            # Invalid state rejected
            with pytest.raises(UnauthorizedError, match="Invalid OAuth state"):
                handle_google_callback(
                    db,
                    code="x",
                    state="does-not-exist",
                    settings=settings,
                    token_exchanger=lambda **_kw: {"id_token": _sign_token()},
                    jwks_client=fake_jwks,
                )

            # Expired state rejected
            url2, _ = start_google_oauth(db, settings=settings)
            st2 = parse_qs(urlparse(url2).query)["state"][0]
            st2_row = db.execute(
                select(OAuthState).where(OAuthState.state_hash == sha256_hex(st2))
            ).scalar_one()
            st2_row.expires_at = utc_now() - timedelta(seconds=10)
            db.commit()
            with pytest.raises(UnauthorizedError, match="expired"):
                handle_google_callback(
                    db,
                    code="x",
                    state=st2,
                    settings=settings,
                    token_exchanger=lambda **_kw: {"id_token": _sign_token()},
                    jwks_client=fake_jwks,
                )

            # Wrong issuer, audience, nonce, unverified email ALL rejected
            for bad_claim, match_msg in [
                ({"iss": "https://evil.example.com"}, "issuer"),
                ({"aud": "wrong-audience"}, "identity token"),
                ({"nonce": "wrong-nonce"}, "nonce"),
                ({"email_verified": False}, "verified"),
            ]:
                u_bad, _ = start_google_oauth(db, settings=settings)
                q_bad = parse_qs(urlparse(u_bad).query)
                with pytest.raises(UnauthorizedError, match=match_msg):
                    handle_google_callback(
                        db,
                        code="c",
                        state=q_bad["state"][0],
                        settings=settings,
                        token_exchanger=lambda _bc=bad_claim, _n=q_bad["nonce"][0], **_kw: {
                            "id_token": _sign_token(**{"nonce": _n, **_bc})
                        },
                        jwks_client=fake_jwks,
                    )

            # Unsafe automatic linking against unverified password account is blocked
            _register(client, "victim@example.com")
            u_link, _ = start_google_oauth(db, settings=settings)
            q_link = parse_qs(urlparse(u_link).query)
            with pytest.raises(ConflictError, match="unverified account"):
                handle_google_callback(
                    db,
                    code="c",
                    state=q_link["state"][0],
                    settings=settings,
                    token_exchanger=lambda _n=q_link["nonce"][0], **_kw: {
                        "id_token": _sign_token(
                            sub="google-victim-sub",
                            email="victim@example.com",
                            nonce=_n,
                        )
                    },
                    jwks_client=fake_jwks,
                )

        # Verify metadata sanitizer redacts secrets recursively
        cleaned = sanitize_metadata({"password": "abc", "nested": {"api_key": "xyz", "ok": "keep"}})
        assert cleaned == {
            "password": "[REDACTED]",
            "nested": {"api_key": "[REDACTED]", "ok": "keep"},
        }
    finally:
        client.close()
        engine.dispose()
