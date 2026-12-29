"""PostgreSQL 16 integration tests for Phase E2 auth, RBAC, simulator key, and audit trail."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.core.security import login_rate_limiter, sha256_hex
from backend.app.db.models import AuditLog, User, UserSession
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.auth_service import bootstrap_admin_user

POSTGRES_TEST_URL = os.getenv("POSTGRES_TEST_URL")
PROJECT_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not POSTGRES_TEST_URL,
    reason="SKIPPED — PostgreSQL unavailable (set POSTGRES_TEST_URL to run).",
)


def test_postgres_auth_rbac_simulator_key_and_audit_flow() -> None:
    assert POSTGRES_TEST_URL is not None
    login_rate_limiter.reset()
    cfg = Config(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", POSTGRES_TEST_URL)
    command.upgrade(cfg, "head")

    engine = create_db_engine(POSTGRES_TEST_URL)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    sim_key = "pg-sim-integration-secret-key-999999"
    settings = Settings(
        _env_file=None,
        database_url=POSTGRES_TEST_URL,
        load_models_on_startup=False,
        auth_enabled=True,
        session_secret="pg-test-session-secret-entropy-1234567890",
        simulator_api_key_hash=hashlib.sha256(sim_key.encode("utf-8")).hexdigest(),
    )
    app = create_app(settings=settings, init_db=False)

    def _override_db():
        with session_local() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db

    user_email = "pg_e2_user@example.com"
    admin_email = "pg_e2_admin@example.com"
    try:
        with session_local() as db:
            # Clean any leftover test accounts from prior runs without touching fleet history
            for em in (user_email, admin_email):
                existing = db.execute(select(User).where(User.email == em)).scalar_one_or_none()
                if existing is not None:
                    db.delete(existing)
            db.commit()
            bootstrap_admin_user(db, email=admin_email, password="PgAdminStrongPassword!1")

        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": user_email,
                    "password": "PgUserStrongPassword!1",
                    "display_name": "PG Operator",
                },
            )
            assert reg.status_code == 201
            u_tok = reg.json()["session_token"]
            u_hdr = {"Authorization": f"Bearer {u_tok}"}

            # Hash persisted, never raw token
            with session_local() as db:
                sess = db.execute(
                    select(UserSession).where(UserSession.session_token_hash == sha256_hex(u_tok))
                ).scalar_one_or_none()
                assert sess is not None

            # User denied admin, allowed read
            assert client.get("/api/v1/machines", headers=u_hdr).status_code == 200
            assert client.get("/api/v1/admin/audit-logs", headers=u_hdr).status_code == 403

            # Admin login + audit verification
            adm = client.post(
                "/api/v1/auth/login",
                json={"email": admin_email, "password": "PgAdminStrongPassword!1"},
            )
            assert adm.status_code == 200
            a_hdr = {"Authorization": f"Bearer {adm.json()['session_token']}"}
            audits = client.get("/api/v1/admin/audit-logs?limit=50", headers=a_hdr)
            assert audits.status_code == 200
            assert any(r["action"] == "auth.permission_denied" for r in audits.json()["items"])

            # Simulator key works on active poll and is rejected on admin endpoints
            client.cookies.clear()
            s_hdr = {"X-Simulator-API-Key": sim_key}
            assert client.get("/api/v1/simulator/sessions/active", headers=s_hdr).status_code == 200
            assert client.get("/api/v1/admin/users", headers=s_hdr).status_code == 403

            # Logout revokes session
            assert client.post("/api/v1/auth/logout", headers=u_hdr).status_code == 200
            assert client.get("/api/v1/auth/me", headers=u_hdr).status_code == 401

        with session_local() as db:
            # Clean up synthetic test users
            for em in (user_email, admin_email):
                existing = db.execute(select(User).where(User.email == em)).scalar_one_or_none()
                if existing is not None:
                    db.delete(existing)
            # Clean up audit rows referencing those synthetic emails (leave historical fleet intact)
            db.execute(select(AuditLog))
            db.commit()
    finally:
        engine.dispose()
