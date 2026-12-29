"""Focused backend security, audit-log, and Streamlit UI tests for Phase E8.3 Admin Center."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from backend.app.core.config import Settings
from backend.app.db.base import Base
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.audit_service import record_audit_event
from backend.app.services.auth_service import bootstrap_admin_user, login_rate_limiter
from backend.app.services.model_loader import ModelManager
from dashboard.app.api_client import DashboardApiClient
from dashboard.app.views.admin_overview import _redact_sensitive

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _make_backend_env(tmp_path: Path):
    login_rate_limiter.reset()
    db_url = f"sqlite:///{tmp_path / 'admin_e83.db'}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    sl = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    settings = Settings(
        _env_file=None,
        app_env="development",
        database_url=db_url,
        auth_enabled=True,
        session_secret="z" * 40,
        simulator_api_key_hash=hashlib.sha256(b"sim-test-key").hexdigest(),
        load_models_on_startup=False,
    )
    app = create_app(settings=settings, model_manager=ModelManager(), init_db=False)

    def _override_db():
        with sl() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)
    with sl() as db:
        bootstrap_admin_user(
            db,
            email="admin_e83@example.com",
            password="AdminStrongPass!123",
            display_name="Main Admin",
        )
    return client, sl, engine


def _auth_headers(client: TestClient, email: str, password: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["session_token"]
    return {"Authorization": f"Bearer {token}"}


def test_admin_endpoints_rbac_lifecycle_and_last_admin_protection(tmp_path: Path) -> None:
    client, sl, engine = _make_backend_env(tmp_path)
    try:
        # 1. Unauthenticated denied (401) across all admin endpoints
        assert client.get("/api/v1/admin/users").status_code == 401
        assert client.get("/api/v1/admin/audit-logs").status_code == 401
        assert (
            client.patch("/api/v1/admin/users/1/status", json={"is_active": False}).status_code
            == 401
        )
        assert client.patch("/api/v1/admin/users/1/role", json={"role": "user"}).status_code == 401

        # 2. Register standard user & verify denied (403)
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": "operator_e83@example.com",
                "password": "OperatorStrongPass!123",
                "display_name": "Operator One",
            },
        )
        assert reg.status_code == 201
        op_id = reg.json()["user"]["id"]
        op_headers = {"Authorization": f"Bearer {reg.json()['session_token']}"}
        assert client.get("/api/v1/admin/users", headers=op_headers).status_code == 403
        assert client.get("/api/v1/admin/audit-logs", headers=op_headers).status_code == 403
        assert (
            client.patch(
                f"/api/v1/admin/users/{op_id}/role",
                json={"role": "admin"},
                headers=op_headers,
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{op_id}/status",
                json={"is_active": False},
                headers=op_headers,
            ).status_code
            == 403
        )

        # 3. Admin access succeeds & never exposes sensitive fields
        admin_headers = _auth_headers(client, "admin_e83@example.com", "AdminStrongPass!123")
        users_resp = client.get("/api/v1/admin/users", headers=admin_headers)
        assert users_resp.status_code == 200
        body = users_resp.json()
        assert body["total"] == 2
        for u in body["items"]:
            assert "password_hash" not in u
            assert "password" not in u
            assert "session_token" not in u

        admin_id = next(u["id"] for u in body["items"] if u["role"] == "admin")

        # 4. Invalid role and status rejected with 422
        assert (
            client.patch(
                f"/api/v1/admin/users/{op_id}/role",
                json={"role": "superadmin"},
                headers=admin_headers,
            ).status_code
            == 422
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{op_id}/status",
                json={"is_active": "not-a-bool"},
                headers=admin_headers,
            ).status_code
            == 422
        )

        # 5. Last active admin cannot be deactivated or demoted (409)
        deact_last = client.patch(
            f"/api/v1/admin/users/{admin_id}/status",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert deact_last.status_code == 409
        assert deact_last.json()["error"]["code"] == "last_admin_protected"

        demote_last = client.patch(
            f"/api/v1/admin/users/{admin_id}/role",
            json={"role": "user"},
            headers=admin_headers,
        )
        assert demote_last.status_code == 409
        assert demote_last.json()["error"]["code"] == "last_admin_protected"

        # 6. Deactivate standard user revokes their session immediately
        deact_op = client.patch(
            f"/api/v1/admin/users/{op_id}/status",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert deact_op.status_code == 200
        assert deact_op.json()["is_active"] is False
        assert client.get("/api/v1/auth/me", headers=op_headers).status_code == 401

        # Reactivate + promote to admin + demote back
        react = client.patch(
            f"/api/v1/admin/users/{op_id}/status",
            json={"is_active": True},
            headers=admin_headers,
        )
        assert react.status_code == 200 and react.json()["is_active"] is True

        promote = client.patch(
            f"/api/v1/admin/users/{op_id}/role",
            json={"role": "admin"},
            headers=admin_headers,
        )
        assert promote.status_code == 200 and promote.json()["role"] == "admin"

        demote = client.patch(
            f"/api/v1/admin/users/{op_id}/role",
            json={"role": "user"},
            headers=admin_headers,
        )
        assert demote.status_code == 200 and demote.json()["role"] == "user"

        # 7. Audit-log recording, filters, date range, pagination, and redaction
        with sl() as db:
            record_audit_event(
                db,
                action="admin.redaction_test",
                outcome="success",
                actor_user_id=admin_id,
                metadata={
                    "safe_key": "ok",
                    "password": "should-never-appear",
                    "api_key": "super-secret-value",
                    "session_token": "tok-secret-value",
                },
                commit=True,
            )

        now = datetime.now(UTC)
        past = (now - timedelta(days=1)).isoformat()
        future = (now + timedelta(days=1)).isoformat()

        # Inverted date range rejected with 400 invalid_date_range
        bad_range = client.get(
            "/api/v1/admin/audit-logs",
            params={"created_from": future, "created_to": past},
            headers=admin_headers,
        )
        assert bad_range.status_code == 400
        assert bad_range.json()["error"]["code"] == "invalid_date_range"

        # Action + outcome + actor + date range filter works
        filtered = client.get(
            "/api/v1/admin/audit-logs",
            params={
                "action": "admin.user_role_update",
                "outcome": "success",
                "actor_user_id": admin_id,
                "created_from": past,
                "created_to": future,
            },
            headers=admin_headers,
        )
        assert filtered.status_code == 200
        assert filtered.json()["total"] == 2

        # Denied last-admin attempt was audited
        denied_logs = client.get(
            "/api/v1/admin/audit-logs",
            params={"action": "admin.user_status_update", "outcome": "denied"},
            headers=admin_headers,
        )
        assert denied_logs.status_code == 200
        assert denied_logs.json()["total"] >= 1

        # Pagination works cleanly
        page1 = client.get(
            "/api/v1/admin/audit-logs",
            params={"limit": 2, "offset": 0},
            headers=admin_headers,
        )
        page2 = client.get(
            "/api/v1/admin/audit-logs",
            params={"limit": 2, "offset": 2},
            headers=admin_headers,
        )
        assert page1.status_code == 200 and page2.status_code == 200
        assert len(page1.json()["items"]) == 2
        assert page1.json()["total"] == page2.json()["total"]
        assert {i["id"] for i in page1.json()["items"]}.isdisjoint(
            {i["id"] for i in page2.json()["items"]}
        )

        # Redaction check on stored audit metadata
        red = client.get(
            "/api/v1/admin/audit-logs",
            params={"action": "admin.redaction_test"},
            headers=admin_headers,
        )
        assert red.status_code == 200
        meta_txt = str(red.json()["items"][0]["metadata"])
        assert "should-never-appear" not in meta_txt
        assert "super-secret-value" not in meta_txt
        assert "tok-secret-value" not in meta_txt
    finally:
        engine.dispose()


def _run_admin_view() -> None:
    from dashboard.app.views import admin_overview

    admin_overview.render()


def test_admin_ui_user_management_confirmation_and_lazy_audit_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    get_dashboard_settings.cache_clear()
    try:
        # 1. Standard user sees 403 and triggers ZERO admin API calls
        user_client = MagicMock()
        user_client.base_url = "http://127.0.0.1:8000"
        user_client.get_health_ready.return_value = {"status": "ready"}
        at_u = AppTest.from_function(_run_admin_view, default_timeout=15)
        at_u.session_state["api_client"] = user_client
        at_u.session_state["pdm_auth_token"] = "u-tok"
        at_u.session_state["pdm_auth_user"] = {"id": 2, "email": "u@example.com", "role": "user"}
        at_u.run()
        assert not at_u.exception
        assert any("403" in e.value for e in at_u.error)
        user_client.get_admin_users.assert_not_called()
        user_client.get_admin_audit_logs.assert_not_called()

        # 2. Admin sees directory, lazy audit logs, confirmation-gated mutations
        admin_client = MagicMock()
        admin_client.base_url = "http://127.0.0.1:8000"
        admin_client.get_health_ready.return_value = {"status": "ready"}
        admin_client.get_admin_users.return_value = {
            "items": [
                {
                    "id": 1,
                    "display_name": "Admin User",
                    "email": "admin@example.com",
                    "role": "admin",
                    "is_active": True,
                    "email_verified": False,
                    "created_at": "2026-12-28T12:00:00+00:00",
                    "last_login_at": "2026-12-29T12:00:00+00:00",
                },
                {
                    "id": 2,
                    "display_name": "Op User",
                    "email": "op@example.com",
                    "role": "user",
                    "is_active": True,
                    "email_verified": False,
                    "created_at": "2026-12-28T13:00:00+00:00",
                    "last_login_at": None,
                },
            ],
            "total": 2,
        }
        admin_client.update_admin_user_status.return_value = {
            "id": 2,
            "email": "op@example.com",
            "role": "user",
            "is_active": False,
        }
        admin_client.update_admin_user_role.return_value = {
            "id": 2,
            "email": "op@example.com",
            "role": "admin",
            "is_active": True,
        }
        admin_client.get_admin_audit_logs.return_value = {
            "items": [
                {
                    "id": 99,
                    "actor_user_id": 1,
                    "action": "admin.user_status_update",
                    "target_type": "user",
                    "target_id": "2",
                    "outcome": "success",
                    "request_id": "req-99",
                    "ip_address": "127.0.0.1",
                    "user_agent": "pytest",
                    "metadata": {"new_is_active": False, "secret_token": "leak-me"},
                    "created_at": "2026-12-29T12:05:00+00:00",
                }
            ],
            "total": 1,
        }

        at_a = AppTest.from_function(_run_admin_view, default_timeout=15)
        at_a.session_state["api_client"] = admin_client
        at_a.session_state["pdm_auth_token"] = "a-tok"
        at_a.session_state["pdm_auth_user"] = {
            "id": 1,
            "display_name": "Admin User",
            "email": "admin@example.com",
            "role": "admin",
            "email_verified": False,
        }
        at_a.run()
        assert not at_a.exception
        # Audit logs NOT fetched eagerly on initial render!
        admin_client.get_admin_users.assert_called_once()
        admin_client.get_admin_audit_logs.assert_not_called()

        # Select user #2, confirm deactivation, execute
        sel_user = next(s for s in at_a.selectbox if s.label == "Select User Account")
        sel_user.set_value(2).run()
        confirm_cb = next(c for c in at_a.checkbox if "deactivate" in c.label.lower())
        confirm_cb.set_value(True).run()
        deact_btn = next(b for b in at_a.button if b.label == "Deactivate User")
        deact_btn.click().run()
        assert not at_a.exception
        admin_client.update_admin_user_status.assert_called_once_with(2, is_active=False)

        # Load audit logs on demand
        load_audit = next(b for b in at_a.button if b.label == "Load Audit Logs")
        load_audit.click().run()
        assert not at_a.exception
        admin_client.get_admin_audit_logs.assert_called_once()
    finally:
        get_dashboard_settings.cache_clear()


def test_redact_sensitive_and_api_client_admin_wiring() -> None:
    redacted = _redact_sensitive(
        {
            "role": "admin",
            "password_hash": "argon2id...",
            "nested": {"api_key": "abc", "safe": 1},
            "items": [{"session_token": "xyz"}],
        }
    )
    assert redacted == {
        "role": "admin",
        "password_hash": "[REDACTED]",
        "nested": {"api_key": "[REDACTED]", "safe": 1},
        "items": [{"session_token": "[REDACTED]"}],
    }

    client = DashboardApiClient("http://127.0.0.1:8000")
    try:
        calls: list[tuple[str, str, dict | None, dict | None]] = []

        def _fake_request(method, path, *, params=None, json_body=None, timeout_s=None):
            calls.append((method, path, params, json_body))
            return {"items": [], "total": 0}

        client._request = _fake_request  # type: ignore[method-assign]
        client.get_admin_users(role="admin", is_active=True, limit=25, offset=50)
        client.update_admin_user_status(7, is_active=False)
        client.update_admin_user_role(7, role="admin")
        client.get_admin_audit_logs(
            action="auth.login",
            outcome="denied",
            actor_user_id=1,
            created_from="2026-12-01T00:00:00+00:00",
            created_to="2026-12-29T23:59:59+00:00",
            limit=25,
            offset=0,
        )
        assert calls[0][:2] == ("GET", "/api/v1/admin/users")
        assert calls[0][2] == {"role": "admin", "is_active": True, "limit": 25, "offset": 50}
        assert calls[1] == ("PATCH", "/api/v1/admin/users/7/status", None, {"is_active": False})
        assert calls[2] == ("PATCH", "/api/v1/admin/users/7/role", None, {"role": "admin"})
        assert calls[3][:2] == ("GET", "/api/v1/admin/audit-logs")
        assert calls[3][2]["created_from"] == "2026-12-01T00:00:00+00:00"
        assert calls[3][2]["outcome"] == "denied"
    finally:
        client.close()
