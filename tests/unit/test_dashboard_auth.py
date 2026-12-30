"""Phase E3 tests: Login, Registration, Bearer session lifecycle, OAuth UI, and RBAC nav."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.config import get_dashboard_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _enable_dashboard_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    monkeypatch.setenv("DASHBOARD_PUBLIC_DEMO_MODE", "false")
    get_dashboard_settings.cache_clear()
    yield
    get_dashboard_settings.cache_clear()


def _base_mock_client(*, role: str = "user", google_configured: bool = False) -> MagicMock:
    client = MagicMock(spec=DashboardApiClient)
    client.base_url = "http://backend:8000"
    user_obj = {
        "id": 7 if role == "admin" else 2,
        "email": f"{role}@example.com",
        "display_name": "Admin User" if role == "admin" else "Standard Operator",
        "role": role,
        "is_active": True,
        "email_verified": False,
    }
    client.login.return_value = {"session_token": "tok-opaque-123456", "user": user_obj}
    client.register.return_value = {"session_token": "tok-reg-123456", "user": user_obj}
    client.logout.return_value = {"status": "logged_out"}
    client.get_me.return_value = user_obj
    if google_configured:
        client.get_google_oauth_start.return_value = {
            "authorization_url": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"
        }
    else:
        client.get_google_oauth_start.side_effect = ApiClientError(
            "Google OAuth is not configured on this server.",
            code="google_oauth_not_configured",
            status_code=503,
        )
    client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    client.get_overview.return_value = {
        "total_machines": 100,
        "idle_no_data": 100,
        "healthy": 0,
        "warning": 0,
        "critical": 0,
        "anomaly_flagged": 0,
        "active_alerts": 0,
        "critical_alerts": 0,
        "machines_with_predictions": 0,
        "avg_predicted_rul": None,
    }
    client.get_machines.return_value = {"items": [], "total": 0}
    client.get_alerts.return_value = {"items": [], "total": 0}
    client.get_alerts_config.return_value = {"disclaimer": "heuristic"}
    client.get_simulator_sessions.return_value = {"items": []}
    return client


def test_api_client_attaches_bearer_token_and_clears_on_logout() -> None:
    session = MagicMock(spec=requests.Session)
    session.cookies = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.content = b"{}"
    resp.headers = {}
    resp.json.return_value = {"id": 1}
    session.request.return_value = resp

    client = DashboardApiClient("http://api.local", session=session)
    client.set_auth_token("opaque-tok-xyz")
    client.get_me()
    _, kwargs = session.request.call_args
    assert kwargs["headers"]["Authorization"] == "Bearer opaque-tok-xyz"

    client.clear_auth_token()
    session.cookies.clear.assert_called_once()
    client.get_health_ready()
    _, kwargs2 = session.request.call_args
    assert "Authorization" not in kwargs2["headers"]


def test_login_screen_renders_and_handles_invalid_login_and_oauth_disabled() -> None:
    mock_client = _base_mock_client(google_configured=False)
    mock_client.login.side_effect = ApiClientError(
        "Invalid email or password.", code="invalid_credentials", status_code=401
    )

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception
    assert any("PdM Command Center" in m.value for m in at.markdown)
    # Google button disabled when unconfigured
    google_btn = next(b for b in at.button if b.label == "Continue with Google")
    assert google_btn.disabled is True

    # Invalid login shows generic error and never leaks password into session_state
    at.text_input[0].input("op@example.com")
    at.text_input[1].input("WrongPass!999")
    [b for b in at.button if b.label == "Sign In"][-1].click().run()
    assert not at.exception
    assert any("Invalid email or password." in e.value for e in at.error)
    assert "WrongPass!999" not in str(dict(at.session_state._state.filtered_state))


def test_login_success_persists_across_rerun_and_logout_requires_backend_ok() -> None:
    mock_client = _base_mock_client(role="user", google_configured=True)
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception

    # Submit valid login
    at.text_input[0].input("user@example.com")
    at.text_input[1].input("StrongPass!123")
    [b for b in at.button if b.label == "Sign In"][-1].click().run()
    assert not at.exception
    assert at.session_state["pdm_auth_token"] == "tok-opaque-123456"
    assert at.session_state["pdm_auth_user"]["role"] == "user"
    # Password never retained in session state!
    assert "StrongPass!123" not in str(dict(at.session_state._state.filtered_state))

    # Ordinary rerun keeps authenticated state
    at.run()
    assert not at.exception
    assert at.session_state["pdm_auth_token"] == "tok-opaque-123456"
    assert mock_client.get_me.call_count >= 1

    # Failed logout (500) does NOT falsely sign out locally
    mock_client.logout.side_effect = ApiClientError("boom", code="server_error", status_code=500)
    next(b for b in at.button if b.label == "Log Out").click().run()
    assert at.session_state["pdm_auth_token"] == "tok-opaque-123456"
    assert any("Logout failed" in e.value for e in at.error)

    # Confirmed logout (200) clears local state cleanly
    mock_client.logout.side_effect = None
    next(b for b in at.button if b.label == "Log Out").click().run()
    assert not at.exception
    assert "pdm_auth_token" not in at.session_state


def test_expired_session_redirects_to_login_with_notice() -> None:
    mock_client = _base_mock_client(role="user")
    mock_client.get_me.side_effect = ApiClientError(
        "Session has expired.", code="session_expired", status_code=401
    )
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.session_state["pdm_auth_token"] = "stale-expired-token"
    at.session_state["pdm_auth_user"] = {"id": 2, "email": "u@example.com", "role": "user"}
    at.run()
    assert not at.exception
    assert "pdm_auth_token" not in at.session_state
    assert any("expired or was revoked" in i.value for i in at.info)


def test_registration_client_validation_and_success() -> None:
    mock_client = _base_mock_client(role="user")
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.session_state["pdm_auth_view"] = "register"
    at.run()
    assert not at.exception

    # Mismatched passwords caught before calling backend
    at.text_input[0].input("Jane Operator")
    at.text_input[1].input("jane@example.com")
    at.text_input[2].input("StrongPass!123")
    at.text_input[3].input("DifferentPass!9")
    [b for b in at.button if b.label == "Create Account"][-1].click().run()
    assert any("do not match" in e.value for e in at.error)
    mock_client.register.assert_not_called()

    # Valid registration succeeds
    at.text_input[0].input("Jane Operator")
    at.text_input[1].input("jane@example.com")
    at.text_input[2].input("StrongPass!123")
    at.text_input[3].input("StrongPass!123")
    [b for b in at.button if b.label == "Create Account"][-1].click().run()
    assert not at.exception
    mock_client.register.assert_called_once()
    assert at.session_state["pdm_auth_token"] == "tok-reg-123456"


def test_rbac_user_blocked_from_simulation_control_and_admin_allowed() -> None:
    # Normal user hitting Simulation Control directly gets 403 banner (no controls shown)
    mock_user = _base_mock_client(role="user")
    at_u = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/4_Simulation_Control.py"), default_timeout=15
    )
    at_u.session_state["api_client"] = mock_user
    at_u.session_state["pdm_auth_token"] = "u-tok"
    at_u.session_state["pdm_auth_user"] = {"id": 2, "email": "u@example.com", "role": "user"}
    at_u.run()
    assert not at_u.exception
    assert any("403" in e.value for e in at_u.error)

    # Admin sees Simulation Control cleanly
    mock_admin = _base_mock_client(role="admin")
    mock_admin.get_simulator_sessions.return_value = {
        "items": [
            {
                "id": "s1",
                "machine_code": "FD001-E001",
                "run_number": 1,
                "status": "idle",
                "current_cycle": 0,
                "max_available_cycle": 31,
                "interval_ms": 1000,
                "last_tick_at": None,
            }
        ]
    }
    at_a = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/4_Simulation_Control.py"), default_timeout=15
    )
    at_a.session_state["api_client"] = mock_admin
    at_a.session_state["pdm_auth_token"] = "a-tok"
    at_a.session_state["pdm_auth_user"] = {"id": 1, "email": "a@example.com", "role": "admin"}
    at_a.run()
    assert not at_a.exception
    assert any(b.label == "Start Selected" for b in at_a.button)

    # Alerts Center hides Resolve Alert for user when auth enabled
    mock_user.get_machines.return_value = {"items": [{"id": 1, "machine_code": "FD001-E001"}]}
    mock_user.get_alerts.return_value = {
        "items": [
            {
                "id": 10,
                "machine_id": 1,
                "alert_type": "rul_warning",
                "severity": "warning",
                "status": "active",
                "title": "Warn",
                "description": "Desc",
                "operating_cycle": 2,
                "rule_snapshot": {},
                "is_acknowledged": False,
                "created_at": "2026-12-28T12:00:00+00:00",
            }
        ],
        "total": 1,
    }
    at_al = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/3_Alerts_Center.py"), default_timeout=15
    )
    at_al.session_state["api_client"] = mock_user
    at_al.session_state["pdm_auth_token"] = "u-tok"
    at_al.session_state["pdm_auth_user"] = {"id": 2, "email": "u@example.com", "role": "user"}
    at_al.run()
    assert not at_al.exception
    assert any(b.label == "Acknowledge" for b in at_al.button)
    assert not any(b.label == "Resolve Alert" for b in at_al.button)
