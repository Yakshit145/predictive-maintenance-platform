"""Unit & AppTest suite for Phase E5.5 AI Maintenance Assistant Dashboard UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.components.assistant_ui import (
    ASSISTANT_CONVERSATION_ID_KEY,
    ASSISTANT_MACHINE_KEY,
    ASSISTANT_MESSAGES_KEY,
    ASSISTANT_PENDING_QUESTION_KEY,
    ASSISTANT_RESET_CONFIRM_KEY,
    ASSISTANT_SESSION_KEY,
    ASSISTANT_STATUS_CACHE_KEY,
    classify_evidence_source,
    clear_assistant_state,
    sanitize_evidence_data,
    scrub_display_text,
    status_badge_meta,
)
from dashboard.app.config import get_dashboard_settings
from dashboard.app.design_system.theme import build_theme_css
from dashboard.app.design_system.tokens import DARK_TOKENS, LIGHT_TOKENS

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _render_assistant_view() -> None:
    from dashboard.app.views import ai_assistant

    ai_assistant.render()


def _mock_resp(status_code: int, payload: dict[str, Any], req_id: str = "req-asst") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = b"{}"
    resp.text = str(payload)
    resp.headers = {"X-Request-ID": req_id}
    resp.json.return_value = payload
    return resp


def _make_mock_client(
    *,
    role: str = "user",
    enabled: bool = True,
    configured: bool = True,
    provider: str = "openai_compatible",
    model: str | None = "test-model",
) -> MagicMock:
    client = MagicMock(spec=DashboardApiClient)
    client.base_url = "http://backend:8000"
    user_obj = {
        "id": 1 if role == "admin" else 2,
        "email": f"{role}@example.com",
        "display_name": "Admin Op" if role == "admin" else "Standard Op",
        "role": role,
        "is_active": True,
        "email_verified": False,
    }
    client.get_me.return_value = user_obj
    client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    client.get_overview.return_value = {
        "total_machines": 2,
        "idle_no_data": 0,
        "healthy": 1,
        "warning": 0,
        "critical": 1,
        "anomaly_flagged": 1,
        "active_alerts": 1,
        "critical_alerts": 1,
        "machines_with_predictions": 2,
        "avg_predicted_rul": 45.0,
    }
    client.get_machines.return_value = {
        "items": [
            {
                "id": 1,
                "machine_code": "FD001-E001",
                "subset": "FD001",
                "source_engine_id": 1,
                "max_available_cycle": 31,
                "latest_state": {
                    "health_status": "critical",
                    "session_status": "running",
                    "current_cycle": 20,
                    "latest_predicted_rul": 15.0,
                    "latest_anomaly_flag": True,
                    "latest_anomaly_score": 0.08,
                    "active_alert_count": 1,
                },
            },
            {
                "id": 2,
                "machine_code": "FD001-E002",
                "subset": "FD001",
                "source_engine_id": 2,
                "max_available_cycle": 49,
                "latest_state": {
                    "health_status": "healthy",
                    "session_status": "running",
                    "current_cycle": 10,
                    "latest_predicted_rul": 75.0,
                    "latest_anomaly_flag": False,
                    "latest_anomaly_score": -0.02,
                    "active_alert_count": 0,
                },
            },
        ],
        "total": 2,
    }
    client.get_alerts.return_value = {"items": [], "total": 0}
    client.get_machine_sessions.return_value = {
        "items": [
            {
                "id": "sess-e001-run2",
                "machine_code": "FD001-E001",
                "run_number": 2,
                "status": "running",
                "current_cycle": 20,
                "max_available_cycle": 31,
            },
            {
                "id": "sess-e001-run1",
                "machine_code": "FD001-E001",
                "run_number": 1,
                "status": "superseded",
                "current_cycle": 12,
                "max_available_cycle": 31,
            },
        ]
    }
    client.get_assistant_status.return_value = {
        "enabled": enabled,
        "provider": provider,
        "configured": configured,
        "model": model if configured else None,
        "max_question_chars": 2000,
        "max_conversation_turns": 8,
        "conversation_ttl_s": 3600,
        "rate_limit_per_min": 20,
    }
    client.assistant_chat.return_value = {
        "conversation_id": "conv1234567890abcdef1234567890ab",
        "status": "success",
        "answer": "FD001-E001 predicted RUL estimate is 15.0 cycles [E1] based on docs [E2].",
        "provider": provider,
        "model": model,
        "evidence": [
            {
                "evidence_id": "E1",
                "tool_name": "get_machine_status",
                "summary": "Latest machine state",
                "data": {"machine_code": "FD001-E001", "latest_predicted_rul": 15.0},
                "untrusted_reference": False,
            },
            {
                "evidence_id": "E2",
                "tool_name": "search_docs",
                "summary": "Docs reference",
                "data": {"excerpt": "FD001 uses discrete operating cycles."},
                "untrusted_reference": True,
            },
        ],
        "limitations": ["Estimates are not guaranteed failure times."],
        "error_code": None,
        "active_machine_code": "FD001-E001",
        "context_expired_or_missing": False,
    }
    client.reset_assistant_conversation.return_value = {
        "conversation_id": "conv1234567890abcdef1234567890ab",
        "cleared": True,
    }
    client.get_google_oauth_start.side_effect = ApiClientError(
        "Disabled", code="google_oauth_not_configured", status_code=503
    )
    return client


def _new_app(mock_client: MagicMock, *, theme: str = "dark") -> AppTest:
    at = AppTest.from_function(_render_assistant_view, default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.session_state["pdm_auth_token"] = "tok-secret-never-render-99999"
    at.session_state["pdm_auth_user"] = mock_client.get_me.return_value
    at.session_state["pdm_theme_mode"] = theme
    return at


def test_api_client_assistant_paths_payloads_bearer_and_timeout_override() -> None:
    session = MagicMock(spec=requests.Session)
    session.request.return_value = _mock_resp(200, {"enabled": False})
    client = DashboardApiClient(
        "http://api.local",
        timeout_s=10.0,
        assistant_timeout_s=42.0,
        session=session,
    )
    client.set_auth_token("tok-bearer-abc")

    # Status uses standard 10s timeout
    client.get_assistant_status()
    _, kw_status = session.request.call_args
    assert kw_status["method"] == "GET"
    assert kw_status["url"] == "http://api.local/api/v1/assistant/status"
    assert kw_status["headers"]["Authorization"] == "Bearer tok-bearer-abc"
    assert kw_status["timeout"] == 10.0

    # Chat uses assistant-specific 42s timeout & omits None keys
    client.assistant_chat("Why is it Critical?", machine_code="FD001-E001")
    _, kw_chat = session.request.call_args
    assert kw_chat["method"] == "POST"
    assert kw_chat["url"] == "http://api.local/api/v1/assistant/chat"
    assert kw_chat["json"] == {"question": "Why is it Critical?", "machine_code": "FD001-E001"}
    assert kw_chat["timeout"] == 42.0

    # Chat with conversation_id & session_id passes all fields
    client.assistant_chat(
        "Follow up?",
        conversation_id="conv-12345678",
        machine_code="FD001-E001",
        session_id="sess-2",
    )
    _, kw_chat2 = session.request.call_args
    assert kw_chat2["json"] == {
        "question": "Follow up?",
        "conversation_id": "conv-12345678",
        "machine_code": "FD001-E001",
        "session_id": "sess-2",
    }

    # Reset uses standard 10s timeout and URL-encodes conversation ID
    client.reset_assistant_conversation("conv/bad id")
    _, kw_rst = session.request.call_args
    assert kw_rst["method"] == "POST"
    assert kw_rst["url"] == "http://api.local/api/v1/assistant/conversations/conv%2Fbad%20id/reset"
    assert kw_rst["timeout"] == 10.0

    # Default config timeout validation
    get_dashboard_settings.cache_clear()
    settings = get_dashboard_settings()
    assert 5.0 <= settings.dashboard_assistant_timeout_s <= 180.0


def test_user_and_admin_navigation_and_unauthenticated_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    monkeypatch.setenv("DASHBOARD_PUBLIC_DEMO_MODE", "false")
    get_dashboard_settings.cache_clear()
    try:
        # Unauthenticated user hits login screen; zero assistant API calls
        anon_client = _make_mock_client(role="user")
        at_anon = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
        at_anon.session_state["api_client"] = anon_client
        at_anon.run()
        assert not at_anon.exception
        assert anon_client.get_assistant_status.call_count == 0
        assert any("PdM Command Center" in m.value for m in at_anon.markdown)

        # Authenticated user & admin both see AI Maintenance Assistant in Home.py shell
        for role in ("user", "admin"):
            c = _make_mock_client(role=role)
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
            at.session_state["api_client"] = c
            at.session_state["pdm_auth_token"] = f"{role}-tok"
            at.session_state["pdm_auth_user"] = c.get_me.return_value
            at.run()
            assert not at.exception
            assert "_ai_assistant_page" in at.session_state

        home_src = (PROJECT_ROOT / "dashboard/app/Home.py").read_text(encoding="utf-8")
        assert '"INTELLIGENCE"' in home_src
        assert "AI Maintenance Assistant" in home_src
        assert "ai_assistant_page" in home_src
        # Confirm optional wrapper was NOT created and Fleet Overview has no quick link
        assert not (PROJECT_ROOT / "dashboard/app/pages/7_AI_Assistant.py").exists()
        fleet_src = (PROJECT_ROOT / "dashboard/app/views/fleet_overview.py").read_text("utf-8")
        assert "navigate_to_assistant" not in fleet_src
    finally:
        get_dashboard_settings.cache_clear()


def test_auth_logout_and_account_switch_clear_assistant_state() -> None:
    from dashboard.app import auth_state

    at = AppTest.from_function(lambda: None, default_timeout=15)
    at.run()
    # Unit-verify clear_assistant_state & auth_state wiring via mocked streamlit session_state
    fake_state: dict[str, Any] = {
        ASSISTANT_CONVERSATION_ID_KEY: "conv-a",
        ASSISTANT_MESSAGES_KEY: [{"role": "user", "content": "secret chat"}],
        ASSISTANT_MACHINE_KEY: "FD001-E001",
        ASSISTANT_SESSION_KEY: "sess-a",
        ASSISTANT_PENDING_QUESTION_KEY: "pending q",
        ASSISTANT_RESET_CONFIRM_KEY: True,
        "_ttl_cache": {
            ASSISTANT_STATUS_CACHE_KEY: (0.0, {"enabled": True}),
            "assistant_sessions:FD001-E001": (0.0, {"items": []}),
            "fleet_overview": (0.0, {"total_machines": 1}),
        },
        "pdm_auth_token": "tok-a",
        "pdm_auth_user": {"id": 1, "role": "user"},
    }
    mock_client = MagicMock(spec=DashboardApiClient)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dashboard.app.components.assistant_ui.st.session_state", fake_state)
        mp.setattr("dashboard.app.components.styles.st.session_state", fake_state)
        mp.setattr("dashboard.app.auth_state.st.session_state", fake_state)

        clear_assistant_state(clear_cached_status=True)
        assert ASSISTANT_CONVERSATION_ID_KEY not in fake_state
        assert ASSISTANT_MESSAGES_KEY not in fake_state
        assert ASSISTANT_MACHINE_KEY not in fake_state
        assert ASSISTANT_SESSION_KEY not in fake_state
        assert ASSISTANT_PENDING_QUESTION_KEY not in fake_state
        assert ASSISTANT_RESET_CONFIRM_KEY not in fake_state
        assert ASSISTANT_STATUS_CACHE_KEY not in fake_state["_ttl_cache"]
        assert "assistant_sessions:FD001-E001" not in fake_state["_ttl_cache"]

        # Repopulate and test store_authenticated_session (account switch)
        fake_state[ASSISTANT_CONVERSATION_ID_KEY] = "conv-old-user"
        fake_state[ASSISTANT_MESSAGES_KEY] = [{"role": "user", "content": "user A private"}]
        auth_state.store_authenticated_session(
            mock_client,
            {"session_token": "tok-b", "user": {"id": 2, "email": "b@x.com", "role": "user"}},
        )
        assert ASSISTANT_CONVERSATION_ID_KEY not in fake_state
        assert ASSISTANT_MESSAGES_KEY not in fake_state

        # Repopulate and test clear_authenticated_session (logout)
        fake_state[ASSISTANT_CONVERSATION_ID_KEY] = "conv-user-b"
        auth_state.clear_authenticated_session(mock_client, notice="bye")
        assert ASSISTANT_CONVERSATION_ID_KEY not in fake_state
        assert "pdm_auth_token" not in fake_state


def test_grounded_chat_followup_context_and_evidence_labels() -> None:
    client = _make_mock_client(enabled=True, configured=True)
    at = _new_app(client)
    at.run()
    assert not at.exception
    # Select machine & specific run explicitly
    mach_sel = next(s for s in at.selectbox if s.label == "Machine Context")
    mach_sel.select("FD001-E001").run()
    assert not at.exception
    sess_sel = next(s for s in at.selectbox if s.label == "Simulation Session")
    sess_sel.select("sess-e001-run1").run()
    assert not at.exception

    # Turn 1
    at.chat_input[0].set_value("Explain FD001-E001 predicted RUL").run()
    assert not at.exception
    _, kw1 = client.assistant_chat.call_args
    assert kw1["machine_code"] == "FD001-E001"
    assert kw1["session_id"] == "sess-e001-run1"
    assert kw1["conversation_id"] is None
    assert at.session_state[ASSISTANT_CONVERSATION_ID_KEY] == "conv1234567890abcdef1234567890ab"

    # Turn 2 reuses server conversation_id
    at.chat_input[0].set_value("What about its alerts?").run()
    assert not at.exception
    _, kw2 = client.assistant_chat.call_args
    assert kw2["conversation_id"] == "conv1234567890abcdef1234567890ab"

    # Evidence cards & untrusted docs rendered + no token leakage
    rendered = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "Grounded" in rendered
    assert "Documentation (Untrusted Ref.)" in rendered
    assert "Backend-Observed Data" in rendered
    assert "Untrusted reference documentation excerpt" in rendered
    assert "tok-secret-never-render-99999" not in rendered


def test_invalid_query_context_rejected_safely() -> None:
    client = _make_mock_client()
    at = _new_app(client)
    at.query_params["machine"] = "NONEXISTENT-999"
    at.query_params["session"] = "foreign-sess"
    at.run()
    assert not at.exception
    assert any("not found in the backend registry" in w.value for w in at.warning)
    assert "machine" not in at.query_params
    assert "session" not in at.query_params

    # Valid machine + invalid session does NOT silently pick Run #2
    at2 = _new_app(client)
    at2.query_params["machine"] = "FD001-E001"
    at2.query_params["session"] = "sess-belongs-to-other-machine"
    at2.run()
    assert not at2.exception
    assert any("does not belong to" in w.value for w in at2.warning)
    assert "session" not in at2.query_params
    assert ASSISTANT_SESSION_KEY not in at2.session_state


def test_provider_disabled_and_configuration_error_states() -> None:
    disabled_client = _make_mock_client(enabled=False, configured=False, provider="disabled")
    at_dis = _new_app(disabled_client)
    at_dis.run()
    assert not at_dis.exception
    assert at_dis.chat_input[0].disabled is True
    assert any("Not Configured" in w.value for w in at_dis.warning)

    cfg_client = _make_mock_client(enabled=True, configured=True)
    cfg_client.assistant_chat.return_value = {
        "conversation_id": "conv-cfg-12345678",
        "status": "configuration_error",
        "answer": "Missing ASSISTANT_API_BASE_URL on backend.",
        "provider": "openai_compatible",
        "model": None,
        "evidence": [],
        "limitations": ["No response generated."],
        "error_code": "configuration_error",
        "active_machine_code": None,
        "context_expired_or_missing": False,
    }
    at_cfg = _new_app(cfg_client)
    at_cfg.run()
    at_cfg.chat_input[0].set_value("Show fleet overview").run()
    assert not at_cfg.exception
    rendered = " ".join(m.value for m in at_cfg.markdown)
    assert "Configuration Error" in rendered
    assert "Grounded" not in rendered


def test_insufficient_evidence_and_forbidden_actual_rul_sanitization() -> None:
    client = _make_mock_client()
    client.assistant_chat.return_value = {
        "conversation_id": "conv-insuf-12345678",
        "status": "insufficient_evidence",
        "answer": "Not enough verified data. Bearer tok-leak-xyz sk-secret1234567890",
        "provider": "openai_compatible",
        "model": "test-model",
        "evidence": [
            {
                "evidence_id": "E1",
                "tool_name": "get_machine_predictions",
                "summary": "Recent predictions",
                "data": {"predicted_rul": 30.0, "actual_rul": 999.0},
                "untrusted_reference": False,
            }
        ],
        "limitations": ["FD001 lacks anomaly labels."],
        "error_code": "unverified_citations",
        "active_machine_code": None,
        "context_expired_or_missing": True,
    }
    at = _new_app(client)
    at.run()
    at.chat_input[0].set_value("Compare predictions").run()
    assert not at.exception
    rendered = " ".join(m.value for m in at.markdown) + " ".join(str(w.value) for w in at.warning)
    assert "Unverified Citations" in rendered
    assert "999.0" not in rendered
    assert "tok-leak-xyz" not in rendered
    assert "sk-secret1234567890" not in rendered
    assert "omitted forbidden live ground-truth" in rendered
    assert any("expired or was unavailable" in i.value for i in at.info)

    cleaned, stripped = sanitize_evidence_data({"nested": [{"actual_rul": 12, "ok": 1}]})
    assert stripped == ["actual_rul"]
    assert cleaned == {"nested": [{"ok": 1}]}
    assert "[REDACTED]" in scrub_display_text("key sk-1234567890abcdef")
    assert status_badge_meta("insufficient_evidence")[0] == "Insufficient Evidence"
    assert classify_evidence_source("search_docs")[0] == "Documentation (Untrusted Ref.)"


@pytest.mark.parametrize(
    ("status_code", "code", "expect_text", "keeps_conv"),
    [
        (409, "conversation_busy", "currently running", True),
        (409, "conversation_conflict", "changed or was reset", False),
        (429, "assistant_rate_limited", "rate limit", True),
        (422, "request_validation_error", "validation", True),
        (None, "request_timeout", "preserved so you can retry", True),
    ],
)
def test_chat_error_recovery_matrix(
    status_code: int | None,
    code: str,
    expect_text: str,
    keeps_conv: bool,
) -> None:
    client = _make_mock_client()
    client.assistant_chat.side_effect = ApiClientError(
        "Request timed out", code=code, status_code=status_code
    )
    at = _new_app(client)
    at.session_state[ASSISTANT_CONVERSATION_ID_KEY] = "conv-existing-12345"
    at.session_state[ASSISTANT_MESSAGES_KEY] = [{"role": "user", "content": "Previous message"}]
    at.run()
    at.chat_input[0].set_value("Retry me please").run()
    assert not at.exception
    feedback = " ".join(w.value for w in at.warning) + " ".join(e.value for e in at.error)
    assert expect_text in feedback.lower()
    assert at.session_state[ASSISTANT_PENDING_QUESTION_KEY] == "Retry me please"
    assert len(at.session_state[ASSISTANT_MESSAGES_KEY]) == 1
    if keeps_conv:
        assert at.session_state[ASSISTANT_CONVERSATION_ID_KEY] == "conv-existing-12345"
    else:
        assert ASSISTANT_CONVERSATION_ID_KEY not in at.session_state


def test_401_during_chat_clears_auth_and_assistant_state() -> None:
    client = _make_mock_client()
    client.assistant_chat.side_effect = ApiClientError(
        "Expired", code="session_expired", status_code=401
    )
    at = _new_app(client)
    at.session_state[ASSISTANT_CONVERSATION_ID_KEY] = "conv-secret-12345"
    at.session_state[ASSISTANT_MESSAGES_KEY] = [{"role": "user", "content": "Private"}]
    at.run()
    at.chat_input[0].set_value("Hello?").run()
    assert not at.exception
    assert "pdm_auth_token" not in at.session_state
    assert ASSISTANT_CONVERSATION_ID_KEY not in at.session_state
    assert ASSISTANT_MESSAGES_KEY not in at.session_state


def test_reset_confirmation_success_and_failure_preservation() -> None:
    # Failure preserves local state
    fail_client = _make_mock_client()
    fail_client.reset_assistant_conversation.side_effect = ApiClientError(
        "boom", code="internal_error", status_code=500
    )
    at_fail = _new_app(fail_client)
    at_fail.session_state[ASSISTANT_CONVERSATION_ID_KEY] = "conv-keep-12345678"
    at_fail.session_state[ASSISTANT_MESSAGES_KEY] = [{"role": "user", "content": "Keep me"}]
    at_fail.run()

    rst_btn = next(b for b in at_fail.button if b.label == "Reset Conversation")
    assert rst_btn.disabled is True
    cb = next(c for c in at_fail.checkbox if "confirm clearing" in c.label.lower())
    cb.check().run()
    next(b for b in at_fail.button if b.label == "Reset Conversation").click().run()
    assert not at_fail.exception
    assert fail_client.reset_assistant_conversation.call_count == 1
    assert at_fail.session_state[ASSISTANT_CONVERSATION_ID_KEY] == "conv-keep-12345678"
    assert len(at_fail.session_state[ASSISTANT_MESSAGES_KEY]) == 1

    # Success clears conversation ID & messages
    ok_client = _make_mock_client()
    at_ok = _new_app(ok_client)
    at_ok.session_state[ASSISTANT_CONVERSATION_ID_KEY] = "conv-clear-12345678"
    at_ok.session_state[ASSISTANT_MESSAGES_KEY] = [{"role": "user", "content": "Clear me"}]
    at_ok.run()
    next(c for c in at_ok.checkbox if "confirm clearing" in c.label.lower()).check().run()
    next(b for b in at_ok.button if b.label == "Reset Conversation").click().run()
    assert not at_ok.exception
    ok_client.reset_assistant_conversation.assert_called_once_with("conv-clear-12345678")
    assert ASSISTANT_CONVERSATION_ID_KEY not in at_ok.session_state
    assert ASSISTANT_MESSAGES_KEY not in at_ok.session_state


def test_dark_and_light_theme_css_and_assistant_rendering() -> None:
    for tokens in (DARK_TOKENS, LIGHT_TOKENS):
        css = build_theme_css(tokens)
        assert '[data-testid="stChatMessage"]' in css
        assert '[data-testid="stChatInput"]' in css
        assert ".pdm-evidence-card" in css
        assert "emotion-cache" not in css

    for mode in ("dark", "light"):
        at = _new_app(_make_mock_client(), theme=mode)
        at.run()
        assert not at.exception


def test_machine_details_ask_assistant_handoff_sets_only_safe_query_params() -> None:
    from dashboard.app.components.filters import navigate_to_assistant

    fake_state: dict[str, Any] = {
        "pdm_auth_token": "tok-super-secret",
        ASSISTANT_CONVERSATION_ID_KEY: "conv-private-1234",
        "assistant_machine_selector": "old-selection",
    }
    fake_qp: dict[str, str] = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("dashboard.app.components.filters.st.session_state", fake_state)
        mp.setattr("dashboard.app.components.filters.st.query_params", fake_qp)
        mp.setattr("dashboard.app.components.filters.st.rerun", lambda: None)
        navigate_to_assistant("FD001-E001", session_id="sess-e001-run2")

    assert fake_qp == {"machine": "FD001-E001", "session": "sess-e001-run2"}
    assert "tok-super-secret" not in str(fake_qp)
    assert "conv-private-1234" not in str(fake_qp)
    assert fake_state[ASSISTANT_MACHINE_KEY] == "FD001-E001"
    assert fake_state[ASSISTANT_SESSION_KEY] == "sess-e001-run2"
    assert "assistant_machine_selector" not in fake_state


def test_e551_light_theme_bottom_expander_and_disabled_placeholder_css() -> None:
    light_css = build_theme_css(LIGHT_TOKENS)
    dark_css = build_theme_css(DARK_TOKENS)

    for css in (light_css, dark_css):
        assert '[data-testid="stBottom"]' in css
        assert '[data-testid="stBottomBlockContainer"]' in css
        assert '[data-testid="stExpander"] summary' in css
        assert '[data-testid="stExpander"] summary:hover' in css
        assert '[data-testid="stExpander"] summary:focus-visible' in css
        assert '[data-testid="stChatInput"] textarea:disabled::placeholder' in css
        assert "-webkit-text-fill-color:" in css
        assert "emotion-cache" not in css

    assert f"background: {LIGHT_TOKENS.bg} !important;" in light_css
    assert f"color: {LIGHT_TOKENS.text} !important;" in light_css
    assert f"-webkit-text-fill-color: {LIGHT_TOKENS.muted} !important;" in light_css
    assert f"background: {DARK_TOKENS.bg} !important;" in dark_css


def test_e551_machine_and_session_query_params_sync_and_survive_refresh() -> None:
    client = _make_mock_client()

    # Simulate arrival after st.switch_page dropped query params while session_state retained them
    at = _new_app(client)
    at.session_state[ASSISTANT_MACHINE_KEY] = "FD001-E001"
    at.session_state[ASSISTANT_SESSION_KEY] = "sess-e001-run2"
    at.run()
    assert not at.exception
    assert at.query_params["machine"] == "FD001-E001"
    assert at.query_params["session"] == "sess-e001-run2"
    assert "tok-secret-never-render-99999" not in str(dict(at.query_params))
    assert ASSISTANT_CONVERSATION_ID_KEY not in str(dict(at.query_params))

    # Simulate full browser refresh: empty assistant session_state, URL keeps machine+session
    at_refresh = _new_app(client)
    at_refresh.query_params["machine"] = "FD001-E001"
    at_refresh.query_params["session"] = "sess-e001-run2"
    at_refresh.run()
    assert not at_refresh.exception
    assert at_refresh.session_state[ASSISTANT_MACHINE_KEY] == "FD001-E001"
    assert at_refresh.session_state[ASSISTANT_SESSION_KEY] == "sess-e001-run2"
    assert at_refresh.query_params["machine"] == "FD001-E001"
    assert at_refresh.query_params["session"] == "sess-e001-run2"


def test_e551_orphaned_session_query_param_rejected() -> None:
    client = _make_mock_client()
    at = _new_app(client)
    at.query_params["session"] = "sess-e001-run2"
    at.run()
    assert not at.exception
    assert any("requires a valid `machine` parameter" in w.value for w in at.warning)
    assert "session" not in at.query_params
    assert "machine" not in at.query_params
    assert ASSISTANT_SESSION_KEY not in at.session_state


def test_e551_reset_chat_uses_full_width_expander_row() -> None:
    src = (PROJECT_ROOT / "dashboard/app/views/ai_assistant.py").read_text(encoding="utf-8")
    assert "c_mach, c_sess = st.columns([1.0, 1.0])" in src
    assert 'with st.expander("Reset Chat", expanded=False):' in src
    assert "c_mach, c_sess, c_rst" not in src
