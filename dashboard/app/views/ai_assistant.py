"""AI Maintenance Assistant view — authenticated read-only grounded chat via FastAPI REST."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.auth_state import handle_protected_api_error
from dashboard.app.components.assistant_ui import (
    ASSISTANT_ACTIVE_MACHINE_KEY,
    ASSISTANT_CONTEXT_EXPIRED_KEY,
    ASSISTANT_CONVERSATION_ID_KEY,
    ASSISTANT_FEEDBACK_KEY,
    ASSISTANT_INFLIGHT_KEY,
    ASSISTANT_MACHINE_KEY,
    ASSISTANT_MESSAGES_KEY,
    ASSISTANT_NOTICE_KEY,
    ASSISTANT_PENDING_QUESTION_KEY,
    ASSISTANT_RESET_CONFIRM_KEY,
    ASSISTANT_SESSION_KEY,
    ASSISTANT_SESSIONS_CACHE_PREFIX,
    ASSISTANT_STATUS_CACHE_KEY,
    clear_assistant_state,
    render_assistant_disclaimer,
    render_chat_message_entry,
    sanitize_evidence_data,
    scrub_display_text,
)
from dashboard.app.components.feedback import render_api_error, render_sidebar_status
from dashboard.app.components.filters import SELECTED_MACHINE_KEY, SELECTED_SESSION_KEY
from dashboard.app.components.styles import apply_page_styles, cached_session_fetch, get_api_client
from dashboard.app.design_system.components import (
    render_empty_state,
    render_page_header,
    render_toast,
)
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import format_health_label

_FLEET_OPTION = "__fleet__"
_DEFAULT_SESSION_OPTION = "__default__"


def _format_ttl(ttl_s: int | None) -> str:
    if not ttl_s:
        return "—"
    if ttl_s >= 60 and ttl_s % 60 == 0:
        return f"{ttl_s // 60} min"
    return f"{ttl_s}s"


def _set_feedback(level: str, message: str) -> None:
    st.session_state[ASSISTANT_FEEDBACK_KEY] = (level, scrub_display_text(message))


def _render_feedback() -> None:
    fb = st.session_state.pop(ASSISTANT_FEEDBACK_KEY, None)
    if not isinstance(fb, tuple) or len(fb) != 2:
        return
    level, message = fb
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    elif level == "success":
        st.success(message)
    else:
        st.info(message)


def _submit_question(
    client: DashboardApiClient,
    question: str,
    *,
    machine_code: str | None,
    session_id: str | None,
    max_question_chars: int,
    rate_limit_per_min: int | None,
) -> None:
    cleaned = question.strip()
    if len(cleaned) < 2:
        _set_feedback("warning", "Please enter a question of at least 2 characters.")
        st.rerun()
        return
    if len(cleaned) > max_question_chars:
        _set_feedback(
            "warning",
            f"Question exceeds the backend maximum of {max_question_chars} characters.",
        )
        st.rerun()
        return

    conv_id = st.session_state.get(ASSISTANT_CONVERSATION_ID_KEY)
    st.session_state[ASSISTANT_INFLIGHT_KEY] = True
    try:
        with st.spinner("Retrieving backend evidence and checking grounded response..."):
            resp = client.assistant_chat(
                cleaned,
                conversation_id=conv_id,
                machine_code=machine_code,
                session_id=session_id,
            )
    except ApiClientError as err:
        if err.status_code == 401 and handle_protected_api_error(client, err):
            st.rerun()
            return
        st.session_state[ASSISTANT_PENDING_QUESTION_KEY] = cleaned
        if err.status_code == 409 and err.code == "conversation_busy":
            _set_feedback(
                "warning",
                "Another request for this conversation is currently running. Your messages and "
                "conversation ID are preserved—please wait a moment and retry.",
            )
            st.rerun()
            return
        if err.status_code == 409 and err.code == "conversation_conflict":
            st.session_state.pop(ASSISTANT_CONVERSATION_ID_KEY, None)
            _set_feedback(
                "warning",
                "Conversation state changed or was reset while this request ran. Your pending "
                "question is saved so you can retry cleanly in a fresh conversation turn.",
            )
            st.rerun()
            return
        if err.status_code == 429 and err.code == "assistant_rate_limited":
            limit_txt = (
                f" ({rate_limit_per_min} requests/min)" if rate_limit_per_min is not None else ""
            )
            _set_feedback(
                "warning",
                f"Assistant rate limit reached{limit_txt}. Your question is preserved—please "
                "wait before retrying.",
            )
            st.rerun()
            return
        if err.status_code == 422:
            _set_feedback(
                "error",
                "The backend rejected the request parameters during validation. "
                "Check your question length and selected machine/session context.",
            )
            st.rerun()
            return
        if err.is_connection_error:
            req_part = f" (Request ID: `{err.request_id}`)" if err.request_id else ""
            _set_feedback(
                "error",
                f"Request failed before receiving a reply: {err.message}{req_part} "
                "Your question has been preserved so you can retry.",
            )
            st.rerun()
            return
        render_api_error(err, context="sending question to assistant")
        return
    finally:
        st.session_state[ASSISTANT_INFLIGHT_KEY] = False

    # Successful HTTP 200 payload (domain errors/refusals/provider_error carry status field).
    st.session_state.pop(ASSISTANT_PENDING_QUESTION_KEY, None)
    new_conv_id = str(resp.get("conversation_id") or "").strip()
    if new_conv_id:
        st.session_state[ASSISTANT_CONVERSATION_ID_KEY] = new_conv_id

    st.session_state[ASSISTANT_ACTIVE_MACHINE_KEY] = resp.get("active_machine_code")
    expired = bool(resp.get("context_expired_or_missing", False))
    st.session_state[ASSISTANT_CONTEXT_EXPIRED_KEY] = expired

    raw_evidence = resp.get("evidence") or []
    sanitized_evidence: list[dict[str, Any]] = []
    if isinstance(raw_evidence, list):
        for rec in raw_evidence:
            if not isinstance(rec, dict):
                continue
            cleaned_data, stripped_keys = sanitize_evidence_data(rec.get("data") or {})
            entry = dict(rec)
            entry["data"] = cleaned_data
            if stripped_keys:
                entry["_stripped_keys"] = stripped_keys
            sanitized_evidence.append(entry)

    messages: list[dict[str, Any]] = st.session_state.setdefault(ASSISTANT_MESSAGES_KEY, [])
    messages.append(
        {
            "role": "user",
            "content": cleaned,
            "machine_code": machine_code,
            "session_id": session_id,
        }
    )
    messages.append(
        {
            "role": "assistant",
            "status": resp.get("status") or "insufficient_evidence",
            "answer": scrub_display_text(resp.get("answer") or ""),
            "provider": resp.get("provider"),
            "model": resp.get("model"),
            "evidence": sanitized_evidence,
            "limitations": [str(x) for x in (resp.get("limitations") or [])],
            "error_code": resp.get("error_code"),
            "active_machine_code": resp.get("active_machine_code"),
            "context_expired_or_missing": expired,
        }
    )
    st.rerun()


def render() -> None:
    apply_page_styles()
    client = get_api_client()
    render_sidebar_status(client)

    try:
        status_data = cached_session_fetch(
            ASSISTANT_STATUS_CACHE_KEY,
            client.get_assistant_status,
            ttl_seconds=30.0,
        )
    except ApiClientError as err:
        render_page_header(
            "AI Maintenance Assistant",
            "Read-only grounded diagnostics using live backend telemetry, predictions, and docs.",
            eyebrow="Intelligence · Read-Only Assistant",
        )
        render_api_error(err, context="checking assistant status")
        return

    enabled = bool(status_data.get("enabled"))
    configured = bool(status_data.get("configured"))
    provider_ready = enabled and configured
    provider_name = str(status_data.get("provider") or "disabled")
    model_name = status_data.get("model")
    max_question_chars = int(status_data.get("max_question_chars") or 2000)
    max_turns = status_data.get("max_conversation_turns")
    ttl_s = status_data.get("conversation_ttl_s")
    rate_limit = status_data.get("rate_limit_per_min")

    if provider_ready and model_name:
        badge_text = f"Ready · {model_name}"
    elif provider_ready:
        badge_text = "Ready"
    else:
        badge_text = "Provider Disabled"
    badge_color = SEMANTIC["healthy"] if provider_ready else SEMANTIC["idle"]

    render_page_header(
        "AI Maintenance Assistant",
        "Ask read-only questions grounded in backend telemetry, model estimates, and docs.",
        eyebrow="Intelligence · Read-Only Assistant",
        badge_text=badge_text,
        badge_color=badge_color,
    )
    render_assistant_disclaimer()

    st.caption(
        f"Provider: `{provider_name}` · "
        f"Rate limit: `{rate_limit or '—'}/min` · "
        f"Max turns: `{max_turns or '—'}` · "
        f"TTL: `{_format_ttl(int(ttl_s) if ttl_s else None)}` · "
        f"Max question: `{max_question_chars}` chars"
    )

    if not provider_ready:
        st.warning(
            "**AI Assistant Provider Not Configured** — No LLM provider is currently enabled "
            "and configured on the backend (`enabled="
            f"{enabled}`, `configured={configured}`). "
            "Chat submission is disabled so no fake responses are generated."
        )

    # --- Load & validate machine/session context ---
    machines: list[dict[str, Any]] = []
    try:
        machines_resp = cached_session_fetch("fleet_machines", client.get_machines, ttl_seconds=5.0)
        machines = machines_resp.get("items") or []
    except ApiClientError as err:
        render_api_error(err, context="loading machine list for assistant context")
        return

    codes = [str(m["machine_code"]) for m in machines]
    health_by_code = {
        str(m["machine_code"]): format_health_label(
            (m.get("latest_state") or {}).get("health_status")
        )
        for m in machines
    }

    qp_machine = st.query_params.get("machine")
    qp_session = st.query_params.get("session")
    invalid_machine_notice: str | None = None
    invalid_session_notice: str | None = None
    if qp_machine and qp_machine not in codes:
        invalid_machine_notice = (
            f"Requested machine `{qp_machine}` was not found in the backend registry; "
            "defaulting to Fleet scope."
        )
        if "machine" in st.query_params:
            del st.query_params["machine"]
        if "session" in st.query_params:
            del st.query_params["session"]
        st.session_state.pop(ASSISTANT_SESSION_KEY, None)
        st.session_state[ASSISTANT_MACHINE_KEY] = _FLEET_OPTION
        qp_machine = None
        qp_session = None

    # Reject orphaned ?session= when no valid machine context exists (prevents mismatched state).
    if (
        qp_session
        and not qp_machine
        and st.session_state.get(ASSISTANT_MACHINE_KEY)
        in (
            None,
            _FLEET_OPTION,
        )
    ):
        invalid_session_notice = (
            f"Requested session `{str(qp_session)[:12]}…` requires a valid `machine` parameter; "
            "no session was preselected."
        )
        del st.query_params["session"]
        st.session_state.pop(ASSISTANT_SESSION_KEY, None)
        qp_session = None

    # Keep session_state synced when arriving via query params
    if qp_machine and qp_machine != st.session_state.get(ASSISTANT_MACHINE_KEY):
        st.session_state[ASSISTANT_MACHINE_KEY] = qp_machine
        if qp_session:
            st.session_state[ASSISTANT_SESSION_KEY] = qp_session

    machine_options = [_FLEET_OPTION, *codes]
    preferred_machine = qp_machine or st.session_state.get(ASSISTANT_MACHINE_KEY)
    if not preferred_machine or (
        preferred_machine != _FLEET_OPTION and preferred_machine not in codes
    ):
        preferred_machine = _FLEET_OPTION

    selected_machine_code: str | None = None
    selected_session_id: str | None = None

    with st.container(border=True):
        c_mach, c_sess = st.columns([1.0, 1.0])
        chosen_machine = c_mach.selectbox(
            "Machine Context",
            options=machine_options,
            index=machine_options.index(preferred_machine),
            format_func=lambda c: (
                "Fleet / No specific machine"
                if c == _FLEET_OPTION
                else f"{c} · {health_by_code.get(c, 'Idle / No Data')}"
            ),
            key="assistant_machine_selector",
        )
        if chosen_machine != st.session_state.get(ASSISTANT_MACHINE_KEY):
            st.session_state[ASSISTANT_MACHINE_KEY] = chosen_machine
            st.session_state.pop(ASSISTANT_SESSION_KEY, None)
            st.session_state.pop(SELECTED_SESSION_KEY, None)
            qp_session = None

        if chosen_machine != _FLEET_OPTION:
            selected_machine_code = chosen_machine
            st.session_state[SELECTED_MACHINE_KEY] = selected_machine_code
            # Always keep ?machine= paired in URL (survives st.switch_page & browser refresh).
            if st.query_params.get("machine") != selected_machine_code:
                st.query_params["machine"] = selected_machine_code

            sessions: list[dict[str, Any]] = []
            try:
                sess_resp = cached_session_fetch(
                    f"{ASSISTANT_SESSIONS_CACHE_PREFIX}{selected_machine_code}",
                    lambda: client.get_machine_sessions(selected_machine_code),
                    ttl_seconds=10.0,
                )
                sessions = sess_resp.get("items") or []
            except ApiClientError as err:
                render_api_error(err, context=f"loading runs for {selected_machine_code}")
                sessions = []

            session_labels = {
                str(s["id"]): (
                    f"Run #{s['run_number']} ({s['status']}, "
                    f"cycle {s['current_cycle']}/{s['max_available_cycle']})"
                )
                for s in sessions
            }
            valid_sids = list(session_labels.keys())
            requested_sid = qp_session or st.session_state.get(ASSISTANT_SESSION_KEY)
            if requested_sid and requested_sid not in valid_sids:
                invalid_session_notice = (
                    f"Requested session `{str(requested_sid)[:12]}…` does not belong to "
                    f"`{selected_machine_code}`; no session was preselected."
                )
                requested_sid = None
                st.session_state.pop(ASSISTANT_SESSION_KEY, None)
                if "session" in st.query_params:
                    del st.query_params["session"]

            sess_options = [_DEFAULT_SESSION_OPTION, *valid_sids]
            sess_idx = sess_options.index(requested_sid) if requested_sid in valid_sids else 0
            chosen_sid = c_sess.selectbox(
                "Simulation Session",
                options=sess_options,
                index=sess_idx,
                format_func=lambda sid: (
                    "Active / Latest (backend default)"
                    if sid == _DEFAULT_SESSION_OPTION
                    else session_labels[sid]
                ),
                key=f"assistant_session_selector_{selected_machine_code}",
            )
            if chosen_sid != _DEFAULT_SESSION_OPTION:
                selected_session_id = chosen_sid
                st.session_state[ASSISTANT_SESSION_KEY] = chosen_sid
                if st.query_params.get("session") != chosen_sid:
                    st.query_params["session"] = chosen_sid
            else:
                selected_session_id = None
                st.session_state.pop(ASSISTANT_SESSION_KEY, None)
                if "session" in st.query_params:
                    del st.query_params["session"]
        else:
            if "machine" in st.query_params:
                del st.query_params["machine"]
            if "session" in st.query_params:
                del st.query_params["session"]
            c_sess.caption(
                "Select a specific machine to scope follow-ups to a machine and optional run."
            )

        # Full-width Reset Chat row prevents awkward mid-word wrapping on narrow viewports.
        with st.expander("Reset Chat", expanded=False):
            cb_col, btn_col = st.columns([2.0, 1.1])
            confirm_reset = cb_col.checkbox(
                "Confirm clearing conversation",
                value=False,
                key=ASSISTANT_RESET_CONFIRM_KEY,
            )
            if btn_col.button(
                "Reset Conversation",
                disabled=not confirm_reset,
                use_container_width=True,
                key="assistant_reset_btn",
            ):
                conv_id = st.session_state.get(ASSISTANT_CONVERSATION_ID_KEY)
                if conv_id:
                    try:
                        client.reset_assistant_conversation(conv_id)
                    except ApiClientError as err:
                        if err.status_code == 401 and handle_protected_api_error(client, err):
                            st.rerun()
                            return
                        render_api_error(err, context="resetting assistant conversation")
                    else:
                        clear_assistant_state(
                            clear_cached_status=False,
                            preserve_context_selection=True,
                        )
                        st.session_state[ASSISTANT_NOTICE_KEY] = (
                            "Conversation cleared on backend and local session."
                        )
                        render_toast("Conversation reset.")
                        st.rerun()
                else:
                    clear_assistant_state(
                        clear_cached_status=False,
                        preserve_context_selection=True,
                    )
                    st.session_state[ASSISTANT_NOTICE_KEY] = "Local conversation cleared."
                    st.rerun()

    if invalid_machine_notice:
        st.warning(invalid_machine_notice)
    if invalid_session_notice:
        st.warning(invalid_session_notice)

    notice = st.session_state.pop(ASSISTANT_NOTICE_KEY, None)
    if notice:
        st.success(str(notice))

    _render_feedback()

    active_conv_id = st.session_state.get(ASSISTANT_CONVERSATION_ID_KEY)
    active_machine_ctx = st.session_state.get(ASSISTANT_ACTIVE_MACHINE_KEY)
    if active_conv_id or active_machine_ctx:
        parts = []
        if active_conv_id:
            parts.append(f"Conversation ID: `{str(active_conv_id)[:12]}…`")
        if active_machine_ctx:
            parts.append(f"Last backend machine context: `{active_machine_ctx}`")
        st.caption(" · ".join(parts))

    if st.session_state.get(ASSISTANT_CONTEXT_EXPIRED_KEY):
        st.info(
            "The previous backend conversation expired or was unavailable; a new conversation "
            "ID is now active."
        )

    # --- Conversation History ---
    messages: list[dict[str, Any]] = st.session_state.get(ASSISTANT_MESSAGES_KEY) or []
    if not messages:
        if provider_ready:
            render_empty_state(
                "Start a grounded maintenance inquiry.",
                "Try asking: “Show fleet overview and machines requiring attention”, "
                "“Explain FD001-E001 predicted RUL trend and alerts”, or "
                "“What are the model limitations?”.",
            )
        else:
            render_empty_state(
                "No conversation active.",
                "Configure ASSISTANT_ENABLED=true and an LLM provider on the backend to enable "
                "grounded chat responses.",
            )
    else:
        for msg in messages:
            render_chat_message_entry(msg)

    # --- Preserved pending question retry banner ---
    pending_q = st.session_state.get(ASSISTANT_PENDING_QUESTION_KEY)
    if pending_q:
        with st.container(border=True):
            st.caption("Preserved question ready to retry:")
            st.markdown(f"> {scrub_display_text(str(pending_q))}")
            r1, r2, _ = st.columns([1.0, 0.8, 3.0])
            if r1.button(
                "Retry Question",
                key="assistant_retry_btn",
                type="primary",
                disabled=not provider_ready or bool(st.session_state.get(ASSISTANT_INFLIGHT_KEY)),
                use_container_width=True,
            ):
                _submit_question(
                    client,
                    str(pending_q),
                    machine_code=selected_machine_code,
                    session_id=selected_session_id,
                    max_question_chars=max_question_chars,
                    rate_limit_per_min=int(rate_limit) if rate_limit is not None else None,
                )
            if r2.button("Discard", key="assistant_discard_pending_btn", use_container_width=True):
                st.session_state.pop(ASSISTANT_PENDING_QUESTION_KEY, None)
                st.rerun()

    # --- Native chat input (disabled honestly when provider is unconfigured) ---
    prompt = st.chat_input(
        placeholder=(
            "Ask a read-only question about fleet health, RUL estimates, anomalies, or docs..."
            if provider_ready
            else "Assistant provider is disabled on the backend."
        ),
        max_chars=max_question_chars,
        disabled=not provider_ready or bool(st.session_state.get(ASSISTANT_INFLIGHT_KEY)),
    )
    if prompt:
        _submit_question(
            client,
            prompt,
            machine_code=selected_machine_code,
            session_id=selected_session_id,
            max_question_chars=max_question_chars,
            rate_limit_per_min=int(rate_limit) if rate_limit is not None else None,
        )
