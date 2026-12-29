"""Administration Control Center — User Management & Audit Log Viewer (Admin Only)."""

from __future__ import annotations

from datetime import UTC, datetime, time
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.auth_state import get_current_user, is_admin
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_sidebar_status,
)
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    get_api_client,
    invalidate_session_cache_keys,
)
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_status_badge,
    render_themed_dataframe,
    render_toast,
)
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import fmt_int, fmt_utc

_SENSITIVE_KEY_PARTS = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "hash",
    "verifier",
)

_COMMON_AUDIT_ACTIONS = (
    "All",
    "auth.login",
    "auth.register",
    "auth.logout",
    "auth.permission_denied",
    "auth.csrf_denied",
    "admin.user_status_update",
    "admin.user_role_update",
    "admin.bootstrap",
    "simulator.start",
    "simulator.pause",
    "simulator.resume",
    "simulator.reset",
    "simulator.speed_update",
    "alert.acknowledge",
    "alert.resolve",
    "assistant.chat",
    "Custom...",
)


def _redact_sensitive(value: Any) -> Any:
    """Defensive UI redaction ensuring secrets never render in audit metadata."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(part in key_lower for part in _SENSITIVE_KEY_PARTS):
                sanitized[str(k)] = "[REDACTED]"
            else:
                sanitized[str(k)] = _redact_sensitive(v)
        return sanitized
    if isinstance(value, list):
        return [_redact_sensitive(item) for item in value]
    return value


def _clear_admin_caches() -> None:
    keys = [
        k
        for k in list(st.session_state.get("_session_api_cache", {}).keys())
        if str(k).startswith("admin_")
    ]
    if keys:
        invalidate_session_cache_keys(*keys)


def _invalidate_audit_caches() -> None:
    keys = [
        k
        for k in list(st.session_state.get("_session_api_cache", {}).keys())
        if str(k).startswith("admin_audit_")
    ]
    if keys:
        invalidate_session_cache_keys(*keys)


def _fetch_users_state(
    client,
) -> tuple[list[dict], int, str | None, bool | None, int, int, int, str]:
    """Read user filter widgets and fetch current paginated directory (cached 15s)."""
    role_filter = str(st.session_state.get("admin_user_role_filter", "All"))
    status_filter = str(st.session_state.get("admin_user_status_filter", "All"))
    page_size = int(st.session_state.get("admin_user_page_size", 50))
    filter_sig = f"{role_filter}|{status_filter}|{page_size}"
    if st.session_state.get("_admin_user_filter_sig") != filter_sig:
        st.session_state["_admin_user_filter_sig"] = filter_sig
        st.session_state["admin_user_page"] = 0

    page_idx = max(0, int(st.session_state.get("admin_user_page", 0)))
    offset = page_idx * page_size
    role_param = None if role_filter == "All" else role_filter
    active_param = None if status_filter == "All" else (status_filter == "Active")
    cache_key = f"admin_users_{role_param}_{active_param}_{page_size}_{offset}"

    resp = cached_session_fetch(
        cache_key,
        lambda: client.get_admin_users(
            role=role_param,
            is_active=active_param,
            limit=page_size,
            offset=offset,
        ),
        ttl_seconds=15.0,
    )
    users = list(resp.get("items") or [])
    total_users = int(resp.get("total", len(users)))
    return users, total_users, role_param, active_param, page_size, page_idx, offset, cache_key


def _render_user_management(
    client,
    current_user: dict[str, Any],
    *,
    users: list[dict],
    total_users: int,
    page_size: int,
    page_idx: int,
    offset: int,
    fetch_error: ApiClientError | None,
) -> None:
    """Render filterable user directory, activation/deactivation, and role changes."""
    f1, f2, f3, f4, f5 = st.columns([1.0, 1.0, 1.5, 0.85, 0.85])
    f1.selectbox("Role Filter", options=["All", "admin", "user"], key="admin_user_role_filter")
    f2.selectbox(
        "Status Filter", options=["All", "Active", "Inactive"], key="admin_user_status_filter"
    )
    search_term = f3.text_input(
        "Search (name or email)",
        placeholder="e.g. operator@company.com",
        key="admin_user_search",
    )
    f4.selectbox("Page Size", options=[25, 50, 100], index=1, key="admin_user_page_size")
    f5.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
    if f5.button("Refresh Users", key="admin_users_refresh_btn", use_container_width=True):
        _clear_admin_caches()
        st.rerun()

    if fetch_error is not None:
        render_api_error(fetch_error, context="loading user directory")
        return

    if not users and total_users > 0 and page_idx > 0:
        st.session_state["admin_user_page"] = 0
        st.rerun()

    q = search_term.strip().lower()
    visible_users = (
        [
            u
            for u in users
            if q in str(u.get("email") or "").lower()
            or q in str(u.get("display_name") or "").lower()
            or q == str(u.get("id"))
        ]
        if q
        else users
    )

    if not visible_users:
        render_empty_state(
            "No users match the selected filters.",
            "Adjust the role, status, or search filter to broaden the directory.",
        )
    else:
        rows = [
            {
                "ID": u["id"],
                "Display Name": u.get("display_name") or "—",
                "Email": u.get("email") or "—",
                "Role": str(u.get("role") or "user").upper(),
                "Status": "Active" if u.get("is_active") else "Inactive",
                "Verified": "Yes" if u.get("email_verified") else "No",
                "Created (UTC)": fmt_utc(u.get("created_at")),
                "Last Login (UTC)": fmt_utc(u.get("last_login_at")),
            }
            for u in visible_users
        ]
        render_themed_dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Pagination controls
    p1, p2, p3 = st.columns([1.0, 2.2, 1.0])
    start_n = offset + 1 if users else 0
    end_n = offset + len(users)
    p2.caption(
        f"Showing **{start_n}–{end_n}** of **{fmt_int(total_users)}** account(s)"
        + (f" · Search matched **{len(visible_users)}** on this page" if q else "")
    )
    if p1.button("← Previous Page", key="admin_users_prev", disabled=page_idx <= 0):
        st.session_state["admin_user_page"] = page_idx - 1
        st.rerun()
    if p3.button(
        "Next Page →",
        key="admin_users_next",
        disabled=(offset + len(users)) >= total_users,
        use_container_width=True,
    ):
        st.session_state["admin_user_page"] = page_idx + 1
        st.rerun()

    # Action feedback banner from previous confirmed mutation
    if "admin_action_feedback" in st.session_state:
        fb = st.session_state.pop("admin_action_feedback")
        if fb["ok"]:
            st.success(fb["text"])
        else:
            st.error(fb["text"])

    if not users:
        return

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("#### Manage Account Status & Role")
        st.caption(
            "All administrative actions are enforced authoritatively by FastAPI and recorded "
            "in the audit log. The last active administrator cannot be deactivated or demoted."
        )
        user_options = {
            int(u["id"]): (
                f"#{u['id']} · {u.get('email')} · {str(u.get('role', 'user')).upper()} · "
                f"{'Active' if u.get('is_active') else 'Inactive'}"
            )
            for u in users
        }
        selected_uid = st.selectbox(
            "Select User Account",
            options=list(user_options.keys()),
            format_func=lambda uid: user_options[uid],
            key="admin_selected_user_id",
        )
        target = next(u for u in users if int(u["id"]) == int(selected_uid))
        target_active = bool(target.get("is_active"))
        target_role = str(target.get("role") or "user").lower()
        target_email = str(target.get("email") or f"User #{selected_uid}")
        is_self = current_user.get("id") == target.get("id")

        c_status, c_role = st.columns(2)
        with c_status:
            desired_active = not target_active
            action_verb = "Activate" if desired_active else "Deactivate"
            st.markdown(f"**Account Status:** `{'Active' if target_active else 'Inactive'}`")
            if not desired_active and (target_role == "admin" or is_self):
                st.warning(
                    "Deactivating this account revokes all of its active sessions immediately. "
                    "FastAPI blocks deactivating the last active administrator."
                )
            confirm_status = st.checkbox(
                f"I confirm I want to {action_verb.lower()} `{target_email}`.",
                key=f"admin_confirm_status_{selected_uid}_{desired_active}",
            )
            if st.button(
                f"{action_verb} User",
                key=f"admin_status_btn_{selected_uid}",
                disabled=not confirm_status,
                type="primary" if not desired_active else "secondary",
                use_container_width=True,
            ):
                try:
                    updated = client.update_admin_user_status(
                        int(selected_uid), is_active=desired_active
                    )
                    _clear_admin_caches()
                    new_lbl = "Active" if updated.get("is_active") else "Inactive"
                    st.session_state["admin_action_feedback"] = {
                        "ok": True,
                        "text": f"Updated status for `{target_email}` → **{new_lbl}**.",
                    }
                    render_toast(f"{target_email} is now {new_lbl}.")
                    st.rerun()
                except ApiClientError as err:
                    render_api_error(err, context=f"updating status for {target_email}")

        with c_role:
            st.markdown(f"**Current Role:** `{target_role.upper()}`")
            new_role = st.selectbox(
                "Target Role",
                options=["user", "admin"],
                index=0 if target_role == "user" else 1,
                format_func=str.upper,
                key=f"admin_target_role_{selected_uid}",
            )
            role_changed = new_role != target_role
            if role_changed and target_role == "admin":
                st.warning(
                    "Demoting an administrator removes access to user management, audit logs, "
                    "and simulation controls. FastAPI protects the last active administrator."
                )
            confirm_role = st.checkbox(
                f"I confirm changing `{target_email}` from `{target_role.upper()}` "
                f"to `{new_role.upper()}`.",
                key=f"admin_confirm_role_{selected_uid}_{new_role}",
                disabled=not role_changed,
            )
            if st.button(
                "Update Role",
                key=f"admin_role_btn_{selected_uid}",
                disabled=not (role_changed and confirm_role),
                type="primary" if role_changed else "secondary",
                use_container_width=True,
            ):
                try:
                    updated = client.update_admin_user_role(int(selected_uid), role=new_role)
                    _clear_admin_caches()
                    new_r = str(updated.get("role") or new_role).upper()
                    st.session_state["admin_action_feedback"] = {
                        "ok": True,
                        "text": f"Updated role for `{target_email}` → **{new_r}**.",
                    }
                    render_toast(f"{target_email} role updated to {new_r}.")
                    st.rerun()
                except ApiClientError as err:
                    render_api_error(err, context=f"updating role for {target_email}")


def _render_audit_logs(client, known_users: list[dict]) -> None:
    """Render on-demand, paginated, filterable, secret-redacted audit log viewer."""
    loaded = bool(st.session_state.get("admin_audit_loaded", False))
    top_l, top_r = st.columns([2.2, 1.0])
    if not loaded:
        top_l.caption(
            "Audit logs are loaded on demand to avoid fetching audit history on every rerun. "
            "Sensitive metadata fields are redacted both server-side and in the UI."
        )
        if top_r.button(
            "Load Audit Logs",
            key="admin_load_audit_btn",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["admin_audit_loaded"] = True
            st.rerun()
        return

    top_l.caption("Showing bounded, secret-redacted audit events (15s cache TTL per filter set).")
    if top_r.button("Refresh Audit Logs", key="admin_refresh_audit_btn", use_container_width=True):
        _invalidate_audit_caches()
        st.rerun()

    # Filters
    a1, a2, a3, a4 = st.columns([1.3, 0.9, 1.3, 0.8])
    action_choice = a1.selectbox(
        "Action", options=list(_COMMON_AUDIT_ACTIONS), key="admin_audit_action"
    )
    action_param: str | None
    if action_choice == "Custom...":
        custom_action = a1.text_input(
            "Custom action name",
            placeholder="e.g. auth.google_login",
            key="admin_audit_custom_action",
        ).strip()
        action_param = custom_action or None
    else:
        action_param = None if action_choice == "All" else action_choice

    outcome_choice = a2.selectbox(
        "Outcome",
        options=["All", "success", "failure", "denied"],
        key="admin_audit_outcome",
    )
    outcome_param = None if outcome_choice == "All" else outcome_choice

    actor_map: dict[int | None, str] = {None: "All Actors"}
    for u in known_users:
        actor_map[int(u["id"])] = f"#{u['id']} · {u.get('email')}"
    actor_param = a3.selectbox(
        "Actor",
        options=list(actor_map.keys()),
        format_func=lambda uid: actor_map[uid],
        key="admin_audit_actor",
    )
    page_size = a4.selectbox("Page Size", options=[25, 50, 100], index=0, key="admin_audit_size")

    d1, d2, d3 = st.columns([1.1, 1.1, 1.1])
    use_date_range = d1.checkbox(
        "Filter by UTC date range", value=False, key="admin_audit_use_dates"
    )
    created_from_iso: str | None = None
    created_to_iso: str | None = None
    if use_date_range:
        today_utc = datetime.now(UTC).date()
        date_from = d2.date_input("From Date (UTC)", value=today_utc, key="admin_audit_from")
        date_to = d3.date_input("To Date (UTC)", value=today_utc, key="admin_audit_to")
        if date_from > date_to:
            st.error("Invalid date range: **From Date** must be on or before **To Date**.")
            return
        created_from_iso = datetime.combine(date_from, time.min, tzinfo=UTC).isoformat()
        created_to_iso = datetime.combine(date_to, time.max, tzinfo=UTC).isoformat()

    filter_sig = (
        f"{action_param}|{outcome_param}|{actor_param}|"
        f"{created_from_iso}|{created_to_iso}|{page_size}"
    )
    if st.session_state.get("_admin_audit_filter_sig") != filter_sig:
        st.session_state["_admin_audit_filter_sig"] = filter_sig
        st.session_state["admin_audit_page"] = 0

    page_idx = max(0, int(st.session_state.get("admin_audit_page", 0)))
    offset = page_idx * int(page_size)
    cache_key = f"admin_audit_{filter_sig}_{offset}"

    try:
        resp = cached_session_fetch(
            cache_key,
            lambda: client.get_admin_audit_logs(
                action=action_param,
                outcome=outcome_param,
                actor_user_id=actor_param,
                created_from=created_from_iso,
                created_to=created_to_iso,
                limit=int(page_size),
                offset=offset,
            ),
            ttl_seconds=15.0,
        )
    except ApiClientError as err:
        render_api_error(err, context="loading audit logs")
        return

    logs: list[dict] = list(resp.get("items") or [])
    total_logs = int(resp.get("total", len(logs)))
    st.session_state["_admin_audit_last_total"] = total_logs

    if not logs:
        render_empty_state(
            "No audit events match the selected filters.",
            "Adjust action, outcome, actor, or UTC date range filters to broaden results.",
        )
        return

    email_by_id = {int(u["id"]): str(u.get("email") or f"User #{u['id']}") for u in known_users}

    def _actor_label(uid: Any) -> str:
        if uid is None:
            return "System / Anonymous"
        uid_int = int(uid)
        return f"#{uid_int} ({email_by_id[uid_int]})" if uid_int in email_by_id else f"#{uid_int}"

    rows = [
        {
            "ID": ev["id"],
            "Timestamp (UTC)": fmt_utc(ev.get("created_at")),
            "Actor": _actor_label(ev.get("actor_user_id")),
            "Action": ev.get("action") or "—",
            "Target": (
                f"{ev.get('target_type')}:{ev.get('target_id')}"
                if ev.get("target_type") and ev.get("target_id") is not None
                else (ev.get("target_type") or "—")
            ),
            "Outcome": str(ev.get("outcome") or "—").upper(),
            "Request ID": ev.get("request_id") or "—",
            "IP": ev.get("ip_address") or "—",
        }
        for ev in logs
    ]
    render_themed_dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    p1, p2, p3 = st.columns([1.0, 2.2, 1.0])
    p2.caption(
        f"Showing **{offset + 1}–{offset + len(logs)}** of **{fmt_int(total_logs)}** event(s)"
    )
    if p1.button("← Previous Events", key="admin_audit_prev", disabled=page_idx <= 0):
        st.session_state["admin_audit_page"] = page_idx - 1
        st.rerun()
    if p3.button(
        "Next Events →",
        key="admin_audit_next",
        disabled=(offset + len(logs)) >= total_logs,
        use_container_width=True,
    ):
        st.session_state["admin_audit_page"] = page_idx + 1
        st.rerun()

    with st.expander("Inspect Event Metadata (Redacted)", expanded=False):
        event_ids = [int(ev["id"]) for ev in logs]
        chosen_id = st.selectbox(
            "Select Audit Event ID", options=event_ids, key="admin_audit_inspect_id"
        )
        chosen = next(ev for ev in logs if int(ev["id"]) == int(chosen_id))
        outcome_str = str(chosen.get("outcome") or "").lower()
        badge_col = (
            SEMANTIC["healthy"]
            if outcome_str == "success"
            else (SEMANTIC["critical"] if outcome_str == "denied" else SEMANTIC["warning"])
        )
        render_status_badge(outcome_str.upper() or "UNKNOWN", badge_col, prefix="Outcome")
        st.json(_redact_sensitive(chosen.get("metadata") or {}))


def render() -> None:
    apply_page_styles()
    client = get_api_client()
    render_sidebar_status(client)

    # Defense-in-depth UI check (authoritative enforcement always lives in FastAPI).
    if not is_admin():
        st.error(
            "**403 — Administrator privileges required.** "
            "This area is restricted to `admin` accounts and enforced by FastAPI."
        )
        return

    user = get_current_user() or {}
    render_page_header(
        "Administration",
        "Manage user accounts, role assignments, and review secret-redacted security audit logs.",
        eyebrow="Admin · Control Center",
        badge_text="ADMIN",
        badge_color=SEMANTIC["anomaly"],
    )

    with st.expander("Current Administrator Session", expanded=False):
        st.markdown(
            f"- **Display Name:** `{user.get('display_name') or '—'}`\n"
            f"- **Email:** `{user.get('email') or '—'}`\n"
            f"- **Role:** `{str(user.get('role') or 'user').upper()}`\n"
            f"- **Email Verified:** `{bool(user.get('email_verified'))}`"
        )

    fetch_error: ApiClientError | None = None
    try:
        loaded_users, total_users, _, _, page_size, page_idx, offset, _ = _fetch_users_state(client)
    except ApiClientError as err:
        loaded_users, total_users, page_size, page_idx, offset = [], 0, 50, 0, 0
        fetch_error = err

    # Real summary strip derived from authoritative backend data (no decorative placeholders).
    active_on_page = sum(1 for u in loaded_users if u.get("is_active"))
    inactive_on_page = sum(1 for u in loaded_users if not u.get("is_active"))
    active_admins = sum(
        1 for u in loaded_users if u.get("is_active") and str(u.get("role")).lower() == "admin"
    )
    audit_total = st.session_state.get("_admin_audit_last_total")
    page_note = f" (on page of {fmt_int(total_users)})" if total_users > len(loaded_users) else ""

    if fetch_error is None:
        render_kpi_strip(
            [
                {
                    "label": "Total Accounts",
                    "value": fmt_int(total_users),
                    "subtitle": "Matching user filter",
                    "accent_color": SEMANTIC["info"],
                },
                {
                    "label": "Active Users",
                    "value": fmt_int(active_on_page),
                    "subtitle": f"Loaded page{page_note}",
                    "accent_color": SEMANTIC["healthy"],
                },
                {
                    "label": "Active Admins",
                    "value": fmt_int(active_admins),
                    "subtitle": "Last active protected",
                    "accent_color": SEMANTIC["anomaly"],
                },
                {
                    "label": "Inactive Users",
                    "value": fmt_int(inactive_on_page),
                    "subtitle": f"Loaded page{page_note}",
                    "accent_color": SEMANTIC["idle"],
                },
                {
                    "label": "Audit Events",
                    "value": fmt_int(audit_total) if audit_total is not None else "On demand",
                    "subtitle": (
                        "Matching audit filter"
                        if audit_total is not None
                        else "Open Audit Logs tab"
                    ),
                    "accent_color": SEMANTIC["warning"],
                },
            ]
        )
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    tab_users, tab_audit = st.tabs(["User Management", "Audit Logs"])
    with tab_users:
        _render_user_management(
            client,
            user,
            users=loaded_users,
            total_users=total_users,
            page_size=page_size,
            page_idx=page_idx,
            offset=offset,
            fetch_error=fetch_error,
        )

    with tab_audit:
        _render_audit_logs(client, loaded_users)
