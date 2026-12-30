"""Alerts Center view — search, grouping, severity triage, acknowledgement, and resolution."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.auth_state import is_admin, is_demo
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_sidebar_status,
)
from dashboard.app.components.filters import (
    filter_alerts,
    group_alerts_by_machine,
    navigate_to_machine,
)
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    get_api_client,
    invalidate_session_cache_keys,
)
from dashboard.app.config import get_dashboard_settings
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_status_badge,
    render_themed_dataframe,
    render_toast,
)
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import (
    build_machine_code_map,
    fmt_int,
    fmt_threshold,
    fmt_utc,
    resolve_machine_code,
    resolve_rul_thresholds,
)


def _severity_color(severity: str) -> str:
    s = severity.lower()
    if s == "critical":
        return SEMANTIC["critical"]
    if s == "warning":
        return SEMANTIC["warning"]
    return SEMANTIC["info"]


def _render_alert_card(
    alert: dict,
    *,
    code_map: dict[int, str],
    client,
    can_resolve: bool,
    key_prefix: str,
) -> None:
    aid = int(alert["id"])
    m_code = resolve_machine_code(alert.get("machine_id"), code_map)
    sev = str(alert.get("severity") or "info")
    with st.container(border=True):
        h1, h2 = st.columns([3.0, 1.45])
        with h1:
            render_status_badge(sev.upper(), _severity_color(sev))
            st.markdown(f"**#{aid} · `{m_code}` · `{alert['alert_type']}`** — {alert['title']}")
            st.write(alert["description"])
            st.caption(
                f"Cycle `{alert['operating_cycle']}` · Created "
                f"`{fmt_utc(alert.get('created_at'))}` · Acknowledged: "
                f"`{'Yes' if alert.get('is_acknowledged') else 'No'}`"
                + (
                    f" ({alert.get('acknowledgement_note')})"
                    if alert.get("acknowledgement_note")
                    else ""
                )
            )
        with h2:
            if (
                m_code
                and not m_code.startswith("ID #")
                and m_code != "—"
                and st.button(
                    f"Inspect {m_code}",
                    key=f"{key_prefix}_nav_{aid}",
                    use_container_width=True,
                )
            ):
                navigate_to_machine(m_code, session_id=alert.get("session_id"))

            if is_demo():
                st.caption("Read-only demo mode — acknowledgement disabled.")
            elif not alert.get("is_acknowledged"):
                note = st.text_input(
                    "Ack note (optional)",
                    key=f"{key_prefix}_ack_note_{aid}",
                    label_visibility="collapsed",
                    placeholder="Optional acknowledgement note",
                )
                if st.button(
                    "Acknowledge", key=f"{key_prefix}_ack_btn_{aid}", use_container_width=True
                ):
                    try:
                        client.acknowledge_alert(aid, note=note.strip() or None)
                        invalidate_session_cache_keys(
                            "fleet_overview", "fleet_machines", "fleet_active_alerts"
                        )
                        render_toast(f"Alert #{aid} acknowledged.")
                        st.success(f"Alert #{aid} acknowledged.")
                        st.rerun()
                    except ApiClientError as err:
                        render_api_error(err, context=f"acknowledging alert #{aid}")
            else:
                st.caption(f"Acked: `{fmt_utc(alert.get('acknowledged_at'))}`")

            if can_resolve:
                confirm_resolve = st.checkbox(
                    "Confirm manual resolve", key=f"{key_prefix}_confirm_res_{aid}"
                )
                if st.button(
                    "Resolve Alert",
                    key=f"{key_prefix}_res_btn_{aid}",
                    disabled=not confirm_resolve,
                    use_container_width=True,
                ):
                    try:
                        client.resolve_alert(aid)
                        invalidate_session_cache_keys(
                            "fleet_overview", "fleet_machines", "fleet_active_alerts"
                        )
                        render_toast(f"Alert #{aid} resolved.")
                        st.success(f"Alert #{aid} resolved (`manual_resolution`).")
                        st.rerun()
                    except ApiClientError as err:
                        render_api_error(err, context=f"resolving alert #{aid}")
            else:
                st.caption("Manual resolution requires `admin` role.")

        with st.expander(f"Rule Snapshot (#{aid})"):
            st.json(alert.get("rule_snapshot") or {})


def render() -> None:
    apply_page_styles()
    client = get_api_client()
    render_sidebar_status(client)

    render_page_header(
        "Alerts Center",
        "Manage deduplicated early-warning alerts, machine grouping, acknowledgements, "
        "and history.",
        eyebrow="Operations · Incident Triage",
        badge_text="Rule-Based Engine",
        badge_color=SEMANTIC["warning"],
    )
    try:
        machines = (
            cached_session_fetch("fleet_machines", client.get_machines, ttl_seconds=5.0)
        ).get("items") or []
        alert_cfg = cached_session_fetch(
            "alerts_config", client.get_alerts_config, ttl_seconds=60.0
        )
    except ApiClientError as err:
        render_api_error(err, context="loading alerts context")
        return

    healthy_min, warning_min, thresholds_fallback = resolve_rul_thresholds(alert_cfg)
    h_txt = fmt_threshold(healthy_min)
    w_txt = fmt_threshold(warning_min)

    st.caption(
        f"Anomalies never trigger Critical severity alone; only RUL thresholds ≤ {w_txt} "
        "escalate to Critical. Existing backend deduplication and cooldown rules remain "
        "authoritative."
    )
    if thresholds_fallback:
        st.caption(
            f"Note: Backend alert thresholds were missing or invalid. "
            f"Displaying fallback bounds ({h_txt}/{w_txt} cyc)."
        )

    code_map = build_machine_code_map(machines)
    machine_codes = ["All", *[str(m["machine_code"]) for m in machines]]

    with st.expander("Configured Thresholds & Rules (Read-Only Reference)", expanded=False):
        st.json(alert_cfg)
        st.caption(alert_cfg.get("disclaimer", ""))

    # --- Filters (API-backed + fast in-memory text search & grouping) ---
    f1, f2, f3, f4 = st.columns(4)
    sev_filter = f1.selectbox("Severity", options=["All", "critical", "warning", "info"])
    type_filter = f2.selectbox(
        "Alert Type", options=["All", "rul_critical", "rul_warning", "anomaly_detected"]
    )
    mach_filter = f3.selectbox("Machine", options=machine_codes)
    ack_filter = f4.selectbox("Acknowledged", options=["All", "Unacknowledged", "Acknowledged"])

    s1, s2 = st.columns([2.2, 1.0])
    search_text = s1.text_input(
        "Search alerts (machine code, ID, title, description, reason)",
        placeholder="e.g. FD001-E04 or rul_critical",
        key="alerts_search_input",
    )
    group_by_machine = s2.toggle("Group Active Alerts by Machine", value=False, key="alerts_group")

    ack_param = None if ack_filter == "All" else (ack_filter == "Acknowledged")
    can_resolve = (not get_dashboard_settings().dashboard_auth_enabled) or is_admin()

    def _fetch_alerts_for(status_value: str) -> tuple[list[dict], int]:
        resp = client.get_alerts(
            status=status_value,
            severity=None if sev_filter == "All" else sev_filter,
            alert_type=None if type_filter == "All" else type_filter,
            acknowledged=ack_param,
            machine_code=None if mach_filter == "All" else mach_filter,
            limit=500,
        )
        items = resp.get("items") or []
        total = int(resp.get("total", len(items)))
        return items, total

    try:
        raw_active, active_total = _fetch_alerts_for("active")
        active_error: ApiClientError | None = None
    except ApiClientError as err:
        raw_active, active_total = [], 0
        active_error = err

    active_alerts = filter_alerts(raw_active, code_map=code_map, search_term=search_text)

    # --- Active Alert KPI Strip ---
    is_active_truncated = active_total > len(raw_active)
    has_search = bool(search_text and search_text.strip())
    if is_active_truncated and has_search:
        active_sub = f"Search match in newest {len(raw_active)} of {fmt_int(active_total)}"
    elif is_active_truncated:
        active_sub = f"Capped: {len(raw_active)} of {fmt_int(active_total)} total"
    elif has_search:
        active_sub = f"Matched search (of {fmt_int(active_total)} total)"
    else:
        active_sub = f"Total active: {fmt_int(active_total)}"
    window_note = f" (newest {len(raw_active)})" if is_active_truncated else ""

    crit_count = sum(1 for a in active_alerts if str(a.get("severity")).lower() == "critical")
    warn_count = sum(1 for a in active_alerts if str(a.get("severity")).lower() == "warning")
    info_count = sum(1 for a in active_alerts if str(a.get("severity")).lower() == "info")
    unack_count = sum(1 for a in active_alerts if not a.get("is_acknowledged"))
    render_kpi_strip(
        [
            {
                "label": "Active Alerts",
                "value": fmt_int(len(active_alerts)),
                "subtitle": active_sub,
                "accent_color": SEMANTIC["info"],
            },
            {
                "label": "Critical",
                "value": fmt_int(crit_count),
                "subtitle": f"RUL ≤ {w_txt} cycles{window_note}",
                "accent_color": SEMANTIC["critical"],
            },
            {
                "label": "Warning",
                "value": fmt_int(warn_count),
                "subtitle": f"RUL warning or anomaly{window_note}",
                "accent_color": SEMANTIC["warning"],
            },
            {
                "label": "Info",
                "value": fmt_int(info_count),
                "subtitle": f"Informational{window_note}",
                "accent_color": SEMANTIC["info"],
            },
            {
                "label": "Unacknowledged",
                "value": fmt_int(unack_count),
                "subtitle": f"Awaiting review{window_note}",
                "accent_color": SEMANTIC["anomaly"],
            },
        ]
    )
    if is_active_truncated:
        st.warning(
            f"Showing the newest {len(raw_active)} of {fmt_int(active_total)} active alert(s). "
            "KPI counts reflect only this capped window — narrow filters by machine or severity "
            "to inspect older records."
        )
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    tab_active, tab_history = st.tabs(["Active Alerts", "Resolved History"])

    with tab_active:
        if active_error is not None:
            render_api_error(active_error, context="loading active alerts")
        elif not active_alerts:
            render_empty_state(
                "No active alerts match the selected filters.",
                "Adjust search text or severity/machine filters to broaden results.",
            )
        elif group_by_machine:
            groups = group_alerts_by_machine(active_alerts, code_map)
            for m_code, grp_alerts in groups:
                grp_crit = sum(
                    1 for x in grp_alerts if str(x.get("severity")).lower() == "critical"
                )
                grp_warn = sum(1 for x in grp_alerts if str(x.get("severity")).lower() == "warning")
                header = (
                    f"{m_code} — {len(grp_alerts)} active alert(s) "
                    f"({grp_crit} critical · {grp_warn} warning)"
                )
                with st.expander(header, expanded=grp_crit > 0 or len(groups) <= 3):
                    for alert in grp_alerts:
                        _render_alert_card(
                            alert,
                            code_map=code_map,
                            client=client,
                            can_resolve=can_resolve,
                            key_prefix=f"grp_{m_code}",
                        )
        else:
            for alert in active_alerts:
                _render_alert_card(
                    alert,
                    code_map=code_map,
                    client=client,
                    can_resolve=can_resolve,
                    key_prefix="flat",
                )

    with tab_history:
        resolved_loaded = bool(st.session_state.get("alerts_resolved_loaded", False))
        resolved_cache_key = f"alerts_resolved_{sev_filter}_{type_filter}_{ack_param}_{mach_filter}"
        hc1, hc2 = st.columns([2.2, 1.0])
        if not resolved_loaded:
            hc1.caption(
                "Resolved alert history is loaded on demand to avoid extra backend requests "
                "while triaging active alerts."
            )
            if hc2.button(
                "Load Resolved History",
                key="alerts_load_resolved_btn",
                use_container_width=True,
            ):
                st.session_state["alerts_resolved_loaded"] = True
                st.rerun()
        else:
            hc1.caption("Showing cached resolved history (15s TTL per filter combination).")
            if hc2.button(
                "Refresh Resolved History",
                key="alerts_refresh_resolved_btn",
                use_container_width=True,
            ):
                invalidate_session_cache_keys(resolved_cache_key)
                st.rerun()

            try:
                raw_resolved, resolved_total = cached_session_fetch(
                    resolved_cache_key,
                    lambda: _fetch_alerts_for("resolved"),
                    ttl_seconds=15.0,
                )
            except ApiClientError as err:
                render_api_error(err, context="loading resolved alert history")
                raw_resolved, resolved_total = [], 0

            resolved_alerts = filter_alerts(
                raw_resolved, code_map=code_map, search_term=search_text
            )
            if resolved_total > len(raw_resolved):
                st.warning(
                    f"Showing the newest {len(raw_resolved)} of {fmt_int(resolved_total)} "
                    "resolved alert(s)."
                )

            if not resolved_alerts:
                render_empty_state("No resolved alerts match the selected filters.")
            else:
                render_themed_dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ID": a["id"],
                                "Machine": resolve_machine_code(a.get("machine_id"), code_map),
                                "Type": a["alert_type"],
                                "Severity": str(a["severity"]).upper(),
                                "Trigger Cycle": a["operating_cycle"],
                                "Resolved Cycle": a.get("resolved_cycle"),
                                "Reason": a.get("resolution_reason") or "—",
                                "Acked": "Yes" if a.get("is_acknowledged") else "No",
                                "Created (UTC)": fmt_utc(a.get("created_at")),
                                "Resolved (UTC)": fmt_utc(a.get("resolved_at")),
                            }
                            for a in resolved_alerts
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
