"""Fleet Overview view — command center KPIs, priority triage, charts, and filterable fleet."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.components.charts import (
    build_fleet_rul_bar,
    build_health_distribution_donut,
    build_rul_distribution_histogram,
)
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_non_failure_disclaimer,
    render_sidebar_status,
)
from dashboard.app.components.filters import (
    SORT_OPTIONS,
    classify_operational_status,
    derive_fleet_metrics,
    filter_and_sort_machines,
    format_operational_label,
    get_attention_machines,
    navigate_to_machine,
)
from dashboard.app.components.styles import apply_page_styles, cached_session_fetch, get_api_client
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_status_badge_row,
    render_themed_dataframe,
)
from dashboard.app.design_system.theme import get_theme_mode
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import (
    build_machine_code_map,
    fmt_int,
    fmt_number,
    fmt_threshold,
    fmt_utc,
    format_anomaly_label,
    format_health_label,
    resolve_machine_code,
    resolve_rul_thresholds,
    strip_ground_truth_fields,
)


def render() -> None:
    apply_page_styles()
    theme_mode = get_theme_mode()
    client = get_api_client()
    render_sidebar_status(client)

    render_page_header(
        "Fleet Overview",
        "Real-time equipment health summary, RUL estimates, and active early-warning alerts.",
        eyebrow="Monitor · Command Center",
        badge_text="Live REST View",
        badge_color=SEMANTIC["info"],
    )
    render_non_failure_disclaimer()

    try:
        # Short per-user TTL (5s) avoids duplicate hits across quick filter/sort reruns;
        # cleared immediately on Refresh Now, login, logout, or account switch.
        overview = cached_session_fetch("fleet_overview", client.get_overview, ttl_seconds=5.0)
        machines_resp = cached_session_fetch("fleet_machines", client.get_machines, ttl_seconds=5.0)
        alerts_resp = cached_session_fetch(
            "fleet_active_alerts",
            lambda: client.get_alerts(status="active", limit=200),
            ttl_seconds=5.0,
        )
    except ApiClientError as err:
        render_api_error(err, context="loading fleet overview")
        return

    alert_cfg_error: ApiClientError | None = None
    try:
        alert_cfg = cached_session_fetch(
            "alerts_config", client.get_alerts_config, ttl_seconds=60.0
        )
    except ApiClientError as err:
        if err.status_code == 401:
            render_api_error(err, context="loading alert thresholds")
            return
        alert_cfg = None
        alert_cfg_error = err

    healthy_min, warning_min, thresholds_fallback = resolve_rul_thresholds(alert_cfg)
    h_txt = fmt_threshold(healthy_min)
    w_txt = fmt_threshold(warning_min)

    machines = strip_ground_truth_fields(machines_resp.get("items") or [])
    code_map = build_machine_code_map(machines)
    active_alerts = alerts_resp.get("items") or []
    total_active_alerts = int(alerts_resp.get("total", len(active_alerts)))
    derived = derive_fleet_metrics(machines, active_alerts)

    # --- Primary Health KPI Strip (authoritative overview response) ---
    render_kpi_strip(
        [
            {
                "label": "Total Machines",
                "value": fmt_int(overview.get("total_machines")),
                "subtitle": f"{fmt_int(derived['reporting_machines'])} reporting telemetry",
                "accent_color": SEMANTIC["info"],
            },
            {
                "label": "Healthy",
                "value": fmt_int(overview.get("healthy")),
                "subtitle": f"Observed · RUL > {h_txt} cyc",
                "accent_color": SEMANTIC["healthy"],
            },
            {
                "label": "Warning",
                "value": fmt_int(overview.get("warning")),
                "subtitle": f"Observed · {w_txt} < RUL ≤ {h_txt}",
                "accent_color": SEMANTIC["warning"],
            },
            {
                "label": "Critical",
                "value": fmt_int(overview.get("critical")),
                "subtitle": f"Observed · RUL ≤ {w_txt} cyc",
                "accent_color": SEMANTIC["critical"],
            },
            {
                "label": "No Data / Idle",
                "value": fmt_int(overview.get("idle_no_data")),
                "subtitle": f"{derived['no_data_machines']} no data · "
                f"{derived['idle_machines']} idle",
                "accent_color": SEMANTIC["idle"],
            },
        ]
    )
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    render_kpi_strip(
        [
            {
                "label": "Reporting Sessions",
                "value": fmt_int(derived["running_machines"]),
                "subtitle": (
                    f"{derived['paused_machines']} paused · "
                    f"{derived['completed_machines']} completed"
                ),
                "accent_color": (
                    SEMANTIC["healthy"] if derived["running_machines"] else SEMANTIC["idle"]
                ),
            },
            {
                "label": "Machines w/ Alerts",
                "value": fmt_int(derived["machines_with_active_alerts"]),
                "subtitle": (
                    f"{fmt_int(overview.get('active_alerts'))} active "
                    f"({fmt_int(overview.get('critical_alerts'))} critical)"
                ),
                "accent_color": (
                    SEMANTIC["critical"]
                    if overview.get("critical_alerts", 0)
                    else SEMANTIC["warning"]
                ),
            },
            {
                "label": "Anomaly Flagged",
                "value": fmt_int(overview.get("anomaly_flagged")),
                "subtitle": "Independent detector",
                "accent_color": SEMANTIC["anomaly"],
            },
            {
                "label": "Avg Predicted RUL",
                "value": fmt_number(overview.get("avg_predicted_rul"), decimals=1, suffix=" cyc"),
                "subtitle": (
                    f"Across {overview.get('machines_with_predictions', 0)} observed machine(s)"
                ),
                "accent_color": SEMANTIC["info"],
                "mono": True,
            },
        ]
    )

    if derived["reporting_machines"] == 0:
        render_empty_state(
            "All virtual machines are currently Idle / No Data.",
            "Machines without observations are never classified as Healthy. "
            "Start a simulation run (admin) to begin ingesting telemetry.",
        )

    # --- Compact Session Status Breakdown Strip ---
    st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
    sc = derived["session_counts"]
    render_status_badge_row(
        [
            (f"Running: {sc.get('running', 0)}", SEMANTIC["healthy"]),
            (f"Paused: {sc.get('paused', 0)}", SEMANTIC["warning"]),
            (f"Completed: {sc.get('completed', 0)}", SEMANTIC["info"]),
            (f"Idle: {sc.get('idle', 0)}", SEMANTIC["idle"]),
            (f"No Data: {sc.get('no_data', 0)}", "#475569"),
        ]
    )

    if alert_cfg_error is not None:
        st.caption(
            f"Note: Could not fetch configured alert thresholds ({alert_cfg_error.code}). "
            f"Displaying fallback bounds ({h_txt}/{w_txt} cyc)."
        )
    elif thresholds_fallback:
        st.caption(
            f"Note: Backend alert thresholds were missing or invalid. "
            f"Displaying fallback bounds ({h_txt}/{w_txt} cyc)."
        )

    # --- Visualizations ---
    c_left, c_mid, c_right = st.columns([1, 1.1, 1.35])
    with c_left:
        st.plotly_chart(
            build_health_distribution_donut(overview, theme_mode=theme_mode),
            use_container_width=True,
        )
    with c_mid:
        st.plotly_chart(
            build_rul_distribution_histogram(
                machines,
                healthy_min=healthy_min,
                warning_min=warning_min,
                theme_mode=theme_mode,
            ),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            build_fleet_rul_bar(machines, max_bars=20, theme_mode=theme_mode),
            use_container_width=True,
        )

    # --- Priority Attention Queue & Recent Operational Activity ---
    col_att, col_act = st.columns([1.25, 1.0])
    with col_att:
        st.subheader("Machines Requiring Attention")
        attention = get_attention_machines(machines, limit=6)
        if not attention:
            render_empty_state(
                "No machines currently require urgent attention.",
                "Critical, warning, anomalous, or alerted machines appear here automatically.",
            )
        else:
            for m in attention:
                st_row = m.get("latest_state") or {}
                m_code = str(m["machine_code"])
                hs = str(st_row.get("health_status") or "idle_no_data")
                rul_txt = fmt_number(st_row.get("latest_predicted_rul"), 1, " cyc")
                alerts_n = int(st_row.get("active_alert_count") or 0)
                anom_txt = " · Anomaly" if st_row.get("latest_anomaly_flag") else ""
                with st.container(border=True):
                    a1, a2 = st.columns([3.0, 1.1])
                    a1.markdown(
                        f"**`{m_code}`** — {format_health_label(hs)}{anom_txt}  \n"
                        f"<span class='pdm-muted' style='font-size:0.82rem;'>"
                        f"Pred RUL: {rul_txt} · Cycle {st_row.get('current_cycle') or '—'}"
                        f"/{m['max_available_cycle']} · {alerts_n} active alert(s)</span>",
                        unsafe_allow_html=True,
                    )
                    if a2.button("Inspect", key=f"att_open_{m_code}", use_container_width=True):
                        navigate_to_machine(m_code, session_id=st_row.get("active_session_id"))

    with col_act:
        st.subheader("Recent Active Alerts")
        if total_active_alerts > len(active_alerts):
            st.caption(
                f"Showing {len(active_alerts)} of {total_active_alerts} active alert(s) "
                "(open Alerts Center for full search)."
            )
        if not active_alerts:
            render_empty_state("No active alerts.")
        else:
            alert_rows = [
                {
                    "ID": a["id"],
                    "Machine": resolve_machine_code(a.get("machine_id"), code_map),
                    "Severity": str(a["severity"]).upper(),
                    "Cycle": a["operating_cycle"],
                    "Ack": "Yes" if a.get("is_acknowledged") else "No",
                    "Created (UTC)": fmt_utc(a.get("created_at")),
                }
                for a in active_alerts[:12]
            ]
            render_themed_dataframe(
                pd.DataFrame(alert_rows), use_container_width=True, hide_index=True
            )

    # --- Fleet Summary Table with In-Memory Filtering, Sorting & Click-Through ---
    st.subheader("Virtual Machine Fleet")
    f1, f2, f3, f4 = st.columns([1.3, 1.0, 1.0, 1.25])
    search_term = f1.text_input(
        "Search Machine ID / Name",
        placeholder="e.g. FD001-E03",
        key="fleet_search_input",
    )
    status_filter = f2.selectbox(
        "Health Status",
        options=["All", "idle_no_data", "healthy", "warning", "critical"],
        format_func=lambda s: "All" if s == "All" else format_health_label(s),
        key="fleet_health_filter",
    )
    op_filter = f3.selectbox(
        "Session Status",
        options=["All", "running", "paused", "completed", "idle", "no_data", "error"],
        format_func=lambda s: "All" if s == "All" else format_operational_label(s),
        key="fleet_op_filter",
    )
    sort_by = f4.selectbox(
        "Sort By",
        options=list(SORT_OPTIONS.keys()),
        format_func=lambda k: SORT_OPTIONS[k],
        key="fleet_sort_by",
    )

    t1, t2, t3 = st.columns([1.0, 1.0, 2.5])
    anom_only = t1.checkbox("Anomaly Flagged Only", value=False, key="fleet_anom_only")
    alerts_only = t2.checkbox("With Active Alerts Only", value=False, key="fleet_alerts_only")

    filtered_machines = filter_and_sort_machines(
        machines,
        search_term=search_term,
        health_filter=status_filter,
        operational_filter=op_filter,
        anomaly_only=anom_only,
        alerts_only=alerts_only,
        sort_by=sort_by,
    )
    t3.caption(
        f"Showing **{len(filtered_machines)}** of **{len(machines)}** registered machine(s) "
        "(filtered in memory — zero extra API calls)."
    )

    if filtered_machines:
        rows = []
        for m in filtered_machines:
            state = m.get("latest_state") or {}
            cur_c = state.get("current_cycle")
            max_c = max(int(m["max_available_cycle"]), 1)
            pct = round(100.0 * int(cur_c) / max_c, 1) if cur_c is not None else 0.0
            rows.append(
                {
                    "Machine Code": m["machine_code"],
                    "Session": format_operational_label(classify_operational_status(m)),
                    "Cycle": cur_c,
                    "Max Cycle": int(m["max_available_cycle"]),
                    "Trajectory (%)": pct,
                    "Health": format_health_label(state.get("health_status")),
                    "Predicted RUL": (
                        round(float(state["latest_predicted_rul"]), 1)
                        if state.get("latest_predicted_rul") is not None
                        else None
                    ),
                    "Anomaly": format_anomaly_label(state.get("latest_anomaly_flag")),
                    "Score": (
                        round(float(state["latest_anomaly_score"]), 4)
                        if state.get("latest_anomaly_score") is not None
                        else None
                    ),
                    "Alerts": int(state.get("active_alert_count", 0)),
                    "Updated (UTC)": fmt_utc(state.get("updated_at")),
                }
            )
        render_themed_dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Trajectory (%)": st.column_config.ProgressColumn(
                    "Trajectory (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Predicted RUL": st.column_config.NumberColumn("Predicted RUL", format="%.1f"),
                "Score": st.column_config.NumberColumn("Anomaly Score", format="%.4f"),
            },
        )

        # Quick click-through navigator for any machine in the filtered set
        nav1, nav2 = st.columns([2.2, 1.0])
        filtered_codes = [str(m["machine_code"]) for m in filtered_machines]
        chosen_nav = nav1.selectbox(
            "Jump to Machine Details",
            options=filtered_codes,
            key="fleet_jump_machine",
        )
        nav2.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
        if nav2.button("Open Machine Details", key="fleet_jump_btn", use_container_width=True):
            chosen_obj = next(m for m in filtered_machines if m["machine_code"] == chosen_nav)
            navigate_to_machine(
                chosen_nav,
                session_id=(chosen_obj.get("latest_state") or {}).get("active_session_id"),
            )
    else:
        render_empty_state(
            "No machines match the current filters.",
            "Clear the search text or broaden the Health / Session status filters.",
        )
