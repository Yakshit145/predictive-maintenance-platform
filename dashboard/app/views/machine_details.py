"""Machine Details view — diagnostics, self-history comparison, manual re-run & What-If Lab."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.auth_state import is_demo
from dashboard.app.components.charts import (
    build_anomaly_score_chart,
    build_deviation_bar_chart,
    build_rul_history_chart,
)
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_non_failure_disclaimer,
    render_sidebar_status,
)
from dashboard.app.components.filters import (
    SELECTED_MACHINE_KEY,
    SELECTED_SESSION_KEY,
    compare_cycle_readings,
    compute_rul_delta,
    detect_cycle_gaps,
    navigate_to_assistant,
)
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    get_api_client,
    invalidate_session_cache_keys,
    render_anomaly_badge,
    render_health_badge,
)
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_status_badge_row,
    render_themed_dataframe,
    render_toast,
)
from dashboard.app.design_system.theme import get_theme_mode
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import (
    HEALTH_COLORS,
    fmt_number,
    fmt_utc,
    format_health_label,
    resolve_rul_thresholds,
    strip_ground_truth_fields,
)


def render() -> None:
    apply_page_styles()
    theme_mode = get_theme_mode()
    client = get_api_client()
    render_sidebar_status(client)

    try:
        machines_resp = cached_session_fetch("fleet_machines", client.get_machines, ttl_seconds=5.0)
        alert_cfg = cached_session_fetch(
            "alerts_config", client.get_alerts_config, ttl_seconds=60.0
        )
        active_models = cached_session_fetch(
            "active_models", client.get_active_models, ttl_seconds=60.0
        )
    except ApiClientError as err:
        render_page_header(
            "Machine Details",
            "Per-machine health diagnostics, telemetry history, manual re-runs, and What-If lab.",
            eyebrow="Monitor · Asset Diagnostics",
        )
        render_api_error(err, context="loading machine registry")
        return

    machines = machines_resp.get("items") or []
    if not machines:
        render_page_header("Machine Details", "Per-machine diagnostics.", eyebrow="Monitor")
        render_empty_state("No virtual machines are registered in the backend.")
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
    default_code = (
        qp_machine if qp_machine in codes else st.session_state.get(SELECTED_MACHINE_KEY, codes[0])
    )
    if default_code not in codes:
        default_code = codes[0]
    default_idx = codes.index(default_code)

    nav_prev, sel_col1, nav_next, sel_col2 = st.columns([0.45, 1.35, 0.45, 1.55])
    nav_prev.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
    if nav_prev.button(
        "◀", key="mach_prev_btn", help="Previous machine", disabled=default_idx <= 0
    ):
        new_code = codes[default_idx - 1]
        st.session_state[SELECTED_MACHINE_KEY] = new_code
        st.session_state.pop(SELECTED_SESSION_KEY, None)
        st.query_params["machine"] = new_code
        if "session" in st.query_params:
            del st.query_params["session"]
        st.rerun()

    selected_code = sel_col1.selectbox(
        "Select Virtual Machine",
        options=codes,
        index=default_idx,
        format_func=lambda c: f"{c} · {health_by_code.get(c, 'Idle / No Data')}",
    )
    if selected_code != st.session_state.get(SELECTED_MACHINE_KEY):
        st.session_state.pop(SELECTED_SESSION_KEY, None)
    st.session_state[SELECTED_MACHINE_KEY] = selected_code
    st.query_params["machine"] = selected_code

    cur_idx = codes.index(selected_code)
    nav_next.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
    if nav_next.button(
        "▶", key="mach_next_btn", help="Next machine", disabled=cur_idx >= len(codes) - 1
    ):
        new_code = codes[cur_idx + 1]
        st.session_state[SELECTED_MACHINE_KEY] = new_code
        st.session_state.pop(SELECTED_SESSION_KEY, None)
        st.query_params["machine"] = new_code
        if "session" in st.query_params:
            del st.query_params["session"]
        st.rerun()

    try:
        detail = client.get_machine_detail(selected_code)
        sessions = (client.get_machine_sessions(selected_code)).get("items") or []
    except ApiClientError as err:
        render_api_error(err, context=f"loading details for {selected_code}")
        return

    machine_info = detail.get("machine") or {}
    state = detail.get("latest_state") or {}
    active_sess_id = state.get("active_session_id")
    health_status = state.get("health_status")

    render_page_header(
        selected_code,
        (
            f"Subset {machine_info.get('subset', '—')} · "
            f"Source Engine ID {machine_info.get('source_engine_id', '—')} · "
            f"Active Session: {state.get('session_status', 'idle')}"
        ),
        eyebrow="Monitor · Asset Diagnostics",
        badge_text=format_health_label(health_status),
        badge_color=HEALTH_COLORS.get(health_status or "idle_no_data", SEMANTIC["idle"]),
    )
    render_non_failure_disclaimer()

    # Session selector (safely falls back if requested ?session= does not belong to this machine)
    session_labels = {
        s["id"]: (
            f"Run #{s['run_number']} ({s['status']}, "
            f"cycle {s['current_cycle']}/{s['max_available_cycle']})"
        )
        for s in sessions
    }
    session_ids = list(session_labels.keys())
    requested_sid = qp_session or st.session_state.get(SELECTED_SESSION_KEY)
    if requested_sid and session_ids and requested_sid not in session_ids:
        st.caption(
            "Requested session was not found for this machine; showing the latest run instead."
        )
        requested_sid = None
        if "session" in st.query_params:
            del st.query_params["session"]
    sess_default_idx = session_ids.index(requested_sid) if requested_sid in session_ids else 0

    selected_session_id = (
        sel_col2.selectbox(
            "Inspect Simulation Run",
            options=session_ids,
            index=sess_default_idx,
            format_func=lambda sid: session_labels[sid],
        )
        if session_ids
        else None
    )
    if selected_session_id:
        st.session_state[SELECTED_SESSION_KEY] = selected_session_id
        selected_sess_obj = next(s for s in sessions if s["id"] == selected_session_id)
    else:
        selected_sess_obj = None

    is_historical_run = bool(
        selected_session_id and active_sess_id and selected_session_id != active_sess_id
    )
    if is_historical_run and selected_sess_obj:
        st.info(
            f"Viewing **historical Run #{selected_sess_obj['run_number']}** "
            f"(`{selected_sess_obj['status']}`). Active machine header badges above reflect "
            "the current active session."
        )

    b1, b2, b3 = st.columns([1, 1, 0.8])
    with b1:
        render_health_badge(health_status)
    with b2:
        render_anomaly_badge(state.get("latest_anomaly_flag"))
    with b3:
        if st.button(
            "Ask Assistant",
            key=f"mach_ask_assistant_{selected_code}",
            use_container_width=True,
            help="Open AI Maintenance Assistant scoped to this machine and inspected run.",
        ):
            navigate_to_assistant(selected_code, session_id=selected_session_id)

    try:
        preds_resp = client.get_machine_predictions(
            selected_code, session_id=selected_session_id, limit=500
        )
        anoms_resp = client.get_machine_anomalies(
            selected_code, session_id=selected_session_id, limit=500
        )
        alerts_resp = client.get_alerts(
            machine_code=selected_code, session_id=selected_session_id, limit=200
        )
        readings_resp = client.get_machine_readings(selected_code, session_id=selected_session_id)
    except ApiClientError as err:
        render_api_error(err, context="loading machine history")
        return

    predictions = strip_ground_truth_fields(preds_resp.get("items") or [])
    anomalies = strip_ground_truth_fields(anoms_resp.get("items") or [])
    machine_alerts = alerts_resp.get("items") or []
    readings = strip_ground_truth_fields(readings_resp.get("items") or [])

    rul_delta = compute_rul_delta(predictions)
    rul_sub = (
        f"Trend: {rul_delta:+.1f} cyc vs prev"
        if rul_delta is not None
        else "Model estimate (non-failure)"
    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    render_kpi_strip(
        [
            {
                "label": "Predicted RUL (Est.)",
                "value": fmt_number(state.get("latest_predicted_rul"), decimals=1, suffix=" cyc"),
                "subtitle": rul_sub,
                "accent_color": HEALTH_COLORS.get(health_status or "idle_no_data"),
                "mono": True,
            },
            {
                "label": "Observed Cycle / Max",
                "value": (
                    f"{state.get('current_cycle') if state.get('current_cycle') is not None else '—'}"  # noqa: E501
                    f" / {machine_info.get('max_available_cycle', '—')}"
                ),
                "subtitle": f"{len(readings)} obs in selected run",
                "accent_color": SEMANTIC["info"],
                "mono": True,
            },
            {
                "label": "Anomaly Score (Est.)",
                "value": fmt_number(state.get("latest_anomaly_score"), decimals=4),
                "subtitle": f"Auto streak: {state.get('consecutive_anomaly_count', 0)}",
                "accent_color": SEMANTIC["anomaly"],
                "mono": True,
            },
            {
                "label": "Active Alerts",
                "value": str(state.get("active_alert_count", 0)),
                "subtitle": f"{len(machine_alerts)} total in selected run",
                "accent_color": SEMANTIC["warning"],
            },
        ]
    )

    # Alert severity breakdown for selected session
    if machine_alerts:
        crit_n = sum(
            1
            for a in machine_alerts
            if a.get("status") == "active" and str(a.get("severity")).lower() == "critical"
        )
        warn_n = sum(
            1
            for a in machine_alerts
            if a.get("status") == "active" and str(a.get("severity")).lower() == "warning"
        )
        res_n = sum(1 for a in machine_alerts if a.get("status") == "resolved")
        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        render_status_badge_row(
            [
                (f"Run Critical Active: {crit_n}", SEMANTIC["critical"]),
                (f"Run Warning Active: {warn_n}", SEMANTIC["warning"]),
                (f"Run Resolved: {res_n}", SEMANTIC["idle"]),
            ]
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    tab_diag, tab_hist, tab_tools = st.tabs(
        [
            "Health & Anomaly Diagnostics",
            f"History ({len(predictions)} pred · {len(machine_alerts)} alert · "
            f"{len(readings)} obs)",
            "Manual & What-If",
        ]
    )

    # Pick latest reading from the *selected* session (not stale active-session snapshot).
    session_latest_reading = readings[-1] if readings else None

    with tab_diag:
        gaps = detect_cycle_gaps(readings)
        if gaps:
            gap_str = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in gaps[:5])
            st.warning(
                f"Observed telemetry contains missing cycle gap(s): `{gap_str}`. "
                "Charts leave gaps uninterpolated."
            )

        healthy_min, warning_min, _ = resolve_rul_thresholds(alert_cfg)
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                build_rul_history_chart(
                    predictions,
                    healthy_min=healthy_min,
                    warning_min=warning_min,
                    title="Predicted RUL (Model Estimate Over Cycles)",
                    theme_mode=theme_mode,
                ),
                use_container_width=True,
            )
        with ch2:
            st.plotly_chart(
                build_anomaly_score_chart(
                    anomalies,
                    title="Anomaly Score (Model Estimate — Higher = More Anomalous)",
                    theme_mode=theme_mode,
                ),
                use_container_width=True,
            )

        if anomalies:
            latest_anom = anomalies[0]
            with st.expander("Latest Anomaly Explanation (Top Sensor Deviations)", expanded=False):
                st.caption(
                    f"Cycle `{latest_anom['cycle']}` · "
                    f"Score `{latest_anom['anomaly_score']:.4f}` · "
                    f"Threshold `{latest_anom['threshold_used']:.4f}` · Univariate z-score proxy "
                    "(not TreeSHAP attribution)."
                )
                devs = latest_anom.get("top_deviations") or []
                st.plotly_chart(
                    build_deviation_bar_chart(devs, theme_mode=theme_mode),
                    use_container_width=True,
                )
                if devs:
                    render_themed_dataframe(
                        pd.DataFrame(devs), use_container_width=True, hide_index=True
                    )

        st.subheader("Self-History Sensor Comparison (Selected Run)")
        st.caption(
            "Compare two actual observed cycles from this same machine and run. Sensor units "
            "differ and are anonymized in FD001 (`sensor_1`..`sensor_21`)—deltas are per-sensor."
        )
        if len(readings) < 2:
            render_empty_state(
                "At least 2 observed cycles are required to compare historical observations."
            )
        else:
            avail_cycles = [int(r["cycle"]) for r in readings]
            cc1, cc2, cc3 = st.columns([1.0, 1.0, 1.8])
            base_cycle = cc1.selectbox(
                "Baseline Cycle (Older)",
                options=avail_cycles[:-1],
                index=0,
                key=f"cmp_base_{selected_code}_{selected_session_id}",
            )
            target_cycle = cc2.selectbox(
                "Compare Cycle (Newer)",
                options=[c for c in avail_cycles if c > base_cycle],
                index=len([c for c in avail_cycles if c > base_cycle]) - 1,
                key=f"cmp_target_{selected_code}_{selected_session_id}",
            )
            all_sensors = [f"sensor_{i}" for i in range(1, 22)]
            cmp_sensors = cc3.multiselect(
                "Sensors to Compare",
                options=all_sensors,
                default=["sensor_2", "sensor_4", "sensor_7", "sensor_11", "sensor_12"],
                key=f"cmp_sensors_{selected_code}",
            )
            if cmp_sensors:
                r_old = next(r for r in readings if int(r["cycle"]) == base_cycle)
                r_new = next(r for r in readings if int(r["cycle"]) == target_cycle)
                render_themed_dataframe(
                    pd.DataFrame(compare_cycle_readings(r_old, r_new, cmp_sensors)),
                    use_container_width=True,
                    hide_index=True,
                )

        run_lbl = f"Run #{selected_sess_obj['run_number']}" if selected_sess_obj else "Selected Run"
        st.subheader(f"Latest Observed Reading Snapshot ({run_lbl})")
        if session_latest_reading is None:
            render_empty_state("No sensor observations ingested in the selected session yet.")
        else:
            s_cols = session_latest_reading.get("sensors") or {}
            snap_rows = [
                {"Field": "op_setting_1", "Value": session_latest_reading["op_setting_1"]},
                {"Field": "op_setting_2", "Value": session_latest_reading["op_setting_2"]},
                {"Field": "op_setting_3", "Value": session_latest_reading["op_setting_3"]},
                *[
                    {"Field": k, "Value": v}
                    for k, v in sorted(s_cols.items(), key=lambda kv: int(kv[0].split("_")[1]))
                ],
            ]
            st.caption(
                f"Observed Cycle `{session_latest_reading.get('cycle', '—')}` · "
                f"Source `{session_latest_reading.get('source', '—')}` · "
                f"Ingested `{fmt_utc(session_latest_reading.get('ingested_at'))}`"
            )
            render_themed_dataframe(
                pd.DataFrame(snap_rows), use_container_width=True, hide_index=True, height=260
            )

    with tab_hist:
        sub_pred, sub_alerts, sub_obs = st.tabs(
            [
                f"Predictions ({len(predictions)})",
                f"Alerts ({len(machine_alerts)})",
                f"Observed Readings ({len(readings)})",
            ]
        )
        with sub_pred:
            if not predictions:
                render_empty_state("No predictions for this session.")
            else:
                render_themed_dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Cycle": p["cycle"],
                                "Predicted RUL": round(float(p["predicted_rul"]), 2),
                                "Health (Est.)": p["health_status"],
                                "Trigger": p["trigger_type"],
                                "Model": p.get("model_version") or p["model_version_id"],
                                "Created (UTC)": fmt_utc(p.get("created_at")),
                            }
                            for p in predictions
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        with sub_alerts:
            if not machine_alerts:
                render_empty_state("No alerts recorded for this machine/session.")
            else:
                render_themed_dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ID": a["id"],
                                "Type": a["alert_type"],
                                "Severity": str(a["severity"]).upper(),
                                "Status": a["status"],
                                "Cycle": a["operating_cycle"],
                                "Ack": "Yes" if a["is_acknowledged"] else "No",
                                "Resolution Reason": a.get("resolution_reason") or "—",
                                "Created (UTC)": fmt_utc(a.get("created_at")),
                            }
                            for a in machine_alerts
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        with sub_obs:
            if not readings:
                render_empty_state("No readings ingested for this session.")
            else:
                flat_r = [
                    {
                        "cycle": r["cycle"],
                        "op_setting_1": r["op_setting_1"],
                        "op_setting_2": r["op_setting_2"],
                        "op_setting_3": r["op_setting_3"],
                        **(r.get("sensors") or {}),
                    }
                    for r in readings
                ]
                render_themed_dataframe(
                    pd.DataFrame(flat_r), use_container_width=True, hide_index=True
                )

    with tab_tools:
        with st.container(border=True):
            st.subheader("Manual Prediction Re-run")
            st.caption(
                "Persists a `manual_rerun` prediction on the latest reading. By default this "
                "does NOT alter alerts or advance the automatic anomaly streak."
            )
            if is_demo():
                st.info(
                    "Read-only demo mode: persistent manual re-runs are disabled. "
                    "Use the non-persistent What-If Prediction Lab below."
                )
            else:
                eval_alerts_opt = st.checkbox(
                    "Also evaluate alerts (explicit override)", value=False
                )
                if st.button("Re-run Prediction on Latest Reading", key="manual_rerun_btn"):
                    try:
                        with st.spinner("Running backend inference..."):
                            res = client.manual_predict(
                                selected_code,
                                session_id=selected_session_id,
                                evaluate_alerts=eval_alerts_opt,
                            )
                        invalidate_session_cache_keys(
                            "fleet_overview", "fleet_machines", "fleet_active_alerts"
                        )
                        msg = (
                            f"Re-run persisted for cycle {res['prediction']['cycle']}: "
                            f"RUL = {res['prediction']['predicted_rul']:.1f} cycles, "
                            f"anomaly = {res['anomaly']['is_anomaly']}."
                        )
                        st.success(msg)
                        render_toast(msg)
                        st.rerun()
                    except ApiClientError as err:
                        render_api_error(err, context="running manual prediction")

        with st.container(border=True):
            st.subheader("What-If Prediction Lab (Read-Only, Non-Persistent)")
            rul_feat_cfg = (active_models.get("rul_model") or {}).get("feature_config") or {}
            needs_temp = bool(rul_feat_cfg.get("requires_temporal_history"))
            window_sz = int(rul_feat_cfg.get("window_size") or 1)
            st.caption(
                f"Active RUL model requires temporal history: `{needs_temp}` "
                f"(window size `{window_sz}`). Results are never persisted or included in "
                "evaluation metrics."
            )

            defaults_source = session_latest_reading or {
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {f"sensor_{i}": 0.0 for i in range(1, 22)},
            }
            use_ctx = False
            allow_approx = False
            if needs_temp:
                use_ctx = st.checkbox(
                    "Attach genuine read-only prior history from selected machine/session",
                    value=True,
                )
                if not use_ctx:
                    allow_approx = st.checkbox(
                        "Allow single-observation approximation (accuracy warning)",
                        value=False,
                    )

            with st.form("what_if_form"):
                st.caption("Operating Settings")
                oc1, oc2, oc3 = st.columns(3)
                op1 = oc1.number_input(
                    "op_setting_1", value=float(defaults_source["op_setting_1"]), format="%.4f"
                )
                op2 = oc2.number_input(
                    "op_setting_2", value=float(defaults_source["op_setting_2"]), format="%.4f"
                )
                op3 = oc3.number_input(
                    "op_setting_3", value=float(defaults_source["op_setting_3"]), format="%.4f"
                )
                st.caption("Sensor Inputs (`sensor_1`..`sensor_21`)")
                sensor_inputs: dict[str, float] = {}
                cols = st.columns(4)
                for i in range(1, 22):
                    key = f"sensor_{i}"
                    default_val = float((defaults_source.get("sensors") or {}).get(key, 0.0))
                    sensor_inputs[key] = cols[(i - 1) % 4].number_input(
                        key, value=default_val, format="%.4f"
                    )
                submitted = st.form_submit_button(
                    "Run Read-Only What-If Prediction", type="primary"
                )

            if submitted:
                payload = {
                    "subset": machine_info.get("subset", "FD001"),
                    "op_setting_1": op1,
                    "op_setting_2": op2,
                    "op_setting_3": op3,
                    "sensors": sensor_inputs,
                    "allow_approximation": allow_approx,
                }
                if use_ctx and selected_session_id:
                    payload["context_machine_code"] = selected_code
                    payload["context_session_id"] = selected_session_id
                try:
                    with st.spinner("Computing read-only what-if estimate..."):
                        wres = client.what_if_predict(payload)
                    if wres.get("is_approximation") and wres.get("warning"):
                        st.warning(wres["warning"])
                    st.success(
                        f"What-If Estimate (not persisted): RUL = {wres['predicted_rul']:.1f} cyc "
                        f"· Health = {wres['provisional_health_status']} · "
                        f"Anomaly = {wres['anomaly_flag']} (score {wres['anomaly_score']:.4f}) · "
                        f"Mode = `{wres['inference_mode']}`"
                    )
                except ApiClientError as err:
                    render_api_error(err, context="running what-if prediction")
