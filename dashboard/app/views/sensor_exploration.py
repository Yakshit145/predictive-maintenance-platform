"""Sensor Exploration view — faceted independent-axis trends, cycle range, and diagnostics."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.components.charts import (
    build_correlation_heatmap,
    build_deviation_bar_chart,
    build_faceted_sensor_chart,
    build_standardized_sensor_overlay_chart,
)
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_sidebar_status,
)
from dashboard.app.components.filters import (
    compute_early_late_summary,
    detect_cycle_gaps,
    insert_gap_nans,
)
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    get_api_client,
)
from dashboard.app.design_system.charts import apply_chart_theme
from dashboard.app.design_system.components import (
    render_page_header,
    render_themed_dataframe,
)
from dashboard.app.design_system.theme import get_theme_mode
from dashboard.app.formatting import sort_by_cycle_ascending, strip_ground_truth_fields


def render() -> None:
    apply_page_styles()
    theme_mode = get_theme_mode()
    client = get_api_client()
    render_sidebar_status(client)

    render_page_header(
        "Sensor Exploration",
        "Inspect observed sensor trajectories with independent axes, cycle-range slicing, "
        "Spearman correlations, and anomaly deviations (sensor_1..sensor_21 only).",
        eyebrow="Monitor · Telemetry Analytics",
    )
    st.markdown(
        "<div class='pdm-scope-note'><strong>MEASUREMENT INTEGRITY:</strong> "
        "NASA C-MAPSS FD001 sensors are anonymized without physical unit labels. Multi-sensor "
        "plots default to independent y-axes; missing observations are never interpolated.</div>",
        unsafe_allow_html=True,
    )

    try:
        machines = (
            cached_session_fetch("fleet_machines", client.get_machines, ttl_seconds=5.0)
        ).get("items") or []
        active_models = cached_session_fetch(
            "active_models", client.get_active_models, ttl_seconds=60.0
        )
    except ApiClientError as err:
        render_api_error(err, context="loading sensor exploration context")
        return

    if not machines:
        render_empty_state("No virtual machines registered.")
        return

    all_sensors = [f"sensor_{i}" for i in range(1, 22)]
    base_cols = ((active_models.get("anomaly_model") or {}).get("feature_config") or {}).get(
        "base_columns"
    ) or []
    default_sensors = [c for c in base_cols if c in all_sensors][:4] or [
        "sensor_2",
        "sensor_4",
        "sensor_7",
        "sensor_11",
    ]
    default_cmp_sensor = default_sensors[0]

    codes = [str(m["machine_code"]) for m in machines]
    c1, c2, c3 = st.columns([1.1, 1.8, 1.1])
    selected_code = c1.selectbox("Primary Machine", options=codes, key="exp_primary_machine")
    selected_sensors = c2.multiselect(
        "Sensors to Plot",
        options=all_sensors,
        default=default_sensors,
        key="exp_selected_sensors",
    )

    try:
        sessions_resp = cached_session_fetch(
            f"exp_sessions_{selected_code}",
            lambda: client.get_machine_sessions(selected_code),
            ttl_seconds=15.0,
        )
        sessions = sessions_resp.get("items") or []
        session_labels = {
            s["id"]: f"Run #{s['run_number']} ({s['status']}, cycle {s['current_cycle']})"
            for s in sessions
        }
        selected_session_id = (
            c3.selectbox(
                "Session",
                options=list(session_labels.keys()),
                format_func=lambda sid: session_labels[sid],
                key="exp_session_id",
            )
            if session_labels
            else None
        )
        # Per-user short TTL cache prevents redundant downloads while adjusting cycle slider
        # or toggling plot mode (cleared on Refresh Now / login / logout).
        raw_readings_resp = cached_session_fetch(
            f"exp_readings_{selected_code}_{selected_session_id or 'latest'}",
            lambda: client.get_machine_readings(selected_code, session_id=selected_session_id),
            ttl_seconds=10.0,
        )
        readings = sort_by_cycle_ascending(
            strip_ground_truth_fields(raw_readings_resp.get("items") or [])
        )
    except ApiClientError as err:
        render_api_error(err, context=f"loading readings for {selected_code}")
        return

    # --- Cycle-Range Filter (in-memory slice; zero extra API requests) & Plot Mode ---
    mode_col, range_col = st.columns([1.3, 2.0])
    chart_mode = mode_col.radio(
        "Multi-Sensor Display Mode",
        options=["faceted", "zscore"],
        format_func=lambda m: (
            "Independent Axes (Recommended)"
            if m == "faceted"
            else "Standardized Overlay (Unitless Z-Score)"
        ),
        horizontal=True,
        key="exp_chart_mode",
    )

    if readings:
        min_cyc = int(readings[0]["cycle"])
        max_cyc = int(readings[-1]["cycle"])
        if min_cyc < max_cyc:
            c_start, c_end = range_col.slider(
                "Operating Cycle Range (in-memory filter)",
                min_value=min_cyc,
                max_value=max_cyc,
                value=(min_cyc, max_cyc),
                key=f"exp_range_{selected_code}_{selected_session_id}",
            )
            filtered_readings = [r for r in readings if c_start <= int(r["cycle"]) <= c_end]
        else:
            range_col.caption(f"Single observed cycle available: `{min_cyc}`")
            filtered_readings = readings
    else:
        filtered_readings = []

    gaps = detect_cycle_gaps(filtered_readings)
    if gaps:
        gap_txt = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in gaps[:6])
        st.warning(
            f"Missing cycle gap(s) detected in selected range: `{gap_txt}`. "
            "Lines are broken at gaps (no interpolation)."
        )

    if chart_mode == "zscore":
        fig_z, skipped = build_standardized_sensor_overlay_chart(
            filtered_readings,
            selected_sensors,
            title=f"{selected_code} — Unitless Z-Score Overlay (Session Mean/Std)",
            theme_mode=theme_mode,
        )
        st.plotly_chart(fig_z, use_container_width=True)
        if skipped:
            st.caption(
                "Skipped constant or insufficient-sample sensor(s) in z-score overlay: "
                f"`{', '.join(skipped)}`"
            )
    else:
        st.plotly_chart(
            build_faceted_sensor_chart(
                filtered_readings,
                selected_sensors,
                title=f"{selected_code} — Observed Sensor Trends (Independent Y-Axes)",
                theme_mode=theme_mode,
            ),
            use_container_width=True,
        )

    # --- Within-Machine Early vs Late Window Summary ---
    if len(filtered_readings) >= 2 and selected_sensors:
        with st.expander("Time-Window Comparison: Early (First 25%) vs Late (Last 25%)", False):
            st.caption(
                "Compares the earliest and latest quarter of the selected cycle range on this "
                "same machine/session (units remain anonymized per sensor)."
            )
            render_themed_dataframe(
                pd.DataFrame(compute_early_late_summary(filtered_readings, selected_sensors)),
                use_container_width=True,
                hide_index=True,
            )

    # --- Cross-Machine Single-Sensor Comparison ---
    st.subheader("Cross-Machine Single-Sensor Comparison")
    st.caption(
        "Compares one sensor at a time (shared sensor index) using each machine's latest session."
    )
    o1, o2 = st.columns([2, 1])
    compare_codes = o1.multiselect(
        "Compare Machines (up to 5)",
        options=codes,
        default=[selected_code],
        max_selections=5,
        key="exp_compare_codes",
    )
    compare_sensor = o2.selectbox(
        "Comparison Sensor",
        options=all_sensors,
        index=all_sensors.index(default_cmp_sensor),
        key="exp_compare_sensor",
    )
    if compare_codes:
        fig = go.Figure()
        failed_machines: list[tuple[str, ApiClientError]] = []
        loaded_sessions: list[str] = []
        for mc in compare_codes:
            try:
                mc_resp = cached_session_fetch(
                    f"exp_readings_{mc}_latest",
                    lambda code=mc: client.get_machine_readings(code),
                    ttl_seconds=10.0,
                )
                mc_sid = mc_resp.get("session_id")
                short_sid = str(mc_sid)[:8] if mc_sid else "latest"
                trace_label = f"{mc} ({short_sid})"
                mc_readings = sort_by_cycle_ascending(
                    strip_ground_truth_fields(mc_resp.get("items") or [])
                )
                if mc_readings:
                    loaded_sessions.append(f"`{mc}` → `{mc_sid or 'latest'}`")
                    c_raw = [int(r["cycle"]) for r in mc_readings]
                    v_raw = [(r.get("sensors") or {}).get(compare_sensor) for r in mc_readings]
                    xs, ys = insert_gap_nans(c_raw, v_raw)
                    fig.add_trace(
                        go.Scatter(
                            x=xs,
                            y=ys,
                            mode="lines",
                            connectgaps=False,
                            name=trace_label,
                            line={"width": 2},
                            hovertemplate=(
                                f"{trace_label} | Cycle %{{x}}: %{{y:.4f}}<extra></extra>"
                            ),
                        )
                    )
            except ApiClientError as err:
                if err.status_code == 401:
                    render_api_error(err, context=f"loading comparison readings for {mc}")
                    return
                failed_machines.append((mc, err))
        if failed_machines:
            failed_summary = ", ".join(
                f"`{mc}` ({err.code or f'HTTP {err.status_code}'})" for mc, err in failed_machines
            )
            st.warning(
                f"Failed to load comparison readings for: {failed_summary}. "
                "Those machine(s) are omitted from the chart rather than silently skipped."
            )
        if fig.data:
            apply_chart_theme(
                fig,
                theme_mode,
                title=f"Cross-Machine Comparison — {compare_sensor} (Observed)",
                height=340,
                xaxis_title="Operating Cycle",
                yaxis_title=f"{compare_sensor} (raw observed value)",
            )
            st.plotly_chart(fig, use_container_width=True)
            if loaded_sessions:
                st.caption(f"Loaded session IDs: {' · '.join(loaded_sessions)}")
        elif not failed_machines:
            render_empty_state(
                f"No observations available yet for {compare_sensor} across selected machine(s)."
            )
        else:
            render_empty_state(
                "Unable to render cross-machine comparison.",
                "All selected machine requests failed. Review the warning above and retry.",
            )

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Sensor Correlations")
        try:
            corr = cached_session_fetch(
                f"exp_corr_{selected_code}_{selected_session_id or 'latest'}",
                lambda: client.get_machine_correlations(
                    selected_code, session_id=selected_session_id
                ),
                ttl_seconds=15.0,
            )
            st.plotly_chart(
                build_correlation_heatmap(corr, theme_mode=theme_mode),
                use_container_width=True,
            )
            omitted = corr.get("constant_sensors_omitted") or []
            if omitted:
                st.caption(f"Constant sensors omitted from heatmap: `{', '.join(omitted)}`")
        except ApiClientError as err:
            if err.code == "insufficient_samples":
                render_empty_state(
                    "At least 2 sensor observations are required to compute Spearman correlations."
                )
            else:
                render_api_error(err, context="computing sensor correlations")

    with right:
        st.subheader("Anomaly Sensor Deviations")
        try:
            anoms_resp = cached_session_fetch(
                f"exp_anoms_{selected_code}_{selected_session_id or 'latest'}",
                lambda: client.get_machine_anomalies(
                    selected_code, session_id=selected_session_id, only_flagged=True
                ),
                ttl_seconds=10.0,
            )
            anoms = strip_ground_truth_fields(anoms_resp.get("items") or [])
        except ApiClientError as err:
            render_api_error(err, context="loading flagged anomalies")
            anoms = []

        if not anoms:
            render_empty_state("No flagged anomalies recorded for this session.")
        else:
            labels = {
                a[
                    "id"
                ]: f"Cycle {a['cycle']} — score {a['anomaly_score']:.4f} ({a['trigger_type']})"
                for a in anoms
            }
            chosen_id = st.selectbox(
                "Select Flagged Observation",
                options=list(labels.keys()),
                format_func=lambda aid: labels[aid],
                key="exp_anom_obs",
            )
            chosen = next(a for a in anoms if a["id"] == chosen_id)
            devs = chosen.get("top_deviations") or []
            st.plotly_chart(
                build_deviation_bar_chart(devs, theme_mode=theme_mode),
                use_container_width=True,
            )
            if devs:
                render_themed_dataframe(
                    pd.DataFrame(devs), use_container_width=True, hide_index=True
                )
            st.caption("Univariate z-scores relative to healthy training baseline (not TreeSHAP).")
