"""Live Monitoring view — controlled auto-refresh telemetry with zero ground-truth RUL."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.components.charts import build_anomaly_score_chart, build_rul_history_chart
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_sidebar_status,
)
from dashboard.app.components.filters import compute_rul_delta, navigate_to_machine
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    get_api_client,
)
from dashboard.app.config import get_dashboard_settings
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_themed_dataframe,
)
from dashboard.app.design_system.theme import get_theme_mode
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import (
    fmt_int,
    fmt_number,
    fmt_utc,
    format_anomaly_label,
    format_health_label,
    resolve_rul_thresholds,
    strip_ground_truth_fields,
)


def render() -> None:
    apply_page_styles()
    theme_mode = get_theme_mode()
    client = get_api_client()
    settings = get_dashboard_settings()
    render_sidebar_status(client)

    render_page_header(
        "Live Monitoring",
        "Streaming sensor observations, model RUL estimates, and anomaly scores over REST.",
        eyebrow="Monitor · Telemetry Stream",
        badge_text="Zero Ground-Truth RUL",
        badge_color=SEMANTIC["healthy"],
    )
    st.markdown(
        "<div class='pdm-scope-note'><strong>DATA SOURCE SEPARATION:</strong> "
        "Tables labeled <em>Observed Readings</em> show actual ingested sensor telemetry. "
        "RUL and anomaly values are <em>Model Estimates</em>—ground-truth RUL labels are "
        "strictly excluded from live monitoring.</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.1, 1.1, 1.4])
    auto_refresh = c1.toggle("Enable Auto-Refresh", value=False, key="live_auto_refresh")
    refresh_options = [2, 3, 5, 10, 15, 30]
    refresh_s = c2.selectbox(
        "Refresh Interval (seconds)",
        options=refresh_options,
        index=(
            refresh_options.index(settings.dashboard_default_refresh_s)
            if settings.dashboard_default_refresh_s in refresh_options
            else 1
        ),
        key="live_refresh_s",
        help="Controlled polling interval to avoid unnecessary backend load.",
    )
    c3.caption(
        f"Mode: `{'Polling every ' + str(refresh_s) + 's' if auto_refresh else 'Manual snapshot'}`"
    )

    def _render_live_panel() -> None:
        try:
            # Never cache live telemetry responses across polls.
            overview = client.get_overview()
            sessions = (client.get_simulator_sessions(active_only=True)).get("items") or []
            machines = strip_ground_truth_fields((client.get_machines()).get("items") or [])
            alert_cfg = cached_session_fetch(
                "alerts_config", client.get_alerts_config, ttl_seconds=60.0
            )
        except ApiClientError as err:
            render_api_error(err, context="refreshing live telemetry")
            return
        synced_at = datetime.now(UTC).strftime("%H:%M:%S UTC")

        running_count = sum(1 for s in sessions if s.get("status") == "running")
        paused_count = sum(1 for s in sessions if s.get("status") == "paused")
        render_kpi_strip(
            [
                {
                    "label": "Running Sessions",
                    "value": fmt_int(running_count),
                    "subtitle": f"{paused_count} paused",
                    "accent_color": SEMANTIC["healthy"] if running_count else SEMANTIC["idle"],
                },
                {
                    "label": "Warning / Critical",
                    "value": f"{overview.get('warning', 0)} / {overview.get('critical', 0)}",
                    "subtitle": "Model health estimates",
                    "accent_color": (
                        SEMANTIC["critical"] if overview.get("critical", 0) else SEMANTIC["warning"]
                    ),
                },
                {
                    "label": "Anomaly Flagged",
                    "value": fmt_int(overview.get("anomaly_flagged")),
                    "subtitle": "Independent detector",
                    "accent_color": SEMANTIC["anomaly"],
                },
                {
                    "label": "Last Synced",
                    "value": synced_at,
                    "subtitle": (f"{overview.get('active_alerts', 0)} active alert(s)"),
                    "accent_color": SEMANTIC["info"],
                    "mono": True,
                },
            ]
        )

        state_by_code = {m["machine_code"]: (m.get("latest_state") or {}) for m in machines}
        active_rows = []
        for s in sessions:
            if s.get("status") not in ("running", "paused"):
                continue
            code = s.get("machine_code") or f"ID #{s['machine_id']}"
            st_row = state_by_code.get(code, {})
            active_rows.append(
                {
                    "Machine": code,
                    "Session Status": s["status"],
                    "Cycle": f"{s['current_cycle']} / {s['max_available_cycle']}",
                    "Interval (ms)": s["interval_ms"],
                    "Health (Est.)": format_health_label(st_row.get("health_status")),
                    "Predicted RUL": fmt_number(st_row.get("latest_predicted_rul"), decimals=1),
                    "Anomaly (Est.)": format_anomaly_label(st_row.get("latest_anomaly_flag")),
                    "Anomaly Score": fmt_number(st_row.get("latest_anomaly_score"), decimals=4),
                    "Active Alerts": int(st_row.get("active_alert_count", 0)),
                    "Last Tick (UTC)": fmt_utc(s.get("last_tick_at")),
                    "session_id": s["id"],
                }
            )

        st.subheader("Active Streams (Running & Paused)")
        sf1, sf2 = st.columns([1.4, 1.0])
        stream_search = sf1.text_input(
            "Filter active streams by machine code",
            placeholder="e.g. FD001-E01",
            key="live_stream_search",
        )
        stream_status = sf2.selectbox(
            "Stream Status",
            options=["All", "running", "paused"],
            key="live_stream_status",
        )
        filtered_streams = [
            r
            for r in active_rows
            if (not stream_search or stream_search.lower() in r["Machine"].lower())
            and (stream_status == "All" or r["Session Status"] == stream_status)
        ]

        if filtered_streams:
            display_rows = [
                {k: v for k, v in r.items() if k != "session_id"} for r in filtered_streams
            ]
            render_themed_dataframe(
                pd.DataFrame(display_rows), use_container_width=True, hide_index=True
            )
        elif active_rows:
            render_empty_state("No active streams match the current filter.")
        else:
            render_empty_state(
                "No running or paused simulation sessions right now.",
                "Start a machine in Simulation Control (admin) to begin live telemetry streaming.",
            )

        codes = [str(m["machine_code"]) for m in machines]
        if not codes:
            return

        # Preserve operator's selected focus machine across auto-refresh ticks.
        prev_focus = st.session_state.get("live_focus_machine")
        default_code = (
            prev_focus
            if prev_focus in codes
            else (
                filtered_streams[0]["Machine"]
                if filtered_streams and filtered_streams[0]["Machine"] in codes
                else codes[0]
            )
        )
        fc1, fc2 = st.columns([2.2, 1.0])
        focus_code = fc1.selectbox(
            "Focus Machine",
            options=codes,
            index=codes.index(default_code),
            key="live_focus_machine",
        )
        fc2.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
        focus_state = state_by_code.get(focus_code, {})
        focus_session_id = focus_state.get("active_session_id")
        if fc2.button(
            "Open Machine Details", key="live_open_details_btn", use_container_width=True
        ):
            navigate_to_machine(focus_code, session_id=focus_session_id)

        try:
            preds_resp = client.get_machine_predictions(
                focus_code, session_id=focus_session_id, limit=300
            )
            anoms_resp = client.get_machine_anomalies(
                focus_code, session_id=focus_session_id, limit=300
            )
            readings_resp = client.get_machine_readings(focus_code, session_id=focus_session_id)
        except ApiClientError as err:
            render_api_error(err, context=f"loading live stream for {focus_code}")
            return

        preds = strip_ground_truth_fields(preds_resp.get("items") or [])
        anoms = strip_ground_truth_fields(anoms_resp.get("items") or [])
        readings = strip_ground_truth_fields(readings_resp.get("items") or [])

        preds_total = int(preds_resp.get("total", len(preds)))
        anoms_total = int(anoms_resp.get("total", len(anoms)))
        readings_total = int(readings_resp.get("total", len(readings)))
        truncation_notes: list[str] = []
        if preds_total > len(preds):
            truncation_notes.append(f"predictions ({len(preds)} of {preds_total})")
        if anoms_total > len(anoms):
            truncation_notes.append(f"anomalies ({len(anoms)} of {anoms_total})")
        if readings_total > len(readings):
            truncation_notes.append(f"readings ({len(readings)} of {readings_total})")
        if truncation_notes:
            st.warning(
                f"History truncated for `{focus_code}`: showing "
                f"{', '.join(truncation_notes)}. Open Machine Details for fuller history."
            )

        readings_sub = (
            f"Showing {len(readings)} of {readings_total} readings"
            if readings_total > len(readings)
            else f"Observed reading count: {len(readings)}"
        )

        rul_delta = compute_rul_delta(preds)
        delta_txt = (
            f"{rul_delta:+.1f} cyc vs prev cycle"
            if rul_delta is not None
            else "Needs ≥2 cycles for trend"
        )
        render_kpi_strip(
            [
                {
                    "label": f"{focus_code} · Current Cycle",
                    "value": (
                        str(focus_state.get("current_cycle"))
                        if focus_state.get("current_cycle") is not None
                        else "—"
                    ),
                    "subtitle": readings_sub,
                    "accent_color": SEMANTIC["info"],
                    "mono": True,
                },
                {
                    "label": "Latest Predicted RUL (Est.)",
                    "value": fmt_number(focus_state.get("latest_predicted_rul"), 1, " cyc"),
                    "subtitle": delta_txt,
                    "accent_color": (
                        SEMANTIC["critical"]
                        if rul_delta is not None and rul_delta <= -5.0
                        else SEMANTIC["healthy"]
                    ),
                    "mono": True,
                },
                {
                    "label": "Health Status (Est.)",
                    "value": format_health_label(focus_state.get("health_status")),
                    "subtitle": format_anomaly_label(focus_state.get("latest_anomaly_flag")),
                    "accent_color": (
                        SEMANTIC["anomaly"]
                        if focus_state.get("latest_anomaly_flag")
                        else SEMANTIC["info"]
                    ),
                },
            ]
        )

        healthy_min, warning_min, _ = resolve_rul_thresholds(alert_cfg)
        c_a, c_b = st.columns(2)
        with c_a:
            st.plotly_chart(
                build_rul_history_chart(
                    preds,
                    healthy_min=healthy_min,
                    warning_min=warning_min,
                    title=f"{focus_code} — Predicted RUL (Model Estimate)",
                    theme_mode=theme_mode,
                ),
                use_container_width=True,
            )
        with c_b:
            st.plotly_chart(
                build_anomaly_score_chart(
                    anoms,
                    title=f"{focus_code} — Anomaly Score (Model Estimate)",
                    theme_mode=theme_mode,
                ),
                use_container_width=True,
            )

        st.subheader(f"Recent Observed Readings — {focus_code} (Raw Telemetry)")
        if readings:
            recent = list(reversed(readings[-15:]))
            render_themed_dataframe(
                pd.DataFrame(
                    [
                        {
                            "Cycle": r["cycle"],
                            "op_setting_1": r["op_setting_1"],
                            "sensor_2": (r.get("sensors") or {}).get("sensor_2"),
                            "sensor_4": (r.get("sensors") or {}).get("sensor_4"),
                            "sensor_7": (r.get("sensors") or {}).get("sensor_7"),
                            "sensor_11": (r.get("sensors") or {}).get("sensor_11"),
                            "sensor_12": (r.get("sensors") or {}).get("sensor_12"),
                            "Source": r["source"],
                            "Ingested (UTC)": fmt_utc(r.get("ingested_at")),
                        }
                        for r in recent
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            render_empty_state(f"No incoming observations yet for {focus_code}.")

    if auto_refresh:
        st.fragment(run_every=refresh_s)(_render_live_panel)()
    else:
        _render_live_panel()
