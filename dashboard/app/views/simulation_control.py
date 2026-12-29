"""Simulation Control view — multi-machine controls with explicit reset confirmation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.auth_state import is_admin
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_sidebar_status,
)
from dashboard.app.components.styles import apply_page_styles, get_api_client
from dashboard.app.config import get_dashboard_settings
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_themed_dataframe,
    render_toast,
)
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import fmt_int, fmt_utc


def render() -> None:
    apply_page_styles()
    client = get_api_client()
    render_sidebar_status(client)

    if get_dashboard_settings().dashboard_auth_enabled and not is_admin():
        st.error(
            "**403 — Administrator privileges required.** "
            "Simulation controls are restricted to `admin` accounts and enforced by FastAPI."
        )
        return

    render_page_header(
        "Simulation Control",
        "Control backend simulation sessions over REST. Sensor replay ticks run via the "
        "standalone simulator worker.",
        eyebrow="Operations · Fleet Control",
        badge_text="REST Orchestrated",
        badge_color=SEMANTIC["info"],
    )

    try:
        sessions_resp = client.get_simulator_sessions()
    except ApiClientError as err:
        render_api_error(err, context="loading simulator sessions")
        return

    all_sessions = sessions_resp.get("items") or []
    latest_by_code: dict[str, dict] = {}
    for s in all_sessions:
        code = s.get("machine_code")
        if not code:
            continue
        if code not in latest_by_code or int(s["run_number"]) > int(
            latest_by_code[code]["run_number"]
        ):
            latest_by_code[code] = s

    if not latest_by_code:
        render_empty_state("No simulation sessions found in backend.")
        return

    # Show feedback from the previous backend-confirmed action after re-fetch.
    if "sim_action_results" in st.session_state:
        results = st.session_state.pop("sim_action_results")
        for line in results:
            if line["ok"]:
                st.success(line["text"])
            else:
                st.error(line["text"])

    # --- Fleet Session Status Strip ---
    counts = {"idle": 0, "running": 0, "paused": 0, "completed": 0}
    for s in latest_by_code.values():
        st_name = str(s.get("status") or "idle").lower()
        counts[st_name] = counts.get(st_name, 0) + 1

    render_kpi_strip(
        [
            {
                "label": "Total Sessions",
                "value": fmt_int(len(latest_by_code)),
                "subtitle": "Latest run per machine",
                "accent_color": SEMANTIC["info"],
            },
            {
                "label": "Running",
                "value": fmt_int(counts.get("running", 0)),
                "subtitle": "Actively replaying",
                "accent_color": SEMANTIC["healthy"],
            },
            {
                "label": "Paused",
                "value": fmt_int(counts.get("paused", 0)),
                "subtitle": "Held at current cycle",
                "accent_color": SEMANTIC["warning"],
            },
            {
                "label": "Idle",
                "value": fmt_int(counts.get("idle", 0)),
                "subtitle": "Ready to start",
                "accent_color": SEMANTIC["idle"],
            },
            {
                "label": "Completed",
                "value": fmt_int(counts.get("completed", 0)),
                "subtitle": "Reached max observed cycle",
                "accent_color": SEMANTIC["anomaly"],
            },
        ]
    )
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    all_codes = sorted(latest_by_code.keys())
    with st.container(border=True):
        st.markdown("#### Batch Session Controls")
        sc1, sc2 = st.columns([1, 2])
        filter_status = sc1.selectbox(
            "Filter selectable machines by current status",
            options=["All", "idle", "running", "paused", "completed"],
        )
        selectable = [
            c
            for c in all_codes
            if filter_status == "All" or latest_by_code[c].get("status") == filter_status
        ]
        selected_codes = sc2.multiselect(
            "Select Virtual Machines",
            options=selectable,
            default=selectable[:1] if selectable else [],
        )

        # Quick replay interval presets
        if "sim_speed_ms" not in st.session_state:
            st.session_state["sim_speed_ms"] = 1000
        sp_left, sp_right = st.columns([2.2, 1.4])
        speed_ms = sp_left.slider(
            "Replay Interval (ms per cycle — lower is faster)",
            min_value=100,
            max_value=5000,
            step=100,
            key="sim_speed_ms",
        )
        with sp_right:
            st.caption("Quick Presets")
            p1, p2, p3 = st.columns(3)
            if p1.button("Fast (200ms)", use_container_width=True, key="preset_fast"):
                st.session_state["sim_speed_ms"] = 200
                st.rerun()
            if p2.button("Normal (1s)", use_container_width=True, key="preset_norm"):
                st.session_state["sim_speed_ms"] = 1000
                st.rerun()
            if p3.button("Slow (3s)", use_container_width=True, key="preset_slow"):
                st.session_state["sim_speed_ms"] = 3000
                st.rerun()

        def _execute_batch(label: str, action_fn) -> None:
            if not selected_codes:
                st.warning("Select at least one machine first.")
                return
            total = len(selected_codes)
            progress_bar = st.progress(0.0, text=f"{label}: starting (0/{total})...")
            outcomes: list[dict] = []
            try:
                for idx, code in enumerate(selected_codes, start=1):
                    progress_bar.progress(
                        (idx - 1) / total,
                        text=f"{label}: processing {code} ({idx}/{total})...",
                    )
                    try:
                        msg = action_fn(code)
                        outcomes.append({"ok": True, "text": f"{code}: {msg}"})
                    except ApiClientError as err:
                        outcomes.append(
                            {
                                "ok": False,
                                "text": f"{code}: {label} failed ({err.code}) — {err.message}",
                            }
                        )
                    progress_bar.progress(
                        idx / total,
                        text=f"{label}: completed {idx}/{total} ({code})",
                    )
            finally:
                progress_bar.empty()
            st.session_state["sim_action_results"] = outcomes
            ok_count = sum(1 for o in outcomes if o["ok"])
            render_toast(f"{label}: {ok_count}/{len(outcomes)} succeeded.")
            st.rerun()

        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Start Selected", use_container_width=True, disabled=not selected_codes):
            _execute_batch(
                "Start",
                lambda code: (
                    client.start_session(code, interval_ms=speed_ms),
                    f"started (interval={speed_ms}ms)",
                )[1],
            )
        if c2.button("Pause Selected", use_container_width=True, disabled=not selected_codes):
            _execute_batch("Pause", lambda code: (client.pause_session(code), "paused")[1])
        if c3.button("Resume Selected", use_container_width=True, disabled=not selected_codes):
            _execute_batch("Resume", lambda code: (client.resume_session(code), "resumed")[1])
        if c4.button("Apply Speed", use_container_width=True, disabled=not selected_codes):
            _execute_batch(
                "Speed update",
                lambda code: (
                    client.update_session_speed(code, interval_ms=speed_ms),
                    f"speed updated to {speed_ms}ms",
                )[1],
            )

    # --- Explicit Confirmation for Reset ---
    with st.expander("Reset Selected Machines (Creates New Run — Preserves History)"):
        st.warning(
            "Resetting creates a **new session UUID**, marks the prior session `superseded`, "
            "resolves active alerts from the old session with reason `session_reset`, and resets "
            "machine latest state to `Idle / No Data`. All historical readings, predictions, "
            "anomalies, and alerts remain preserved."
        )
        auto_start_reset = st.checkbox("Auto-start new run immediately after reset", value=False)
        confirm_reset = st.checkbox(
            "I confirm resetting the selected machine session(s).", value=False
        )
        if st.button(
            "Confirm Reset Selected",
            disabled=not (confirm_reset and selected_codes),
            type="primary",
        ):
            _execute_batch(
                "Reset",
                lambda code: (
                    (
                        res := client.reset_session(
                            code, auto_start=auto_start_reset, interval_ms=speed_ms
                        )
                    ),
                    f"reset to Run #{res['new_session']['run_number']} "
                    f"(resolved {res['resolved_alert_count']} active alert(s))",
                )[1],
            )

    # --- Authoritative Session Table ---
    st.subheader("Current Session State (Authoritative Backend View)")
    rows = []
    for code in all_codes:
        s = latest_by_code[code]
        max_c = max(int(s["max_available_cycle"]), 1)
        pct = round(100.0 * int(s["current_cycle"]) / max_c, 1)
        rows.append(
            {
                "Machine": code,
                "Run #": s["run_number"],
                "Status": s["status"],
                "Cycle": f"{s['current_cycle']} / {s['max_available_cycle']}",
                "Progress (%)": pct,
                "Interval (ms)": s["interval_ms"],
                "Last Tick (UTC)": fmt_utc(s.get("last_tick_at")),
                "Session ID": s["id"],
            }
        )
    render_themed_dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Progress (%)": st.column_config.ProgressColumn(
                "Progress (%)", min_value=0, max_value=100, format="%.1f%%"
            ),
        },
    )
