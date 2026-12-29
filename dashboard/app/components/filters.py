"""Reusable pure filtering, sorting, derivation, gap, and context-preserving navigation helpers.

No database, ML, simulator, dataset, or authentication-token logic lives here.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import streamlit as st

HEALTH_SEVERITY_RANK: dict[str, int] = {
    "critical": 0,
    "warning": 1,
    "healthy": 2,
    "idle_no_data": 3,
}

ALERT_SEVERITY_RANK: dict[str, int] = {
    "critical": 0,
    "warning": 1,
    "info": 2,
}

SESSION_STATUS_LABELS: dict[str, str] = {
    "no_data": "No Data",
    "idle": "Idle",
    "running": "Running",
    "paused": "Paused",
    "completed": "Completed",
    "superseded": "Superseded",
    "error": "Error",
}

SORT_OPTIONS: dict[str, str] = {
    "severity": "Severity & Alerts (Highest First)",
    "rul_asc": "Predicted RUL (Lowest First)",
    "rul_desc": "Predicted RUL (Highest First)",
    "alerts_desc": "Active Alerts (Most First)",
    "anomaly_desc": "Anomaly Score (Highest First)",
    "progress_desc": "Trajectory Progress (% Desc)",
    "machine_code": "Machine Code (A–Z)",
}

SELECTED_MACHINE_KEY = "selected_machine_code"
SELECTED_SESSION_KEY = "selected_session_id"


def classify_operational_status(machine: dict[str, Any]) -> str:
    """Distinguish No Data from Idle, Running, Paused, Completed without assuming Healthy."""
    state = machine.get("latest_state") or {}
    cur_cycle = state.get("current_cycle")
    raw_sess = str(state.get("session_status") or "idle").lower().strip()
    if raw_sess == "running":
        return "running"
    if raw_sess == "paused":
        return "paused"
    if raw_sess == "completed":
        return "completed"
    if raw_sess == "error":
        return "error"
    if cur_cycle is None:
        return "no_data"
    return raw_sess if raw_sess in SESSION_STATUS_LABELS else "idle"


def format_operational_label(status: str) -> str:
    return SESSION_STATUS_LABELS.get(status, status.replace("_", " ").title())


def derive_fleet_metrics(
    machines: list[dict[str, Any]],
    active_alerts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Derive fleet KPIs strictly from authoritative backend machine & alert payloads."""
    session_counts: dict[str, int] = {
        "no_data": 0,
        "idle": 0,
        "running": 0,
        "paused": 0,
        "completed": 0,
        "error": 0,
    }
    reporting_machines = 0
    machines_with_alerts_from_state = 0
    health_counts = {"healthy": 0, "warning": 0, "critical": 0, "idle_no_data": 0}

    for m in machines:
        state = m.get("latest_state") or {}
        op = classify_operational_status(m)
        session_counts[op] = session_counts.get(op, 0) + 1
        if state.get("current_cycle") is not None:
            reporting_machines += 1
        if int(state.get("active_alert_count") or 0) > 0:
            machines_with_alerts_from_state += 1
        hs = str(state.get("health_status") or "idle_no_data").lower()
        if hs not in health_counts:
            hs = "idle_no_data"
        health_counts[hs] += 1

    distinct_alert_machines = (
        len({a.get("machine_id") for a in active_alerts if a.get("machine_id") is not None})
        if active_alerts is not None
        else machines_with_alerts_from_state
    )

    return {
        "total_machines": len(machines),
        "reporting_machines": reporting_machines,
        "running_machines": session_counts.get("running", 0),
        "paused_machines": session_counts.get("paused", 0),
        "idle_machines": session_counts.get("idle", 0),
        "no_data_machines": session_counts.get("no_data", 0),
        "completed_machines": session_counts.get("completed", 0),
        "error_machines": session_counts.get("error", 0),
        "machines_with_active_alerts": max(machines_with_alerts_from_state, distinct_alert_machines)
        if active_alerts is None
        else machines_with_alerts_from_state,
        "session_counts": session_counts,
        "health_counts": health_counts,
    }


def filter_and_sort_machines(
    machines: list[dict[str, Any]],
    *,
    search_term: str = "",
    health_filter: str = "All",
    operational_filter: str = "All",
    anomaly_only: bool = False,
    alerts_only: bool = False,
    sort_by: str = "severity",
) -> list[dict[str, Any]]:
    """Filter and sort backend MachineDTO dicts strictly in memory (zero extra API calls)."""
    needle = search_term.strip().lower()
    matched: list[dict[str, Any]] = []
    for m in machines:
        state = m.get("latest_state") or {}
        code = str(m.get("machine_code") or "")
        disp = str(m.get("display_name") or "")
        if needle and needle not in code.lower() and needle not in disp.lower():
            continue
        hs = str(state.get("health_status") or "idle_no_data").lower()
        if health_filter != "All" and hs != health_filter:
            continue
        op = classify_operational_status(m)
        if operational_filter != "All" and op != operational_filter:
            continue
        if anomaly_only and state.get("latest_anomaly_flag") is not True:
            continue
        if alerts_only and int(state.get("active_alert_count") or 0) <= 0:
            continue
        matched.append(m)

    def _rul_val(item: dict[str, Any], default: float) -> float:
        raw = (item.get("latest_state") or {}).get("latest_predicted_rul")
        return float(raw) if raw is not None else default

    def _score_val(item: dict[str, Any]) -> float:
        raw = (item.get("latest_state") or {}).get("latest_anomaly_score")
        return float(raw) if raw is not None else float("-inf")

    def _progress_pct(item: dict[str, Any]) -> float:
        st_row = item.get("latest_state") or {}
        cur = st_row.get("current_cycle")
        if cur is None:
            return -1.0
        return float(cur) / max(int(item.get("max_available_cycle") or 1), 1)

    if sort_by == "rul_asc":
        matched.sort(key=lambda m: (_rul_val(m, float("inf")), str(m.get("machine_code") or "")))
    elif sort_by == "rul_desc":
        matched.sort(key=lambda m: (-_rul_val(m, float("-inf")), str(m.get("machine_code") or "")))
    elif sort_by == "alerts_desc":
        matched.sort(
            key=lambda m: (
                -int((m.get("latest_state") or {}).get("active_alert_count") or 0),
                HEALTH_SEVERITY_RANK.get(
                    str((m.get("latest_state") or {}).get("health_status") or "idle_no_data"), 3
                ),
                _rul_val(m, float("inf")),
                str(m.get("machine_code") or ""),
            )
        )
    elif sort_by == "anomaly_desc":
        matched.sort(key=lambda m: (-_score_val(m), str(m.get("machine_code") or "")))
    elif sort_by == "progress_desc":
        matched.sort(key=lambda m: (-_progress_pct(m), str(m.get("machine_code") or "")))
    elif sort_by == "machine_code":
        matched.sort(key=lambda m: str(m.get("machine_code") or ""))
    else:
        # Default: Severity & Alerts (Critical -> Warning -> Anomaly -> Alerts -> lowest RUL)
        matched.sort(
            key=lambda m: (
                HEALTH_SEVERITY_RANK.get(
                    str((m.get("latest_state") or {}).get("health_status") or "idle_no_data"), 3
                ),
                0 if (m.get("latest_state") or {}).get("latest_anomaly_flag") is True else 1,
                -int((m.get("latest_state") or {}).get("active_alert_count") or 0),
                _rul_val(m, float("inf")),
                str(m.get("machine_code") or ""),
            )
        )
    return matched


def get_attention_machines(
    machines: list[dict[str, Any]], *, limit: int = 8
) -> list[dict[str, Any]]:
    """Return machines requiring operator attention (critical, warning, anomalous, or alerts)."""
    urgent = [
        m
        for m in machines
        if (m.get("latest_state") or {}).get("health_status") in {"critical", "warning"}
        or (m.get("latest_state") or {}).get("latest_anomaly_flag") is True
        or int((m.get("latest_state") or {}).get("active_alert_count") or 0) > 0
    ]
    return filter_and_sort_machines(urgent, sort_by="severity")[:limit]


def navigate_to_machine(machine_code: str, *, session_id: str | None = None) -> None:
    """Navigate safely to Machine Details while preserving theme & machine/session context.

    Never writes authentication tokens or secrets into query parameters or URLs.
    """
    clean_code = str(machine_code).strip()
    if not clean_code:
        return
    st.session_state[SELECTED_MACHINE_KEY] = clean_code
    if session_id:
        st.session_state[SELECTED_SESSION_KEY] = str(session_id).strip()
    else:
        st.session_state.pop(SELECTED_SESSION_KEY, None)

    st.query_params["machine"] = clean_code
    if session_id:
        st.query_params["session"] = str(session_id).strip()
    elif "session" in st.query_params:
        del st.query_params["session"]

    target = st.session_state.get("_machine_details_page")
    if target is not None and hasattr(st, "switch_page"):
        st.switch_page(target)
        return
    if hasattr(st, "switch_page"):
        try:
            st.switch_page("pages/1_Machine_Details.py")
            return
        except Exception:
            pass
    st.rerun()


def navigate_to_assistant(
    machine_code: str | None = None,
    *,
    session_id: str | None = None,
) -> None:
    """Navigate to AI Maintenance Assistant with optional non-sensitive machine/session context.

    Never writes tokens, provider keys, conversation IDs, or chat history into query parameters.
    """
    clean_code = str(machine_code).strip() if machine_code else ""
    clean_sid = str(session_id).strip() if session_id else ""
    # Clear cached widget key so the destination selectbox honors the handed-off context.
    st.session_state.pop("assistant_machine_selector", None)
    if clean_code:
        st.session_state["pdm_assistant_machine_code"] = clean_code
        st.session_state[SELECTED_MACHINE_KEY] = clean_code
        st.query_params["machine"] = clean_code
        if clean_sid:
            st.session_state["pdm_assistant_session_id"] = clean_sid
            st.session_state[SELECTED_SESSION_KEY] = clean_sid
            st.query_params["session"] = clean_sid
        else:
            st.session_state.pop("pdm_assistant_session_id", None)
            if "session" in st.query_params:
                del st.query_params["session"]
    else:
        st.session_state.pop("pdm_assistant_machine_code", None)
        st.session_state.pop("pdm_assistant_session_id", None)
        if "machine" in st.query_params:
            del st.query_params["machine"]
        if "session" in st.query_params:
            del st.query_params["session"]

    target = st.session_state.get("_ai_assistant_page")
    if target is not None and hasattr(st, "switch_page"):
        st.switch_page(target)
        return
    st.rerun()


def compute_rul_delta(predictions: list[dict[str, Any]]) -> float | None:
    """Return predicted_rul(latest) - predicted_rul(previous unique cycle), or None."""
    by_cycle: dict[int, float] = {}
    for p in sorted(predictions, key=lambda x: (int(x.get("cycle") or 0), int(x.get("id") or 0))):
        if p.get("cycle") is None or p.get("predicted_rul") is None:
            continue
        by_cycle[int(p["cycle"])] = float(p["predicted_rul"])
    if len(by_cycle) < 2:
        return None
    cycles = sorted(by_cycle.keys())
    return by_cycle[cycles[-1]] - by_cycle[cycles[-2]]


def detect_cycle_gaps(readings: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return list of missing (start_cycle, end_cycle) inclusive gaps in ascending observations."""
    cycles = sorted({int(r["cycle"]) for r in readings if r.get("cycle") is not None})
    gaps: list[tuple[int, int]] = []
    for prev_c, next_c in zip(cycles, cycles[1:], strict=False):
        if next_c - prev_c > 1:
            gaps.append((prev_c + 1, next_c - 1))
    return gaps


def insert_gap_nans(
    cycles: list[int], values: list[float | None]
) -> tuple[list[int | float], list[float | None]]:
    """Insert explicit None breaks wherever consecutive cycle numbers skip (> 1).

    Ensures Plotly never interpolates across missing observations.
    """
    if len(cycles) <= 1:
        return list(cycles), list(values)
    out_x: list[int | float] = [cycles[0]]
    out_y: list[float | None] = [values[0]]
    for prev_c, cur_c, cur_v in zip(cycles, cycles[1:], values[1:], strict=False):
        if cur_c - prev_c > 1:
            out_x.append(prev_c + 0.5)
            out_y.append(None)
        out_x.append(cur_c)
        out_y.append(cur_v)
    return out_x, out_y


def compare_cycle_readings(
    older: dict[str, Any], newer: dict[str, Any], sensors: list[str]
) -> list[dict[str, Any]]:
    """Compare two observations from the same machine/session without mixing sensor units."""
    rows: list[dict[str, Any]] = []
    older_s = older.get("sensors") or {}
    newer_s = newer.get("sensors") or {}
    for key in sensors:
        v_old = older_s.get(key)
        v_new = newer_s.get(key)
        delta = None if v_old is None or v_new is None else float(v_new) - float(v_old)
        rows.append(
            {
                "Field": key,
                f"Cycle {older.get('cycle')}": round(float(v_old), 4)
                if v_old is not None
                else None,
                f"Cycle {newer.get('cycle')}": round(float(v_new), 4)
                if v_new is not None
                else None,
                "Delta (New - Old)": round(delta, 4) if delta is not None else None,
            }
        )
    return rows


def compute_early_late_summary(
    readings: list[dict[str, Any]], sensors: list[str]
) -> list[dict[str, Any]]:
    """Compare first 25% vs last 25% of observed cycles in the selected session."""
    ordered = sorted(readings, key=lambda r: int(r.get("cycle") or 0))
    n = len(ordered)
    if n < 2 or not sensors:
        return []
    win = max(1, n // 4)
    early = ordered[:win]
    late = ordered[-win:]
    out: list[dict[str, Any]] = []
    for s in sensors:
        e_vals = [
            float((r.get("sensors") or {})[s])
            for r in early
            if (r.get("sensors") or {}).get(s) is not None
        ]
        l_vals = [
            float((r.get("sensors") or {})[s])
            for r in late
            if (r.get("sensors") or {}).get(s) is not None
        ]
        e_mean = sum(e_vals) / len(e_vals) if e_vals else None
        l_mean = sum(l_vals) / len(l_vals) if l_vals else None
        delta = (l_mean - e_mean) if (e_mean is not None and l_mean is not None) else None
        out.append(
            {
                "Sensor": s,
                f"Early Mean (cyc {early[0]['cycle']}–{early[-1]['cycle']})": (
                    round(e_mean, 4) if e_mean is not None else None
                ),
                f"Late Mean (cyc {late[0]['cycle']}–{late[-1]['cycle']})": (
                    round(l_mean, 4) if l_mean is not None else None
                ),
                "Delta (Late - Early)": round(delta, 4) if delta is not None else None,
                "Late Samples": len(l_vals),
            }
        )
    return out


def filter_alerts(
    alerts: list[dict[str, Any]],
    *,
    code_map: dict[int, str],
    search_term: str = "",
) -> list[dict[str, Any]]:
    """Search alerts by machine code, ID, title, description, or type, sorted by severity."""
    needle = search_term.strip().lower()
    matched = []
    for a in alerts:
        if needle:
            m_code = (
                code_map.get(int(a["machine_id"]), f"ID #{a['machine_id']}")
                if a.get("machine_id") is not None
                else ""
            )
            haystack = " ".join(
                [
                    str(a.get("id") or ""),
                    m_code,
                    str(a.get("alert_type") or ""),
                    str(a.get("title") or ""),
                    str(a.get("description") or ""),
                    str(a.get("resolution_reason") or ""),
                ]
            ).lower()
            if needle not in haystack:
                continue
        matched.append(a)

    matched.sort(
        key=lambda a: (
            ALERT_SEVERITY_RANK.get(str(a.get("severity") or "info").lower(), 3),
            0 if not a.get("is_acknowledged") else 1,
            -int(a.get("id") or 0),
        )
    )
    return matched


def group_alerts_by_machine(
    alerts: list[dict[str, Any]],
    code_map: dict[int, str],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group filtered alerts by machine_code ordered by highest severity then count."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in alerts:
        mid = a.get("machine_id")
        code = code_map.get(int(mid), f"ID #{mid}") if mid is not None else "Unknown"
        buckets[code].append(a)

    grouped = list(buckets.items())
    grouped.sort(
        key=lambda kv: (
            min(
                ALERT_SEVERITY_RANK.get(str(x.get("severity") or "info").lower(), 3) for x in kv[1]
            ),
            -len(kv[1]),
            kv[0],
        )
    )
    return grouped
