"""Pure formatting helpers, label maps, and safe machine_id->code resolution."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from dashboard.app.design_system.tokens import SEMANTIC

DEFAULT_RUL_HEALTHY_MIN = 50.0
DEFAULT_RUL_WARNING_MIN = 20.0

HEALTH_LABELS: dict[str, str] = {
    "idle_no_data": "Idle / No Data",
    "healthy": "Healthy",
    "warning": "Warning",
    "critical": "Critical",
}

HEALTH_COLORS: dict[str, str] = {
    "idle_no_data": SEMANTIC["idle"],
    "healthy": SEMANTIC["healthy"],
    "warning": SEMANTIC["warning"],
    "critical": SEMANTIC["critical"],
}

SEVERITY_COLORS: dict[str, str] = {
    "info": SEMANTIC["info"],
    "warning": SEMANTIC["warning"],
    "critical": SEMANTIC["critical"],
}

ANOMALY_COLOR = SEMANTIC["anomaly"]
PRIMARY_COLOR = "#3B82F6"


def fmt_number(value: float | int | None, decimals: int = 1, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f}{suffix}"


def fmt_int(value: int | None) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}"


def fmt_threshold(value: float | int) -> str:
    """Format an RUL threshold concisely (e.g. 50.0 -> '50', 45.5 -> '45.5')."""
    num = float(value)
    if num.is_integer():
        return f"{int(num)}"
    return f"{num:g}"


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        num = float(raw)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def resolve_rul_thresholds(alert_cfg: Mapping[str, Any] | None) -> tuple[float, float, bool]:
    """Return (healthy_min, warning_min, used_fallback) safely from backend alert config."""
    if not isinstance(alert_cfg, Mapping):
        return DEFAULT_RUL_HEALTHY_MIN, DEFAULT_RUL_WARNING_MIN, True
    h_min = _parse_finite_float(alert_cfg.get("rul_healthy_min"))
    w_min = _parse_finite_float(alert_cfg.get("rul_warning_min"))
    if h_min is None or w_min is None or w_min < 0.0 or w_min >= h_min:
        return DEFAULT_RUL_HEALTHY_MIN, DEFAULT_RUL_WARNING_MIN, True
    return h_min, w_min, False


def fmt_utc(raw: str | datetime | None) -> str:
    if raw is None or raw == "":
        return "—"
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo else raw.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return str(raw)


def format_health_label(status: str | None) -> str:
    if not status:
        return "Idle / No Data"
    return HEALTH_LABELS.get(status, status.replace("_", " ").title())


def format_anomaly_label(flag: bool | None) -> str:
    if flag is None:
        return "No Data"
    return "Anomaly Flagged" if flag else "Normal"


def build_machine_code_map(machines: list[dict[str, Any]]) -> dict[int, str]:
    """Build machine_id -> machine_code lookup since AlertDTO exposes machine_id only."""
    return {
        int(m["id"]): str(m["machine_code"])
        for m in machines
        if m.get("id") is not None and m.get("machine_code")
    }


def resolve_machine_code(machine_id: int | None, code_map: dict[int, str]) -> str:
    if machine_id is None:
        return "—"
    return code_map.get(int(machine_id), f"ID #{machine_id}")


def sort_by_cycle_ascending(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: (int(item.get("cycle") or 0), int(item.get("id") or 0)))


def strip_ground_truth_fields(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Defensive UI guard ensuring ground-truth RUL keys never render in live views."""
    forbidden = {"actual_rul", "raw_rul", "capped_rul", "final_rul", "RUL", "rul"}
    return [{k: v for k, v in row.items() if k not in forbidden} for row in records]
