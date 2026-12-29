"""Theme bridge, badge helpers, and per-user session_state API client & TTL cache."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import streamlit as st

from dashboard.app.api_client import DashboardApiClient
from dashboard.app.config import get_dashboard_settings
from dashboard.app.design_system.components import render_status_badge
from dashboard.app.design_system.theme import apply_theme
from dashboard.app.formatting import (
    ANOMALY_COLOR,
    HEALTH_COLORS,
    format_anomaly_label,
    format_health_label,
)


def apply_page_styles() -> None:
    """Apply active Dark/Light Industrial design-system theme to the current page."""
    apply_theme()


def get_api_client() -> DashboardApiClient:
    """Return a per-user DashboardApiClient stored strictly in st.session_state."""
    if "api_client" not in st.session_state or st.session_state["api_client"] is None:
        settings = get_dashboard_settings()
        st.session_state["api_client"] = DashboardApiClient(
            base_url=settings.backend_api_url,
            timeout_s=settings.dashboard_api_timeout_s,
            assistant_timeout_s=settings.dashboard_assistant_timeout_s,
            fleet_limit=settings.dashboard_fleet_limit,
            series_limit=settings.dashboard_series_limit,
        )
    return st.session_state["api_client"]


def cached_session_fetch(
    key: str,
    fetcher: Callable[[], Any],
    ttl_seconds: float = 60.0,
) -> Any:
    """Lightweight per-user TTL cache stored in st.session_state (no global mutable session)."""
    cache: dict[str, tuple[float, Any]] = st.session_state.setdefault("_ttl_cache", {})
    now = time.monotonic()
    entry = cache.get(key)
    if entry is not None and (now - entry[0]) < ttl_seconds:
        return entry[1]
    data = fetcher()
    cache[key] = (now, data)
    return data


def clear_session_cache() -> None:
    st.session_state["_ttl_cache"] = {}


def invalidate_session_cache_keys(*prefixes: str) -> None:
    """Remove specific per-user TTL cache entries after mutations without dropping others."""
    cache = st.session_state.get("_ttl_cache")
    if not isinstance(cache, dict) or not prefixes:
        return
    for key in [k for k in cache if any(k == p or k.startswith(p) for p in prefixes)]:
        cache.pop(key, None)


def render_health_badge(status: str | None) -> None:
    label = format_health_label(status)
    color = HEALTH_COLORS.get(status or "idle_no_data", "#64748B")
    render_status_badge(label, color, prefix="Health")


def render_anomaly_badge(flag: bool | None) -> None:
    label = format_anomaly_label(flag)
    if flag is True:
        color = ANOMALY_COLOR
    elif flag is False:
        color = "#0F766E"
    else:
        color = "#64748B"
    render_status_badge(label, color, prefix="Anomaly")
