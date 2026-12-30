"""AI Industrial Predictive Maintenance Command Center — auth gate & grouped navigation shell."""

# ruff: noqa: E402
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.auth_state import (
    AUTH_AUTO_DEMO_ERROR_KEY,
    AUTH_SHOW_LOGIN_KEY,
    get_current_user,
    is_admin,
    is_authenticated,
    is_demo,
    perform_logout,
    request_login_screen,
    sync_client_auth_token,
    try_start_public_demo_session,
    validate_active_session,
)
from dashboard.app.components.feedback import render_sidebar_brand
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    clear_session_cache,
    get_api_client,
)
from dashboard.app.config import get_dashboard_settings
from dashboard.app.design_system.components import render_status_badge
from dashboard.app.design_system.theme import get_theme_mode, set_theme_mode
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.views import (
    admin_overview,
    ai_assistant,
    alerts_center,
    fleet_overview,
    live_monitoring,
    machine_details,
    model_analytics,
    sensor_exploration,
    simulation_control,
)
from dashboard.app.views.auth_page import render_auth_screen

st.set_page_config(
    page_title="PdM Command Center | Predictive Maintenance",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_page_styles()
settings = get_dashboard_settings()
client = get_api_client()
auth_enabled = settings.dashboard_auth_enabled

if auth_enabled:
    sync_client_auth_token(client)
    if is_authenticated():
        try:
            session_ok = validate_active_session(client)
        except ApiClientError as err:
            render_auth_screen(client)
            st.error(f"Could not verify session with FastAPI ({err.code}): {err.message}")
            st.stop()
        if not session_ok:
            render_auth_screen(client)
            st.stop()
    else:
        if (
            settings.dashboard_public_demo_mode
            and not st.session_state.get(AUTH_SHOW_LOGIN_KEY)
            and not st.session_state.get(AUTH_AUTO_DEMO_ERROR_KEY)
            and try_start_public_demo_session(client)
        ):
            pass
        else:
            render_auth_screen(client)
            st.stop()

render_sidebar_brand()

admin_mode = (not auth_enabled) or is_admin()

ops_pages = [
    st.Page(
        alerts_center.render,
        title="Alerts Center",
        icon=":material/notifications_active:",
        url_path="alerts-center",
    ),
]

admin_pages = []
if admin_mode:
    admin_pages.append(
        st.Page(
            simulation_control.render,
            title="Simulation Control",
            icon=":material/play_circle:",
            url_path="simulation-control",
        )
    )

machine_details_page = st.Page(
    machine_details.render,
    title="Machine Details",
    icon=":material/precision_manufacturing:",
    url_path="machine-details",
)
st.session_state["_machine_details_page"] = machine_details_page

ai_assistant_page = st.Page(
    ai_assistant.render,
    title="AI Maintenance Assistant",
    icon=":material/smart_toy:",
    url_path="ai-assistant",
)
st.session_state["_ai_assistant_page"] = ai_assistant_page

pages: dict[str, list] = {
    "MONITOR": [
        st.Page(
            fleet_overview.render,
            title="Fleet Overview",
            icon=":material/dashboard:",
            url_path="fleet-overview",
            default=True,
        ),
        st.Page(
            live_monitoring.render,
            title="Live Monitoring",
            icon=":material/monitoring:",
            url_path="live-monitoring",
        ),
        machine_details_page,
        st.Page(
            sensor_exploration.render,
            title="Sensor Exploration",
            icon=":material/sensors:",
            url_path="sensor-exploration",
        ),
    ],
    "OPERATIONS": ops_pages,
    "INTELLIGENCE": [
        st.Page(
            model_analytics.render,
            title="Model Analytics",
            icon=":material/analytics:",
            url_path="model-analytics",
        ),
        ai_assistant_page,
    ],
}

if auth_enabled and is_admin():
    admin_pages.append(
        st.Page(
            admin_overview.render,
            title="Administration",
            icon=":material/admin_panel_settings:",
            url_path="administration",
        )
    )

if admin_pages:
    pages["ADMIN"] = admin_pages

pg = st.navigation(pages, position="sidebar")

with st.sidebar:
    if auth_enabled:
        user = get_current_user() or {}
        role_str = str(user.get("role") or "user").upper()
        if role_str == "ADMIN":
            role_color = SEMANTIC["anomaly"]
        elif role_str == "DEMO":
            role_color = SEMANTIC["warning"]
        else:
            role_color = SEMANTIC["info"]
        st.markdown(
            f"**{user.get('display_name') or 'User'}**  \n"
            f"<span style='font-size:0.78rem;opacity:0.75'>{user.get('email') or ''}</span>",
            unsafe_allow_html=True,
        )
        render_status_badge(role_str, role_color, prefix="Role")
        logout_label = "Sign In / Admin Login" if is_demo() else "Log Out"
        if st.button(logout_label, use_container_width=True, key="sidebar_logout_btn"):
            ok, err_msg = request_login_screen(client) if is_demo() else perform_logout(client)
            if ok:
                st.rerun()
            elif err_msg:
                st.error(err_msg)

    st.divider()
    st.markdown("#### Appearance")

    def _on_theme_toggle() -> None:
        set_theme_mode("light" if st.session_state.get("pdm_theme_toggle") else "dark")

    st.toggle(
        "Light Theme",
        value=get_theme_mode() == "light",
        key="pdm_theme_toggle",
        on_change=_on_theme_toggle,
        help="Switch between Dark Industrial (default) and Light Industrial for this session.",
    )

    st.divider()
    st.markdown("#### Platform Status")
    st.caption(f"Backend: `{client.base_url}`")
    try:
        ready = cached_session_fetch("health_ready", client.get_health_ready, ttl_seconds=15.0)
        if ready.get("status") == "ready":
            st.success("Backend & Models Ready")
        else:
            st.warning("Backend Degraded")
        rul_v = (ready.get("rul_model") or {}).get("version") or "—"
        anom_v = (ready.get("anomaly_model") or {}).get("version") or "—"
        st.caption(f"RUL: `{rul_v}`  \nAnomaly: `{anom_v}`")
    except ApiClientError as err:
        st.error("Backend Unreachable")
        st.caption(f"`{err.code}`")

    if st.button("Refresh Now", use_container_width=True, key="sidebar_refresh_btn"):
        clear_session_cache()
        st.rerun()
    st.caption("Software-only simulation · NASA C-MAPSS `FD001`")

if auth_enabled and is_demo():
    st.warning(
        "**PUBLIC DEMO — READ ONLY:** You are browsing the live platform without logging in. "
        "Alert actions, manual re-runs, simulation controls, and administration remain "
        "protected by FastAPI."
    )

st.session_state["_shell_active"] = True
try:
    pg.run()
finally:
    st.session_state.pop("_shell_active", None)
