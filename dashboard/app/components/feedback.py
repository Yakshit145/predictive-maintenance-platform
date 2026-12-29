"""Standard error, empty, readiness sidebar, theme switcher, and disclaimer components."""

from __future__ import annotations

import streamlit as st

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.components.styles import clear_session_cache
from dashboard.app.design_system.theme import get_theme_mode, set_theme_mode


def render_api_error(err: ApiClientError, context: str = "loading data") -> None:
    """Show actionable, human-readable error banner without raw tracebacks."""
    if err.status_code == 401 and st.session_state.get("pdm_auth_token"):
        from dashboard.app.auth_state import handle_protected_api_error
        from dashboard.app.components.styles import get_api_client

        if handle_protected_api_error(get_api_client(), err):
            st.rerun()
            return
    if err.status_code == 403:
        st.error(
            f"**Access Denied ({context}, HTTP 403):** "
            "Your account does not have permission for this action."
        )
        return
    req_part = f" | Request ID: `{err.request_id}`" if err.request_id else ""
    status_part = f" (HTTP {err.status_code})" if err.status_code else ""
    st.error(f"**Error {context}{status_part}:** {err.message}  \nCode: `{err.code}`{req_part}")
    if err.is_connection_error:
        st.caption(
            "Verify that the FastAPI backend service is running and reachable at "
            "`BACKEND_API_URL`, then retry."
        )


def render_empty_state(message: str, hint: str | None = None) -> None:
    st.info(message if not hint else f"{message}\n\n{hint}")


def render_non_failure_disclaimer() -> None:
    st.caption(
        "Predicted RUL is an estimate under simulated C-MAPSS degradation, not a guaranteed "
        "failure time. Anomaly flags indicate unusual sensor deviations relative to healthy "
        "baseline—not confirmed mechanical failures."
    )


def render_sidebar_brand() -> None:
    """Render compact enterprise brand header at the top of the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="pdm-brand">
                <div class="pdm-brand-title">PdM Command Center</div>
                <div class="pdm-brand-sub">Industrial AI · NASA FD001</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_status(client: DashboardApiClient) -> None:
    """Persistent sidebar status panel with theme toggle and FastAPI readiness probe."""
    if st.session_state.get("_shell_active"):
        return

    with st.sidebar:
        st.divider()
        st.markdown("#### Appearance")
        is_light = get_theme_mode() == "light"
        toggled_light = st.toggle(
            "Light Theme",
            value=is_light,
            key="pdm_theme_toggle",
            help="Switch between Dark Industrial (default) and Light Industrial for this session.",
        )
        desired = "light" if toggled_light else "dark"
        if desired != get_theme_mode():
            set_theme_mode(desired)
            st.rerun()

        st.divider()
        st.markdown("#### Platform Status")
        st.caption(f"Backend: `{client.base_url}`")
        try:
            ready = client.get_health_ready()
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
