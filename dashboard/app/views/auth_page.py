"""Enterprise Dark/Light Industrial Sign-In & Registration experience."""

from __future__ import annotations

import streamlit as st

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.auth_state import (
    AUTH_AUTO_DEMO_ERROR_KEY,
    AUTH_NOTICE_KEY,
    AUTH_OAUTH_CACHE_KEY,
    AUTH_VIEW_KEY,
    store_authenticated_session,
)
from dashboard.app.design_system.theme import get_theme_mode, set_theme_mode


def _probe_google_oauth(client: DashboardApiClient) -> tuple[bool, str | None, str | None]:
    """Ask backend whether Google OAuth is configured (cached briefly per session)."""
    cached = st.session_state.get(AUTH_OAUTH_CACHE_KEY)
    if isinstance(cached, tuple) and len(cached) == 3:
        return cached
    try:
        resp = client.get_google_oauth_start()
        auth_url = str(resp.get("authorization_url") or "").strip() or None
        result = (bool(auth_url), auth_url, None)
    except ApiClientError as err:
        if err.status_code == 503:
            result = (
                False,
                None,
                "Google OAuth is not configured on this backend.",
            )
        elif err.is_connection_error:
            result = (False, None, "Backend unreachable — cannot verify Google sign-in.")
        else:
            result = (False, None, err.message)
    st.session_state[AUTH_OAUTH_CACHE_KEY] = result
    return result


def _render_theme_toggle() -> None:
    def _on_toggle() -> None:
        set_theme_mode("light" if st.session_state.get("auth_theme_toggle") else "dark")

    st.toggle(
        "Light Theme",
        value=get_theme_mode() == "light",
        key="auth_theme_toggle",
        on_change=_on_toggle,
    )


def render_auth_screen(client: DashboardApiClient) -> None:
    """Render centered industrial SaaS login / registration gate with sidebar hidden."""
    # Hide sidebar navigation completely when unauthenticated (no leaked page links).
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    # Optional safe OAuth error notice passed back by a reverse proxy (never tokens!)
    oauth_err = st.query_params.get("oauth_error")
    if oauth_err:
        st.error(f"Google sign-in could not be completed: `{oauth_err}`")

    # Theme toggle in top-right corner
    _, top_r = st.columns([4, 1])
    with top_r:
        _render_theme_toggle()

    _, center, _ = st.columns([1.1, 1.55, 1.1])
    with center:
        st.markdown(
            """
            <div style="text-align:center;margin:1.2rem 0 1.4rem 0;">
                <div class="pdm-eyebrow">Industrial AI · NASA C-MAPSS FD001</div>
                <h1 class="pdm-page-title" style="font-size:1.85rem;">PdM Command Center</h1>
                <div class="pdm-page-subtitle">
                    Sign in to monitor fleet health, RUL estimates, anomalies, and alerts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        notice = st.session_state.pop(AUTH_NOTICE_KEY, None)
        if notice:
            st.info(str(notice))
        auto_demo_err = st.session_state.pop(AUTH_AUTO_DEMO_ERROR_KEY, None)
        if auto_demo_err:
            st.warning(str(auto_demo_err))

        active_view = str(st.session_state.get(AUTH_VIEW_KEY, "login"))
        tab_login, tab_register = ["Sign In", "Create Account"]
        sw1, sw2 = st.columns(2)
        if sw1.button(
            tab_login,
            use_container_width=True,
            type="primary" if active_view == "login" else "secondary",
            key="auth_switch_login",
        ):
            st.session_state[AUTH_VIEW_KEY] = "login"
            st.rerun()
        if sw2.button(
            tab_register,
            use_container_width=True,
            type="primary" if active_view == "register" else "secondary",
            key="auth_switch_register",
        ):
            st.session_state[AUTH_VIEW_KEY] = "register"
            st.rerun()

        with st.container(border=True):
            if active_view == "register":
                _render_register_form(client)
            else:
                _render_login_form(client)

            st.divider()
            st.markdown("#### Quick Recruiter Preview")
            st.caption(
                "Explore the live fleet, predictions, anomalies, alerts, analytics, and "
                "read-only AI assistant without creating an account. Mutations & admin tools "
                "are blocked by FastAPI."
            )
            if st.button(
                "Explore Demo (Read-Only)",
                use_container_width=True,
                key="auth_explore_demo_btn",
            ):
                _start_demo_session(client)

            st.divider()
            google_ok, google_url, google_note = _probe_google_oauth(client)
            if google_ok and google_url:
                st.link_button(
                    "Continue with Google",
                    url=google_url,
                    use_container_width=True,
                )
            else:
                st.button(
                    "Continue with Google",
                    use_container_width=True,
                    disabled=True,
                    key="google_oauth_disabled_btn",
                )
                if google_note:
                    st.caption(google_note)

        st.caption(
            "Authentication is enforced strictly by FastAPI. Session tokens live only in "
            "server-side memory and are never placed in URLs or browser storage."
        )


def _start_demo_session(client: DashboardApiClient) -> None:
    """Create a backend-enforced read-only demo session (never trusts frontend roles)."""
    try:
        with st.spinner("Starting read-only demo session..."):
            resp = client.login_demo()
        store_authenticated_session(client, resp)
    except ApiClientError as err:
        if err.is_connection_error:
            st.error(
                f"Cannot reach FastAPI backend at `{client.base_url}`. "
                "Verify the backend is running."
            )
        elif err.status_code == 429:
            st.warning("Too many demo session requests. Please wait a few minutes and try again.")
        elif err.status_code == 403 and err.code == "demo_disabled":
            st.info("Demo mode is currently disabled on this deployment.")
        elif err.status_code == 503:
            st.error("Demo mode is not configured on this backend.")
        else:
            st.error(f"Could not start demo session ({err.code}): {err.message}")
        return
    st.rerun()


def _render_login_form(client: DashboardApiClient) -> None:
    st.markdown("#### Sign In to Your Account")
    show_pw = st.checkbox("Show password", value=False, key="login_show_pw")
    with st.form("pdm_login_form", clear_on_submit=True, border=False):
        email = st.text_input("Email", placeholder="operator@company.com")
        password = st.text_input(
            "Password",
            type="default" if show_pw else "password",
            placeholder="Enter your password",
        )
        submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

    if not submitted:
        return
    cleaned_email = email.strip()
    if not cleaned_email or "@" not in cleaned_email:
        st.error("Please enter a valid email address.")
        return
    if not password:
        st.error("Please enter your password.")
        return

    try:
        with st.spinner("Authenticating with FastAPI..."):
            resp = client.login(email=cleaned_email, password=password)
        store_authenticated_session(client, resp)
    except ApiClientError as err:
        if err.is_connection_error:
            st.error(
                f"Cannot reach FastAPI backend at `{client.base_url}`. "
                "Verify the backend is running."
            )
        elif err.status_code == 429:
            st.warning("Too many login attempts. Please wait a few minutes and try again.")
        elif err.status_code == 401:
            st.error("Invalid email or password.")
        else:
            st.error(f"Sign-in failed ({err.code}): {err.message}")
        return
    st.rerun()


def _render_register_form(client: DashboardApiClient) -> None:
    st.markdown("#### Create an Operator Account")
    show_pw = st.checkbox("Show passwords", value=False, key="reg_show_pw")
    with st.form("pdm_register_form", clear_on_submit=True, border=False):
        display_name = st.text_input("Display Name", placeholder="Jane Operator")
        email = st.text_input("Email", placeholder="jane@company.com")
        pw_type = "default" if show_pw else "password"
        password = st.text_input("Password (min 10 characters)", type=pw_type)
        confirm = st.text_input("Confirm Password", type=pw_type)
        submitted = st.form_submit_button(
            "Create Account", type="primary", use_container_width=True
        )

    if not submitted:
        return
    cleaned_name = display_name.strip()
    cleaned_email = email.strip()
    if len(cleaned_name) < 2:
        st.error("Display name must be at least 2 characters.")
        return
    if not cleaned_email or "@" not in cleaned_email:
        st.error("Please enter a valid email address.")
        return
    if len(password) < 10:
        st.error("Password must be at least 10 characters long.")
        return
    if password != confirm:
        st.error("Password and confirmation do not match.")
        return

    try:
        with st.spinner("Creating account..."):
            resp = client.register(
                email=cleaned_email,
                password=password,
                display_name=cleaned_name,
            )
        store_authenticated_session(client, resp)
    except ApiClientError as err:
        if err.is_connection_error:
            st.error(
                f"Cannot reach FastAPI backend at `{client.base_url}`. "
                "Verify the backend is running."
            )
        elif err.status_code == 409:
            st.error("Unable to register with this email address. Try signing in instead.")
        else:
            st.error(f"Registration failed ({err.code}): {err.message}")
        return
    st.rerun()
