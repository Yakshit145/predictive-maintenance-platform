"""Per-user in-memory authentication state helpers backed strictly by FastAPI.

Tokens are stored ONLY in st.session_state (server RAM per Streamlit WebSocket tab)
and sent via Authorization: Bearer headers. Never placed in URLs, query params,
localStorage, cookies, or shared caches.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.components.assistant_ui import clear_assistant_state
from dashboard.app.components.styles import clear_session_cache

AUTH_TOKEN_KEY = "pdm_auth_token"
AUTH_USER_KEY = "pdm_auth_user"
AUTH_NOTICE_KEY = "pdm_auth_notice"
AUTH_VIEW_KEY = "pdm_auth_view"
AUTH_OAUTH_CACHE_KEY = "_pdm_google_oauth_status"
AUTH_SHOW_LOGIN_KEY = "pdm_show_login_screen"
AUTH_AUTO_DEMO_ERROR_KEY = "pdm_auto_demo_error"


def get_auth_token() -> str | None:
    raw = st.session_state.get(AUTH_TOKEN_KEY)
    return str(raw).strip() if raw else None


def get_current_user() -> dict[str, Any] | None:
    user = st.session_state.get(AUTH_USER_KEY)
    return user if isinstance(user, dict) else None


def is_authenticated() -> bool:
    return bool(get_auth_token() and get_current_user())


def get_user_role() -> str:
    user = get_current_user()
    return str(user.get("role") or "user").lower() if user else "anonymous"


def is_admin() -> bool:
    return is_authenticated() and get_user_role() == "admin"


def is_demo() -> bool:
    return is_authenticated() and get_user_role() == "demo"


def sync_client_auth_token(client: DashboardApiClient) -> None:
    """Keep the per-user DashboardApiClient Authorization header synchronized."""
    client.set_auth_token(get_auth_token())


def store_authenticated_session(client: DashboardApiClient, auth_response: dict[str, Any]) -> None:
    """Save session token and backend user profile after login/register (never passwords)."""
    token = str(auth_response.get("session_token") or "").strip()
    user = auth_response.get("user")
    if not token or not isinstance(user, dict):
        raise ValueError("Backend authentication response is missing session_token or user.")
    # Always wipe any previous user's per-session TTL cache & assistant chat state!
    clear_assistant_state(clear_cached_status=True)
    clear_session_cache()
    st.session_state[AUTH_TOKEN_KEY] = token
    st.session_state[AUTH_USER_KEY] = {
        "id": user.get("id"),
        "email": user.get("email"),
        "display_name": user.get("display_name"),
        "role": user.get("role"),
        "is_active": user.get("is_active"),
        "email_verified": user.get("email_verified"),
    }
    st.session_state.pop(AUTH_NOTICE_KEY, None)
    st.session_state.pop(AUTH_SHOW_LOGIN_KEY, None)
    st.session_state.pop(AUTH_AUTO_DEMO_ERROR_KEY, None)
    client.set_auth_token(token)


def clear_authenticated_session(
    client: DashboardApiClient,
    *,
    notice: str | None = None,
) -> None:
    """Purge all local authentication state, assistant chat state, and cached API responses."""
    st.session_state.pop(AUTH_TOKEN_KEY, None)
    st.session_state.pop(AUTH_USER_KEY, None)
    clear_assistant_state(clear_cached_status=True)
    clear_session_cache()
    client.clear_auth_token()
    if notice:
        st.session_state[AUTH_NOTICE_KEY] = notice


def validate_active_session(client: DashboardApiClient) -> bool:
    """Validate stored Bearer token against FastAPI /api/v1/auth/me (never shared-cached)."""
    token = get_auth_token()
    if not token:
        return False
    client.set_auth_token(token)
    try:
        user = client.get_me()
    except ApiClientError as err:
        if err.status_code == 401:
            msg = (
                "Your account is inactive or unavailable. Please contact an administrator."
                if err.code == "account_inactive"
                else "Your session has expired or was revoked. Please sign in again."
            )
            clear_authenticated_session(client, notice=msg)
            # Keep user on the Sign-In screen so expired admin/user sessions are never
            # silently replaced with a read-only demo session.
            st.session_state[AUTH_SHOW_LOGIN_KEY] = True
            return False
        # Do NOT forcibly log users out on transient backend blips; surface error cleanly.
        raise
    st.session_state[AUTH_USER_KEY] = {
        "id": user.get("id"),
        "email": user.get("email"),
        "display_name": user.get("display_name"),
        "role": user.get("role"),
        "is_active": user.get("is_active"),
        "email_verified": user.get("email_verified"),
    }
    return True


def perform_logout(client: DashboardApiClient) -> tuple[bool, str | None]:
    """Call FastAPI /api/v1/auth/logout before clearing local state.

    Returns (succeeded, error_message). If the backend confirms logout (200) or reports
    the session is already invalid/revoked/expired (401), local state is cleared.
    """
    sync_client_auth_token(client)
    try:
        client.logout()
    except ApiClientError as err:
        if err.status_code == 401:
            clear_authenticated_session(
                client,
                notice="Your session had already ended. You have been signed out.",
            )
            return True, None
        # Do NOT claim logout succeeded if backend did not confirm it!
        return False, f"Logout failed ({err.code}): {err.message}"

    clear_authenticated_session(client, notice="You have been signed out securely.")
    st.session_state[AUTH_SHOW_LOGIN_KEY] = True
    return True, None


def request_login_screen(client: DashboardApiClient) -> tuple[bool, str | None]:
    """End any active session (e.g., public demo) and display the Sign-In / Admin Login screen."""
    if is_authenticated():
        ok, err_msg = perform_logout(client)
        if not ok:
            return False, err_msg
    st.session_state[AUTH_SHOW_LOGIN_KEY] = True
    st.session_state.pop(AUTH_AUTO_DEMO_ERROR_KEY, None)
    return True, None


def try_start_public_demo_session(client: DashboardApiClient) -> bool:
    """Auto-start a backend-enforced read-only demo session for public portfolio visitors.

    Falls back gracefully (without retry loops) to the Sign-In screen if the backend is
    unreachable, waking up, rate-limited, or has demo mode disabled.
    """
    if is_authenticated():
        return True
    if st.session_state.get(AUTH_SHOW_LOGIN_KEY) or st.session_state.get(AUTH_AUTO_DEMO_ERROR_KEY):
        return False
    try:
        resp = client.login_demo()
        store_authenticated_session(client, resp)
        return True
    except ApiClientError as err:
        if err.is_connection_error:
            msg = (
                f"Cannot reach FastAPI backend at `{client.base_url}`. "
                "The service may be waking up — click Explore Demo or sign in below."
            )
        elif err.status_code == 429:
            msg = "Too many demo sessions requested. Please wait a few minutes and try again."
        elif err.status_code == 403 and err.code == "demo_disabled":
            msg = "Public read-only demo mode is disabled on this backend. Please sign in."
        elif err.status_code == 503:
            msg = "Public demo mode is not configured on this backend. Please sign in."
        else:
            msg = f"Could not start public read-only demo ({err.code}). Please sign in."
        st.session_state[AUTH_AUTO_DEMO_ERROR_KEY] = msg
        st.session_state[AUTH_SHOW_LOGIN_KEY] = True
        return False


def handle_protected_api_error(client: DashboardApiClient, err: ApiClientError) -> bool:
    """If a protected request returns 401, clear session & return True so caller reruns."""
    if err.status_code == 401 and get_auth_token():
        msg = (
            "Your account is inactive or unavailable."
            if err.code == "account_inactive"
            else "Your session expired or was revoked. Please sign in again."
        )
        clear_authenticated_session(client, notice=msg)
        return True
    return False


def enforce_standalone_page_auth(client: DashboardApiClient) -> bool:
    """Shared auth gate for legacy standalone dashboard/app/pages/*.py wrappers.

    Preserves backward-compatible page entrypoints while preventing bypass of Home.py's
    authentication screen when DASHBOARD_AUTH_ENABLED=true.
    """
    from dashboard.app.config import get_dashboard_settings
    from dashboard.app.views.auth_page import render_auth_screen

    if not get_dashboard_settings().dashboard_auth_enabled:
        return True
    if st.session_state.get("_shell_active"):
        return True
    sync_client_auth_token(client)
    if is_authenticated():
        try:
            session_ok = validate_active_session(client)
        except ApiClientError as err:
            render_auth_screen(client)
            st.error(f"Could not verify session with FastAPI ({err.code}): {err.message}")
            return False
        if session_ok:
            return True
    if (
        get_dashboard_settings().dashboard_public_demo_mode
        and not st.session_state.get(AUTH_SHOW_LOGIN_KEY)
        and not st.session_state.get(AUTH_AUTO_DEMO_ERROR_KEY)
        and try_start_public_demo_session(client)
    ):
        return True
    render_auth_screen(client)
    return False
