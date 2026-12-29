"""Administration entry point (reserved placeholder — full Admin Control Center in later phase)."""

from __future__ import annotations

import streamlit as st

from dashboard.app.auth_state import get_current_user, is_admin
from dashboard.app.components.styles import apply_page_styles
from dashboard.app.design_system.components import render_page_header
from dashboard.app.design_system.tokens import SEMANTIC


def render() -> None:
    apply_page_styles()

    # Defense-in-depth UI check (authoritative enforcement always lives in FastAPI).
    if not is_admin():
        st.error(
            "**403 — Administrator privileges required.** "
            "This area is restricted to `admin` accounts and enforced by FastAPI."
        )
        return

    user = get_current_user() or {}
    render_page_header(
        "Administration",
        "Reserved entry point for user governance, role assignments, and audit log review.",
        eyebrow="Admin · Control Center",
        badge_text="ADMIN",
        badge_color=SEMANTIC["anomaly"],
    )
    st.info(
        "Full Admin Control Center (user activation, role changes, and live audit log explorer) "
        "is planned for a later phase. The backend `/api/v1/admin/*` endpoints are already active "
        "and enforced."
    )
    with st.container(border=True):
        st.markdown("#### Current Administrator Session")
        st.markdown(
            f"- **Display Name:** `{user.get('display_name') or '—'}`\n"
            f"- **Email:** `{user.get('email') or '—'}`\n"
            f"- **Role:** `{str(user.get('role') or 'user').upper()}`\n"
            f"- **Email Verified:** `{bool(user.get('email_verified'))}`"
        )
