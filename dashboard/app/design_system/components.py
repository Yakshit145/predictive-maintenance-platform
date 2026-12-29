"""Reusable enterprise UI primitives for the Predictive Maintenance Command Center."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from dashboard.app.design_system.tokens import get_theme_tokens


def render_themed_dataframe(
    df: Any,
    *,
    hide_index: bool = True,
    column_config: dict[str, Any] | None = None,
    height: int | str = "auto",
    use_container_width: bool = True,
    theme_mode: str | None = None,
) -> None:
    """Render st.dataframe with Pandas Styler cell theming for Light Industrial parity.

    Uses official Pandas Styler + Streamlit APIs so table row interiors match Light
    Industrial (#FFFFFF / #111827) even when config.toml base is dark, while keeping
    native sorting, scrolling, and ProgressColumn/NumberColumn widgets intact.
    """
    resolved_mode = (
        theme_mode
        if theme_mode is not None
        else str(st.session_state.get("pdm_theme_mode", "dark"))
    )
    tokens = get_theme_tokens(resolved_mode)
    if tokens.mode == "light" and hasattr(df, "style") and not getattr(df, "empty", False):
        configured = set((column_config or {}).keys())
        fmt_map: dict[str, str] = {}
        for col in getattr(df, "columns", ()):
            if col not in configured and str(df[col].dtype).startswith("float"):
                fmt_map[col] = "{:.4f}"
        styler = df.style.set_properties(
            **{
                "background-color": tokens.panel,
                "color": tokens.text,
            }
        )
        if fmt_map:
            styler = styler.format(fmt_map, na_rep="—")
        st.dataframe(
            styler,
            use_container_width=use_container_width,
            hide_index=hide_index,
            column_config=column_config,
            height=height,
        )
        return
    st.dataframe(
        df,
        use_container_width=use_container_width,
        hide_index=hide_index,
        column_config=column_config,
        height=height,
    )


def render_page_header(
    title: str,
    subtitle: str,
    *,
    eyebrow: str | None = None,
    badge_text: str | None = None,
    badge_color: str | None = None,
) -> None:
    """Render a consistent enterprise page header with optional eyebrow and status pill."""
    eyebrow_html = f'<div class="pdm-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    badge_html = ""
    if badge_text and badge_color:
        badge_html = (
            f'<span class="pdm-badge" style="background:{html.escape(badge_color)};">'
            f"{html.escape(badge_text)}</span>"
        )
    st.markdown(
        f"""
        <div class="pdm-page-header">
            <div>
                {eyebrow_html}
                <h1 class="pdm-page-title">{html.escape(title)}</h1>
                <div class="pdm-page-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    *,
    subtitle: str | None = None,
    accent_color: str | None = None,
    mono: bool = False,
) -> None:
    """Render a single compact KPI card with optional left semantic accent stripe."""
    border_style = f"border-left: 3px solid {html.escape(accent_color)};" if accent_color else ""
    value_cls = "pdm-kpi-value pdm-mono" if mono else "pdm-kpi-value"
    sub_html = f'<div class="pdm-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="pdm-kpi-card" style="{border_style}">
            <div class="pdm-kpi-label">{html.escape(label)}</div>
            <div class="{value_cls}">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[dict[str, Any]]) -> None:
    """Render a responsive horizontal strip of KPI cards."""
    if not items:
        return
    cols = st.columns(len(items))
    for col, item in zip(cols, items, strict=True):
        with col:
            render_kpi_card(
                label=str(item["label"]),
                value=str(item["value"]),
                subtitle=item.get("subtitle"),
                accent_color=item.get("accent_color"),
                mono=bool(item.get("mono", False)),
            )


def render_status_badge(label: str, color: str, *, prefix: str | None = None) -> None:
    """Render a semantic rounded status pill."""
    text = f"{prefix}: {label}" if prefix else label
    st.markdown(
        f'<span class="pdm-badge" style="background:{html.escape(color)};">'
        f"{html.escape(text)}</span>",
        unsafe_allow_html=True,
    )


def render_status_badge_row(badges: list[tuple[str, str]]) -> None:
    """Render multiple status pills inline."""
    pills = " ".join(
        f'<span class="pdm-badge" style="background:{html.escape(color)};">'
        f"{html.escape(label)}</span>"
        for label, color in badges
    )
    st.markdown(f'<div style="display:flex;gap:0.5rem;flex-wrap:wrap;">{pills}</div>', True)


def render_empty_state(title: str, hint: str | None = None) -> None:
    """Render a clean bordered empty-state panel."""
    hint_html = f'<div class="pdm-empty-hint">{html.escape(hint)}</div>' if hint else ""
    st.markdown(
        f"""
        <div class="pdm-empty">
            <div class="pdm-empty-title">{html.escape(title)}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_loading_skeleton(rows: int = 3) -> None:
    """Render restrained static placeholder bars while async content initializes."""
    widths = ["92%", "78%", "64%", "85%"]
    bars = "".join(
        f'<div class="pdm-skeleton" style="width:{widths[i % len(widths)]};"></div>'
        for i in range(max(1, rows))
    )
    st.markdown(bars, unsafe_allow_html=True)


def render_toast(message: str) -> None:
    """Safely emit a native Streamlit toast notification when supported."""
    if hasattr(st, "toast"):
        st.toast(message)
