"""Centralized Plotly chart theme helper synchronized with Dark/Light Industrial tokens."""

from __future__ import annotations

import plotly.graph_objects as go

from dashboard.app.design_system.tokens import FONT_SANS, get_theme_tokens


def apply_chart_theme(
    fig: go.Figure,
    mode: str | None = None,
    *,
    title: str | None = None,
    height: int = 340,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply consistent Dark/Light Industrial styling across every Plotly figure."""
    tokens = get_theme_tokens(mode)
    plotly_template = "plotly_dark" if tokens.mode == "dark" else "plotly_white"

    layout_kwargs: dict = {
        "template": plotly_template,
        "paper_bgcolor": tokens.panel,
        "plot_bgcolor": tokens.panel,
        "font": {"family": FONT_SANS, "color": tokens.text, "size": 12},
        "height": height,
        "margin": margin or {"l": 24, "r": 24, "t": 54, "b": 44},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(0,0,0,0)",
            "font": {"color": tokens.muted, "size": 11},
        },
        "hoverlabel": {
            "bgcolor": tokens.elevated,
            "bordercolor": tokens.border,
            "font": {"family": FONT_SANS, "color": tokens.text, "size": 12},
        },
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 14, "color": tokens.text},
            "x": 0.02,
            "xanchor": "left",
        }

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=tokens.grid,
        linecolor=tokens.border,
        zerolinecolor=tokens.border,
        tickfont={"color": tokens.muted, "size": 11},
        title_font={"color": tokens.muted, "size": 12},
    )
    fig.update_yaxes(
        gridcolor=tokens.grid,
        linecolor=tokens.border,
        zerolinecolor=tokens.border,
        tickfont={"color": tokens.muted, "size": 11},
        title_font={"color": tokens.muted, "size": 12},
    )
    if xaxis_title is not None:
        fig.update_xaxes(title_text=xaxis_title)
    if yaxis_title is not None:
        fig.update_yaxes(title_text=yaxis_title)
    return fig
