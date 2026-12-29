"""Unit tests for Phase E1 design system tokens, theming, Plotly styling, and navigation shell."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from dashboard.app.design_system.charts import apply_chart_theme
from dashboard.app.design_system.components import render_themed_dataframe
from dashboard.app.design_system.theme import build_theme_css
from dashboard.app.design_system.tokens import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    SEMANTIC,
    get_theme_tokens,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_theme_tokens_and_fallback() -> None:
    assert get_theme_tokens("dark") == DARK_TOKENS
    assert get_theme_tokens("light") == LIGHT_TOKENS
    assert get_theme_tokens("LIGHT") == LIGHT_TOKENS
    assert get_theme_tokens("unknown") == DARK_TOKENS
    assert DARK_TOKENS.bg == "#0B0F14"
    assert DARK_TOKENS.panel == "#121821"
    assert LIGHT_TOKENS.bg == "#F4F6F9"
    assert LIGHT_TOKENS.panel == "#FFFFFF"
    for key in ("healthy", "warning", "critical", "anomaly", "idle", "info"):
        assert SEMANTIC[key].startswith("#")


def test_build_theme_css_reflects_dark_and_light_tokens() -> None:
    dark_css = build_theme_css(DARK_TOKENS)
    light_css = build_theme_css(LIGHT_TOKENS)

    assert DARK_TOKENS.bg in dark_css
    assert DARK_TOKENS.panel in dark_css
    assert DARK_TOKENS.text in dark_css
    assert LIGHT_TOKENS.bg in light_css
    assert LIGHT_TOKENS.panel in light_css
    assert LIGHT_TOKENS.text in light_css
    assert "pdm-kpi-card" in dark_css
    assert "pdm-page-header" in light_css
    assert '[data-testid="stSelectbox"] [role="group"]' in light_css
    assert '[data-testid="stMultiSelect"] [role="group"]' in light_css
    assert '[role="listbox"]' in light_css
    assert "emotion-cache" not in light_css
    assert "emotion-cache" not in dark_css


def test_config_toml_declares_dual_native_themes() -> None:
    cfg = (PROJECT_ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
    for section in (
        "[theme.dark]",
        "[theme.dark.sidebar]",
        "[theme.light]",
        "[theme.light.sidebar]",
    ):
        assert section in cfg
    assert "dataframeHeaderBackgroundColor" in cfg
    assert "dataframeBorderColor" in cfg


def test_render_themed_dataframe_styles_light_only() -> None:
    df = pd.DataFrame({"Machine": ["FD001-E001"], "RUL": [42.5]})
    with patch("dashboard.app.design_system.components.st.dataframe") as mock_df:
        render_themed_dataframe(df, theme_mode="dark")
        dark_arg = mock_df.call_args[0][0]
        assert isinstance(dark_arg, pd.DataFrame)

        render_themed_dataframe(df, theme_mode="light")
        light_arg = mock_df.call_args[0][0]
        assert isinstance(light_arg, pd.io.formats.style.Styler)
        html = light_arg.to_html()
        assert LIGHT_TOKENS.panel in html
        assert LIGHT_TOKENS.text in html


def test_apply_chart_theme_syncs_dark_and_light_palettes() -> None:
    fig_dark = apply_chart_theme(go.Figure(), mode="dark", title="Dark Test")
    fig_light = apply_chart_theme(go.Figure(), mode="light", title="Light Test")

    assert fig_dark.layout.paper_bgcolor == DARK_TOKENS.panel
    assert fig_dark.layout.plot_bgcolor == DARK_TOKENS.panel
    assert fig_dark.layout.font.color == DARK_TOKENS.text

    assert fig_light.layout.paper_bgcolor == LIGHT_TOKENS.panel
    assert fig_light.layout.plot_bgcolor == LIGHT_TOKENS.panel
    assert fig_light.layout.font.color == LIGHT_TOKENS.text


def test_home_shell_has_grouped_navigation_and_theme_toggle(monkeypatch) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    get_dashboard_settings.cache_clear()
    home_src = (PROJECT_ROOT / "dashboard/app/Home.py").read_text(encoding="utf-8")
    for section in ('"MONITOR"', '"OPERATIONS"', '"INTELLIGENCE"'):
        assert section in home_src
    assert "st.navigation(" in home_src
    assert "Light Theme" in home_src

    mock_client = MagicMock()
    mock_client.base_url = "http://127.0.0.1:8000"
    mock_client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    mock_client.get_overview.return_value = {
        "total_machines": 100,
        "idle_no_data": 100,
        "healthy": 0,
        "warning": 0,
        "critical": 0,
        "anomaly_flagged": 0,
        "active_alerts": 0,
        "critical_alerts": 0,
        "machines_with_predictions": 0,
        "avg_predicted_rul": None,
    }
    mock_client.get_machines.return_value = {"items": [], "total": 0}
    mock_client.get_alerts.return_value = {"items": [], "total": 0}

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception
    assert any(t.label == "Light Theme" for t in at.toggle)
    assert "pdm_theme_mode" not in at.session_state or at.session_state["pdm_theme_mode"] == "dark"

    toggle = next(t for t in at.toggle if t.label == "Light Theme")
    toggle.set_value(True).run()
    assert not at.exception
    assert at.session_state["pdm_theme_mode"] == "light"
