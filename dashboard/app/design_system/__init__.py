"""Design system for the AI Industrial Predictive Maintenance Command Center."""

from dashboard.app.design_system.charts import apply_chart_theme
from dashboard.app.design_system.components import (
    render_empty_state,
    render_kpi_card,
    render_kpi_strip,
    render_loading_skeleton,
    render_page_header,
    render_status_badge,
    render_status_badge_row,
    render_toast,
)
from dashboard.app.design_system.theme import apply_theme, get_theme_mode, set_theme_mode
from dashboard.app.design_system.tokens import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    SEMANTIC,
    ThemeTokens,
    get_theme_tokens,
)

__all__ = [
    "DARK_TOKENS",
    "LIGHT_TOKENS",
    "SEMANTIC",
    "ThemeTokens",
    "apply_chart_theme",
    "apply_theme",
    "get_theme_mode",
    "get_theme_tokens",
    "render_empty_state",
    "render_kpi_card",
    "render_kpi_strip",
    "render_loading_skeleton",
    "render_page_header",
    "render_status_badge",
    "render_status_badge_row",
    "render_toast",
    "set_theme_mode",
]
