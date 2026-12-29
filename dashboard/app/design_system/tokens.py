"""Design tokens for Dark Industrial (default) and Light Industrial themes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ThemeMode = Literal["dark", "light"]

# Semantic status colors (consistent across both themes, WCAG AA tuned)
SEMANTIC: dict[str, str] = {
    "healthy": "#16A34A",
    "warning": "#D97706",
    "critical": "#DC2626",
    "anomaly": "#8B5CF6",
    "idle": "#64748B",
    "info": "#2563EB",
}

FONT_SANS = (
    '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, '
    '"Helvetica Neue", Arial, sans-serif'
)
FONT_MONO = (
    '"JetBrains Mono", "Cascadia Mono", "SFMono-Regular", Consolas, '
    '"Liberation Mono", Menlo, monospace'
)


@dataclass(frozen=True)
class ThemeTokens:
    mode: ThemeMode
    bg: str
    panel: str
    elevated: str
    border: str
    text: str
    muted: str
    accent: str
    accent_hover: str
    grid: str
    hover_bg: str
    badge_text: str
    shadow: str


DARK_TOKENS = ThemeTokens(
    mode="dark",
    bg="#0B0F14",
    panel="#121821",
    elevated="#18202C",
    border="#253041",
    text="#E6EDF3",
    muted="#8B9BB0",
    accent="#3B82F6",
    accent_hover="#60A5FA",
    grid="#1E293B",
    hover_bg="#1E293B",
    badge_text="#FFFFFF",
    shadow="0 1px 2px rgba(0, 0, 0, 0.35)",
)

LIGHT_TOKENS = ThemeTokens(
    mode="light",
    bg="#F4F6F9",
    panel="#FFFFFF",
    elevated="#EDF1F5",
    border="#D5DCE4",
    text="#111827",
    muted="#4B5563",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    grid="#E2E8F0",
    hover_bg="#E2E8F0",
    badge_text="#FFFFFF",
    shadow="0 1px 2px rgba(15, 23, 42, 0.06)",
)


def get_theme_tokens(mode: str | None = None) -> ThemeTokens:
    """Resolve ThemeTokens safely, defaulting to Dark Industrial."""
    if str(mode or "dark").lower().strip() == "light":
        return LIGHT_TOKENS
    return DARK_TOKENS
