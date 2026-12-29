"""Dynamic Dark/Light Industrial CSS theme manager backed by st.session_state."""

from __future__ import annotations

import streamlit as st

from dashboard.app.design_system.tokens import (
    FONT_MONO,
    FONT_SANS,
    SEMANTIC,
    ThemeMode,
    ThemeTokens,
    get_theme_tokens,
)

THEME_STATE_KEY = "pdm_theme_mode"


def get_theme_mode() -> ThemeMode:
    """Return active session theme mode ('dark' default, 'light' optional)."""
    raw = str(st.session_state.get(THEME_STATE_KEY, "dark")).lower().strip()
    return "light" if raw == "light" else "dark"


def set_theme_mode(mode: str) -> ThemeMode:
    """Persist selected theme mode for the current Streamlit user session."""
    normalized: ThemeMode = "light" if str(mode).lower().strip() == "light" else "dark"
    st.session_state[THEME_STATE_KEY] = normalized
    return normalized


def build_theme_css(tokens: ThemeTokens) -> str:
    """Build cohesive industrial SaaS CSS scoped strictly to active theme tokens."""
    is_light = tokens.mode == "light"
    input_bg = tokens.panel if is_light else tokens.elevated
    btn_bg = tokens.panel if is_light else tokens.elevated
    info_bg = "#EFF6FF" if is_light else "rgba(37, 99, 235, 0.14)"
    warn_bg = "#FFFBEB" if is_light else "rgba(217, 119, 6, 0.14)"
    err_bg = "#FEF2F2" if is_light else "rgba(220, 38, 38, 0.14)"
    ok_bg = "#F0FDF4" if is_light else "rgba(22, 163, 74, 0.14)"
    popover_bg = tokens.panel

    return f"""
    <style>
    :root {{
        --pdm-bg: {tokens.bg};
        --pdm-panel: {tokens.panel};
        --pdm-elevated: {tokens.elevated};
        --pdm-border: {tokens.border};
        --pdm-text: {tokens.text};
        --pdm-muted: {tokens.muted};
        --pdm-accent: {tokens.accent};
        --pdm-font-sans: {FONT_SANS};
        --pdm-font-mono: {FONT_MONO};
    }}

    /* Core layout & typography */
    html, body, [data-testid="stAppViewContainer"], .stApp {{
        background-color: {tokens.bg} !important;
        color: {tokens.text} !important;
        font-family: {FONT_SANS};
    }}
    [data-testid="stHeader"] {{
        background-color: {tokens.bg} !important;
        border-bottom: 1px solid {tokens.border};
    }}
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
        background-color: {tokens.panel} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stSidebar"] {{
        border-right: 1px solid {tokens.border};
    }}
    .block-container {{
        padding-top: 3.75rem !important;
        padding-bottom: 2.25rem !important;
        max-width: 1440px;
    }}

    /* Headings & text parity (critical for Light mode over dark base config.toml) */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong,
    label, [data-testid="stWidgetLabel"] p {{
        color: {tokens.text} !important;
    }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .pdm-muted {{
        color: {tokens.muted} !important;
    }}
    code {{
        font-family: {FONT_MONO} !important;
        background-color: {tokens.elevated} !important;
        color: {tokens.text} !important;
        border: 1px solid {tokens.border};
        border-radius: 4px;
        padding: 0.08rem 0.32rem;
        font-size: 0.84em;
    }}
    .pdm-mono {{
        font-family: {FONT_MONO};
        font-variant-numeric: tabular-nums;
    }}

    /* Sidebar navigation polish */
    [data-testid="stSidebarNav"] [data-testid="stSidebarNavLink"] {{
        border-radius: 6px;
        margin: 1px 6px;
        padding: 0.24rem 0.6rem;
        color: {tokens.muted} !important;
        transition: background-color 140ms ease, color 140ms ease;
    }}
    [data-testid="stSidebarNav"] [data-testid="stSidebarNavLink"] span,
    [data-testid="stSidebarNav"] [data-testid="stSidebarNavLink"] svg {{
        color: {tokens.muted} !important;
        fill: {tokens.muted} !important;
    }}
    [data-testid="stSidebarNav"] [aria-current="page"] span,
    [data-testid="stSidebarNav"] [aria-current="page"] svg {{
        color: {tokens.text} !important;
        fill: {tokens.text} !important;
    }}
    [data-testid="stSidebarNav"] [data-testid="stSidebarNavLink"]:hover {{
        background-color: {tokens.hover_bg} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stSidebarNav"] [aria-current="page"] {{
        background-color: {tokens.elevated} !important;
        color: {tokens.text} !important;
        border-left: 3px solid {tokens.accent};
        font-weight: 600;
    }}
    [data-testid="stSidebarNavSeparator"],
    [data-testid="stNavSectionHeader"] {{
        color: {tokens.muted} !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        font-weight: 700 !important;
    }}

    /* Controls, inputs, React Aria selects/multiselects, popovers, buttons, tabs & expanders */
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] [role="group"],
    [data-testid="stMultiSelect"] [role="group"],
    [data-baseweb="input"] > div {{
        background-color: {input_bg} !important;
        color: {tokens.text} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 6px !important;
    }}
    [data-testid="stSelectbox"] input[role="combobox"],
    [data-testid="stMultiSelect"] input[role="combobox"] {{
        background-color: transparent !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stSelectbox"] button,
    [data-testid="stSelectbox"] svg,
    [data-testid="stMultiSelect"] button,
    [data-testid="stMultiSelect"] svg {{
        color: {tokens.text} !important;
        fill: {tokens.text} !important;
    }}
    [data-testid="stMultiSelectTagsContainer"] [data-tag] {{
        background-color: {tokens.accent} !important;
        color: #FFFFFF !important;
        border-radius: 4px !important;
    }}
    [data-testid="stMultiSelectTagsContainer"] [data-tag] span,
    [data-testid="stMultiSelectTagsContainer"] [data-tag] button,
    [data-testid="stMultiSelectTagsContainer"] [data-tag] svg {{
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }}
    [data-testid="stMultiSelect"] [role="group"] span[role="group"] {{
        background-color: transparent !important;
        border: none !important;
    }}
    [role="listbox"],
    [data-testid="stSelectboxVirtualDropdown"],
    [data-testid="stMultiSelect"] [role="dialog"] {{
        background-color: {popover_bg} !important;
        color: {tokens.text} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 6px !important;
    }}
    [role="option"] {{
        background-color: transparent !important;
        color: {tokens.text} !important;
    }}
    [role="option"]:hover,
    [role="option"][data-focused="true"],
    [role="option"][aria-selected="true"] {{
        background-color: {tokens.hover_bg} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stJson"],
    [data-testid="stCodeBlock"] pre {{
        background-color: {tokens.elevated} !important;
        color: {tokens.text} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 6px !important;
    }}
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stSelectbox"] input::placeholder,
    [data-testid="stMultiSelect"] input::placeholder {{
        color: {tokens.muted} !important;
        opacity: 0.78 !important;
    }}
    [data-testid="stButton"] button:not([kind="primary"]) {{
        background-color: {btn_bg} !important;
        color: {tokens.text} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 6px;
        transition: border-color 140ms ease, background-color 140ms ease;
    }}
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stFormSubmitButton"] button[kind="primary"] {{
        background-color: {tokens.accent} !important;
        color: #FFFFFF !important;
        border: 1px solid {tokens.accent} !important;
        border-radius: 6px;
    }}
    [data-testid="stButton"] button[kind="primary"] p,
    [data-testid="stButton"] button[kind="primary"] span,
    [data-testid="stFormSubmitButton"] button[kind="primary"] p,
    [data-testid="stFormSubmitButton"] button[kind="primary"] span {{
        color: #FFFFFF !important;
    }}
    [data-testid="stTextInput"] button {{
        background-color: {tokens.elevated} !important;
        color: {tokens.text} !important;
        border-color: {tokens.border} !important;
    }}
    [data-testid="stTextInput"] button svg {{
        fill: {tokens.text} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stButton"] button:not([kind="primary"]):hover:not(:disabled) {{
        border-color: {tokens.accent} !important;
        background-color: {tokens.hover_bg} !important;
    }}
    [data-testid="stButton"] button:disabled {{
        opacity: 0.45 !important;
    }}
    [data-testid="stExpander"] {{
        background-color: {tokens.panel} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 8px;
        overflow: hidden;
    }}
    [data-testid="stExpander"] details,
    [data-testid="stExpanderDetails"] {{
        background-color: {tokens.panel} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stExpander"] summary {{
        background-color: {tokens.panel} !important;
        color: {tokens.text} !important;
        border-radius: 7px;
        transition: background-color 140ms ease, color 140ms ease;
    }}
    [data-testid="stExpander"] summary:hover {{
        background-color: {tokens.hover_bg} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stExpander"] summary:focus-visible {{
        background-color: {tokens.hover_bg} !important;
        outline: 2px solid {tokens.accent} !important;
        outline-offset: -2px;
    }}
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary svg {{
        color: {tokens.text} !important;
        fill: {tokens.text} !important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {tokens.panel} !important;
        border-color: {tokens.border} !important;
        border-radius: 8px;
    }}
    [data-testid="stTabs"] [role="tab"] {{
        color: {tokens.muted} !important;
    }}
    [data-testid="stTabs"] [aria-selected="true"] {{
        color: {tokens.text} !important;
        border-bottom-color: {tokens.accent} !important;
        font-weight: 600;
    }}
    [data-testid="stMetric"] {{
        background-color: {tokens.panel};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        box-shadow: {tokens.shadow};
    }}
    [data-testid="stMetricLabel"] p {{
        color: {tokens.muted} !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    [data-testid="stMetricValue"] {{
        color: {tokens.text} !important;
        font-variant-numeric: tabular-nums;
    }}
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] > div {{
        border: 1px solid {tokens.border};
        border-radius: 8px;
    }}
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
        color: {tokens.text} !important;
    }}
    [data-testid="stCheckbox"] label span,
    [data-testid="stToggle"] label span {{
        color: {tokens.text} !important;
    }}
    [data-testid="stAlert"] {{
        border-radius: 8px;
        border: 1px solid {tokens.border};
    }}
    [data-testid="stAlertContainer"] {{
        background-color: {info_bg} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 8px !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stAlertContainer"] p,
    [data-testid="stAlertContainer"] div {{
        color: {tokens.text} !important;
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
        background-color: {warn_bg} !important;
        border-color: {SEMANTIC["warning"]} !important;
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
        background-color: {info_bg} !important;
        border-color: {tokens.accent} !important;
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
        background-color: {err_bg} !important;
        border-color: {SEMANTIC["critical"]} !important;
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
        background-color: {ok_bg} !important;
        border-color: {SEMANTIC["healthy"]} !important;
    }}
    [data-testid="stNotificationContentInfo"],
    div[data-baseweb="notification"][kind="info"] {{
        background-color: {info_bg} !important;
    }}
    div[data-baseweb="notification"][kind="warning"] {{
        background-color: {warn_bg} !important;
    }}
    div[data-baseweb="notification"][kind="negative"] {{
        background-color: {err_bg} !important;
    }}
    div[data-baseweb="notification"][kind="positive"] {{
        background-color: {ok_bg} !important;
    }}
    hr {{
        border-color: {tokens.border} !important;
    }}

    /* Enterprise Command Center reusable classes */
    .pdm-brand {{
        padding: 0.25rem 0 0.75rem 0;
        border-bottom: 1px solid {tokens.border};
        margin-bottom: 0.5rem;
    }}
    .pdm-brand-title {{
        font-size: 0.95rem;
        font-weight: 700;
        color: {tokens.text};
        letter-spacing: -0.01em;
        line-height: 1.2;
    }}
    .pdm-brand-sub {{
        font-size: 0.72rem;
        color: {tokens.muted};
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.15rem;
    }}
    .pdm-page-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        padding-bottom: 0.85rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid {tokens.border};
    }}
    .pdm-eyebrow {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: {tokens.accent};
        margin-bottom: 0.2rem;
    }}
    .pdm-page-title {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {tokens.text};
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }}
    .pdm-page-subtitle {{
        font-size: 0.9rem;
        color: {tokens.muted};
        margin-top: 0.28rem;
        line-height: 1.4;
    }}
    .pdm-kpi-card {{
        background-color: {tokens.panel};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 0.85rem 1rem;
        box-shadow: {tokens.shadow};
        height: 100%;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 140ms ease;
    }}
    .pdm-kpi-card:hover {{
        border-color: {tokens.accent};
    }}
    .pdm-kpi-label {{
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: {tokens.muted};
        margin-bottom: 0.35rem;
        overflow-wrap: break-word;
    }}
    .pdm-kpi-value {{
        font-size: clamp(1.18rem, 1.55vw, 1.55rem);
        font-weight: 700;
        color: {tokens.text};
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
        white-space: nowrap;
    }}
    .pdm-kpi-sub {{
        font-size: 0.78rem;
        color: {tokens.muted};
        margin-top: 0.3rem;
    }}
    .pdm-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        color: {tokens.badge_text};
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        white-space: nowrap;
    }}
    .pdm-empty {{
        background-color: {tokens.panel};
        border: 1px dashed {tokens.border};
        border-radius: 8px;
        padding: 1.35rem 1.2rem;
        text-align: center;
        color: {tokens.muted};
        margin: 0.5rem 0;
    }}
    .pdm-empty-title {{
        font-size: 0.96rem;
        font-weight: 600;
        color: {tokens.text};
        margin-bottom: 0.25rem;
    }}
    .pdm-empty-hint {{
        font-size: 0.84rem;
        color: {tokens.muted};
    }}
    .pdm-skeleton {{
        height: 14px;
        border-radius: 6px;
        background-color: {tokens.elevated};
        border: 1px solid {tokens.border};
        margin-bottom: 0.55rem;
    }}
    .pdm-status-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }}
    .pdm-scope-note {{
        font-size: 0.78rem;
        color: {tokens.muted};
        background-color: {tokens.elevated};
        border: 1px solid {tokens.border};
        border-radius: 6px;
        padding: 0.42rem 0.68rem;
        margin: 0.35rem 0 0.7rem 0;
    }}
    /* AI Maintenance Assistant chat & evidence card styling (stable selectors only) */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{
        background: {tokens.bg} !important;
        background-color: {tokens.bg} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stBottom"] {{
        border-top: 1px solid {tokens.border};
    }}
    [data-testid="stChatMessage"] {{
        background-color: {tokens.panel} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 8px !important;
        padding: 0.75rem 0.95rem !important;
        margin-bottom: 0.65rem !important;
        box-shadow: {tokens.shadow};
    }}
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div {{
        background-color: {input_bg} !important;
        border-color: {tokens.border} !important;
        border-radius: 8px !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stChatInput"]:has(textarea:disabled),
    [data-testid="stChatInput"]:has(textarea:disabled) > div {{
        background-color: {tokens.elevated} !important;
        border-color: {tokens.border} !important;
    }}
    [data-testid="stChatInput"] textarea {{
        background-color: {input_bg} !important;
        color: {tokens.text} !important;
    }}
    [data-testid="stChatInput"] textarea:disabled {{
        background-color: {tokens.elevated} !important;
        color: {tokens.muted} !important;
        -webkit-text-fill-color: {tokens.muted} !important;
        opacity: 1 !important;
        cursor: not-allowed !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInput"] textarea:disabled::placeholder {{
        color: {tokens.muted} !important;
        -webkit-text-fill-color: {tokens.muted} !important;
        opacity: 1 !important;
    }}
    [data-testid="stChatInput"] button {{
        background-color: {tokens.elevated} !important;
        color: {tokens.text} !important;
        border: 1px solid {tokens.border} !important;
        border-radius: 6px !important;
    }}
    [data-testid="stChatInput"] button:disabled {{
        opacity: 0.55 !important;
        cursor: not-allowed !important;
    }}
    [data-testid="stChatInput"] button svg {{
        fill: {tokens.text} !important;
        color: {tokens.text} !important;
    }}
    .pdm-evidence-card {{
        background-color: {tokens.elevated};
        border: 1px solid {tokens.border};
        border-radius: 6px;
        padding: 0.55rem 0.75rem;
        margin: 0.4rem 0 0.25rem 0;
    }}
    .pdm-evidence-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-bottom: 0.25rem;
    }}
    .pdm-evidence-summary {{
        font-size: 0.86rem;
        color: {tokens.text};
        font-weight: 500;
    }}
    .pdm-evidence-note {{
        font-size: 0.75rem;
        color: {tokens.muted};
        margin-top: 0.15rem;
    }}
    /* Responsive polish for narrower desktop/tablet viewports */
    @media (max-width: 1100px) {{
        .block-container {{
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }}
        .pdm-kpi-card {{
            min-height: 98px;
            padding: 0.7rem 0.8rem;
        }}
        .pdm-kpi-value {{
            font-size: 1.32rem;
        }}
        .pdm-page-header {{
            flex-direction: column;
            gap: 0.5rem;
        }}
        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
    }}
    /* Compact sidebar vertical rhythm so admin Log Out stays above the fold */
    [data-testid="stSidebarContent"] hr {{
        margin: 0.5rem 0 !important;
    }}
    [data-testid="stSidebar"] .pdm-brand {{
        padding: 0.15rem 0 0.45rem 0;
        margin-bottom: 0.25rem;
    }}
    </style>
    """


def apply_theme(mode: str | None = None) -> ThemeTokens:
    """Inject active theme CSS into the Streamlit page and return active ThemeTokens."""
    active_mode = set_theme_mode(mode) if mode is not None else get_theme_mode()
    tokens = get_theme_tokens(active_mode)
    st.markdown(build_theme_css(tokens), unsafe_allow_html=True)
    return tokens
