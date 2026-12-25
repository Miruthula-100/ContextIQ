"""
app.py — ContextIQ Premium Analytics Dashboard (Streamlit + Altair).

Frontend redesign only: reads exclusively from real outputs produced by
`python main.py` inside outputs/ and data/. Preserves dashboard/data_utils.py
and never recalculates core scoring logic or fabricates missing metrics.

Launch locally on Windows PowerShell:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys
from typing import Dict, List

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from auth import (
    get_current_user_display,
    init_auth_state,
    is_authenticated,
    logout,
)
from dashboard.login import render_login_page
from dashboard.data_utils import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    IRRELEVANT_THRESHOLD,
    RELEVANT_THRESHOLD,
    SAMPLE_MULTIPLIER,
    DashboardData,
    compute_overview_metrics,
    filter_recommendations,
    filter_scored_urls,
    load_dashboard_data,
)


# ---------------------------------------------------------------------------
# Page Config & Design Tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ContextIQ · Advertising Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "navy": "#0F172A",
    "charcoal": "#111827",
    "slate_900": "#1E293B",
    "slate_600": "#475569",
    "slate_500": "#64748B",
    "slate_200": "#E2E8F0",
    "bg": "#F4F6FA",
    "surface": "#FFFFFF",
    "blue": "#2563EB",
    "blue_soft": "#DBEAFE",
    "violet": "#7C3AED",
    "violet_soft": "#EDE9FE",
    "emerald": "#059669",
    "emerald_soft": "#D1FAE5",
    "amber": "#D97706",
    "amber_soft": "#FEF3C7",
    "rose": "#DC2626",
    "rose_soft": "#FEE2E2",
}

NAV_ITEMS = [
    ("Overview", "◉"),
    ("Relevance Intelligence", "◈"),
    ("Match Audit", "◎"),
    ("Missed Opportunities", "✦"),
    ("Recommendations", "⬡"),
    ("Production Feedback Loop", "⟳"),
]

LOGO_SVG = """
<svg width="38" height="38" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="ContextIQ logo">
  <defs>
    <linearGradient id="ciqGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#3B82F6"/>
      <stop offset="100%" stop-color="#8B5CF6"/>
    </linearGradient>
  </defs>
  <rect width="40" height="40" rx="10" fill="url(#ciqGrad)"/>
  <circle cx="20" cy="20" r="10.5" stroke="white" stroke-width="2.1" stroke-opacity="0.92"/>
  <circle cx="20" cy="20" r="4.6" stroke="white" stroke-width="2.0"/>
  <line x1="20" y1="6.5" x2="20" y2="11.5" stroke="white" stroke-width="2.0" stroke-linecap="round"/>
  <line x1="20" y1="28.5" x2="20" y2="33.5" stroke="white" stroke-width="2.0" stroke-linecap="round"/>
  <line x1="6.5" y1="20" x2="11.5" y2="20" stroke="white" stroke-width="2.0" stroke-linecap="round"/>
  <line x1="28.5" y1="20" x2="33.5" y2="20" stroke="white" stroke-width="2.0" stroke-linecap="round"/>
  <circle cx="28.5" cy="11.5" r="2.6" fill="#E0E7FF"/>
</svg>
"""


def _inject_theme_css() -> None:
    st.markdown(
        """
        <style>
        /* Import crisp UI font gracefully with system fallback */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Soft slate canvas */
        .stApp {
            background-color: #F4F6FA;
            color: #0F172A;
        }
        .block-container {
            padding-top: 3.25rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
            max-width: 1480px;
        }
        @media (max-width: 1280px) {
            .block-container {
                padding-top: 3.35rem !important;
                padding-left: 1.25rem !important;
                padding-right: 1.25rem !important;
            }
        }

        /* Hide default Streamlit header chrome clutter while preserving sidebar toggle */
        header[data-testid="stHeader"] {
            background: transparent;
            height: 3.1rem;
            pointer-events: none;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
        header[data-testid="stHeader"] [data-testid="stToolbar"] {
            pointer-events: auto;
        }
        footer {visibility: hidden;}

        /* ---- High-Contrast Native Sidebar Toggle (Expanded & Collapsed) ---- */
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"] button,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
        [data-testid="collapsedControl"] button {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 36px !important;
            height: 36px !important;
            min-width: 36px !important;
            min-height: 36px !important;
            padding: 0 !important;
            margin: 4px !important;
            background-color: #FFFFFF !important;
            color: #1E1B4B !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12) !important;
            opacity: 1 !important;
            visibility: visible !important;
            cursor: pointer !important;
            transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease, transform 0.12s ease !important;
        }
        [data-testid="stExpandSidebarButton"] *,
        [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
        [data-testid="stSidebarCollapseButton"] button *,
        [data-testid="stSidebarCollapseButton"] button [data-testid="stIconMaterial"],
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button *,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button [data-testid="stIconMaterial"],
        [data-testid="collapsedControl"] button * {
            color: #1E1B4B !important;
            fill: #1E1B4B !important;
            opacity: 1 !important;
        }
        [data-testid="stExpandSidebarButton"] svg,
        [data-testid="stSidebarCollapseButton"] button svg,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button svg {
            stroke: #1E1B4B !important;
            color: #1E1B4B !important;
            fill: #1E1B4B !important;
        }
        [data-testid="stExpandSidebarButton"]:hover,
        [data-testid="stSidebarCollapseButton"] button:hover,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover,
        [data-testid="collapsedControl"] button:hover {
            background-color: #F5F3FF !important;
            border-color: #7C3AED !important;
            box-shadow: 0 4px 10px rgba(124, 58, 237, 0.18) !important;
            transform: translateY(-1px);
        }
        [data-testid="stExpandSidebarButton"]:hover *,
        [data-testid="stSidebarCollapseButton"] button:hover *,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover * {
            color: #5B21B6 !important;
            fill: #5B21B6 !important;
        }
        [data-testid="stExpandSidebarButton"]:focus-visible,
        [data-testid="stSidebarCollapseButton"] button:focus-visible,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:focus-visible,
        [data-testid="collapsedControl"] button:focus-visible {
            outline: none !important;
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.28), 0 2px 6px rgba(15, 23, 42, 0.12) !important;
        }
        [data-testid="stSidebarHeader"] {
            padding-top: 0.65rem !important;
            padding-bottom: 0.35rem !important;
        }
        /* Keep collapse button clearly visible even without hovering the sidebar */
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
            opacity: 1 !important;
            visibility: visible !important;
            display: inline-flex !important;
        }

        /* ---- Deep Navy Sidebar ---- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1220 0%, #111827 60%, #0F172A 100%);
            border-right: 1px solid #1E293B;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] .stRadio > label {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.28rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 9px;
            padding: 0.56rem 0.78rem;
            margin: 0;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(148, 163, 184, 0.10);
            border-color: rgba(148, 163, 184, 0.18);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(37,99,235,0.28) 0%, rgba(124,58,237,0.18) 100%);
            border: 1px solid rgba(96,165,250,0.45);
            box-shadow: inset 3px 0 0 #60A5FA;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 0.87rem !important;
            font-weight: 500;
            color: #E2E8F0 !important;
            letter-spacing: -0.01em;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 600;
        }
        /* Hide radio circle inside sidebar nav pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"] + div {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background: rgba(37, 99, 235, 0.18);
            border: 1px solid rgba(96, 165, 250, 0.35);
            color: #FFFFFF;
            border-radius: 8px;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.42rem 0.75rem;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(37, 99, 235, 0.32);
            border-color: #60A5FA;
        }

        /* ---- Top Hero Header ---- */
        .ciq-hero {
            background: radial-gradient(circle at 88% 20%, rgba(124,58,237,0.28) 0%, rgba(15,23,42,0) 45%),
                        linear-gradient(115deg, #0B1220 0%, #152238 65%, #1E293B 100%);
            border: 1px solid #1E293B;
            border-radius: 14px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.05rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
        }
        .ciq-brand {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }
        .ciq-title {
            font-size: 1.32rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin: 0;
        }
        .ciq-subtitle {
            font-size: 0.86rem;
            font-weight: 500;
            color: #CBD5E1;
            margin: 0.14rem 0 0 0;
        }
        .ciq-tagline {
            font-size: 0.76rem;
            color: #93C5FD;
            margin: 0.12rem 0 0 0;
            letter-spacing: 0.01em;
        }
        .ciq-meta {
            text-align: right;
            min-width: 195px;
        }
        .ciq-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pill-ok { background: rgba(16,185,129,0.16); color: #6EE7B7; border: 1px solid rgba(16,185,129,0.35); }
        .pill-warn { background: rgba(245,158,11,0.18); color: #FCD34D; border: 1px solid rgba(245,158,11,0.38); }
        .pill-err { background: rgba(239,68,68,0.18); color: #FCA5A5; border: 1px solid rgba(239,68,68,0.40); }
        .ciq-run-ts {
            font-size: 0.72rem;
            color: #94A3B8;
            margin-top: 0.35rem;
            font-variant-numeric: tabular-nums;
        }

        /* ---- KPI Cards ---- */
        .ciq-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.72rem;
            margin-bottom: 1.0rem;
        }
        .ciq-kpi {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1.0rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
            position: relative;
            overflow: hidden;
        }
        .ciq-kpi:hover {
            border-color: #CBD5E1;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
        }
        .ciq-kpi::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: var(--accent, #2563EB);
        }
        .ciq-kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.30rem;
        }
        .ciq-kpi-val {
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .ciq-kpi-sub {
            font-size: 0.74rem;
            color: #64748B;
            margin-top: 0.28rem;
        }

        /* ---- Content Cards & Section Headers ---- */
        .ciq-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.0rem 1.15rem 0.75rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.85rem;
        }
        .ciq-card-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.12rem 0;
            letter-spacing: -0.01em;
        }
        .ciq-card-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin: 0 0 0.65rem 0;
        }
        .ciq-sec-header {
            margin: 0.15rem 0 0.75rem 0;
        }
        .ciq-sec-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .ciq-sec-desc {
            font-size: 0.82rem;
            color: #64748B;
            margin: 0.18rem 0 0 0;
        }

        /* ---- Badges ---- */
        .ciq-badge {
            display: inline-block;
            padding: 0.16rem 0.52rem;
            border-radius: 6px;
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-right: 0.25rem;
        }
        .b-blue { background: #DBEAFE; color: #1D4ED8; }
        .b-violet { background: #EDE9FE; color: #6D28D9; }
        .b-green { background: #D1FAE5; color: #047857; }
        .b-amber { background: #FEF3C7; color: #B45309; }
        .b-red { background: #FEE2E2; color: #B91C1C; }
        .b-slate { background: #F1F5F9; color: #334155; }

        /* ---- Banner Notices ---- */
        .ciq-notice {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 3.5px solid #2563EB;
            border-radius: 9px;
            padding: 0.62rem 0.90rem;
            font-size: 0.79rem;
            color: #1E3A8A;
            margin-bottom: 0.85rem;
        }
        .ciq-notice-amber {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 3.5px solid #D97706;
            color: #78350F;
        }
        .ciq-notice-red {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 3.5px solid #DC2626;
            color: #7F1D1D;
        }

        /* ---- Sidebar snapshot box ---- */
        .ciq-sb-brand {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.2rem 0.1rem 0.75rem 0.1rem;
            border-bottom: 1px solid #1E293B;
            margin-bottom: 0.75rem;
        }
        .ciq-sb-card {
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.72rem 0.82rem;
            margin-top: 0.9rem;
            font-size: 0.74rem;
            line-height: 1.55;
            color: #CBD5E1;
        }
        .ciq-sb-row {
            display: flex;
            justify-content: space-between;
            font-variant-numeric: tabular-nums;
        }

        /* ---- Flow steps (Feedback Loop) ---- */
        .ciq-flow {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 0.45rem;
            margin: 0.4rem 0 0.9rem 0;
        }
        .ciq-flow-step {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 9px;
            padding: 0.55rem 0.65rem;
            text-align: center;
        }
        .ciq-flow-num {
            font-size: 0.65rem;
            font-weight: 700;
            color: #7C3AED;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .ciq-flow-lbl {
            font-size: 0.74rem;
            font-weight: 600;
            color: #0F172A;
            margin-top: 0.12rem;
        }

        /* Clean white expander styling */
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            margin-bottom: 0.45rem;
        }
        /* Tabs refinement */
        button[data-baseweb="tab"] {
            font-size: 0.84rem;
            font-weight: 600;
        }
        /* Compact DataFrame border */
        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
            background: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _configure_altair() -> None:
    def ciq_theme():
        return {
            "config": {
                "background": "transparent",
                "view": {"stroke": "transparent"},
                "font": "Inter, -apple-system, Segoe UI, sans-serif",
                "axis": {
                    "domainColor": "#CBD5E1",
                    "gridColor": "#EEF2F6",
                    "gridDash": [3, 3],
                    "tickColor": "#CBD5E1",
                    "labelColor": "#475569",
                    "titleColor": "#334155",
                    "labelFontSize": 11,
                    "titleFontSize": 11.5,
                    "titleFontWeight": 600,
                },
                "legend": {
                    "labelColor": "#334155",
                    "titleColor": "#0F172A",
                    "labelFontSize": 11,
                    "titleFontSize": 11,
                    "orient": "top",
                    "symbolType": "circle",
                },
            }
        }
    alt.themes.register("contextiq", ciq_theme)
    alt.themes.enable("contextiq")


# ---------------------------------------------------------------------------
# Reusable HTML UI Primitives
# ---------------------------------------------------------------------------
def _kpi_card(label: str, value: str, sub: str, accent: str = COLORS["blue"], tooltip: str = "") -> str:
    tip = escape(tooltip or sub, quote=True)
    return (
        f'<div class="ciq-kpi" style="--accent:{accent}" title="{tip}">'
        f'<div class="ciq-kpi-label">{escape(label)}</div>'
        f'<div class="ciq-kpi-val">{escape(value)}</div>'
        f'<div class="ciq-kpi-sub">{escape(sub)}</div>'
        f"</div>"
    )


def _section_header(title: str, description: str) -> None:
    st.markdown(
        f'<div class="ciq-sec-header">'
        f'<div class="ciq-sec-title">{escape(title)}</div>'
        f'<div class="ciq-sec-desc">{escape(description)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _card_open(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="ciq-card-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ciq-card"><div class="ciq-card-title">{escape(title)}</div>{sub_html}',
        unsafe_allow_html=True,
    )


def _card_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def _badge(text: str, variant: str = "slate") -> str:
    return f'<span class="ciq-badge b-{variant}">{escape(text)}</span>'


def _extract_host_fast(url_series: pd.Series) -> pd.Series:
    """Fast host extraction solely for display aggregation (no scoring logic)."""
    cleaned = url_series.astype(str).str.strip().str.lower()
    cleaned = cleaned.str.replace(r"^https?://", "", regex=True)
    cleaned = cleaned.str.split("/").str[0]
    cleaned = cleaned.str.replace(r"^www\.", "", regex=True)
    return cleaned


def _format_run_ts(ts: str) -> str:
    if not ts or ts == "Unavailable":
        return "Unavailable"
    return ts.replace("T", " ").replace("+00:00", " UTC")


# ---------------------------------------------------------------------------
# Cached Data Loader
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_load(output_dir: str, data_dir: str) -> DashboardData:
    return load_dashboard_data(output_dir=output_dir, data_dir=data_dir)


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
def _render_hero(data: DashboardData) -> None:
    if data.errors:
        pill_cls, pill_txt = "pill-err", "● Outputs Missing"
    elif data.warnings:
        pill_cls, pill_txt = "pill-warn", f"● Live · {len(data.warnings)} Notice(s)"
    else:
        pill_cls, pill_txt = "pill-ok", "● Data Integrity Verified"

    ts_label = _format_run_ts(data.last_run_timestamp)
    st.markdown(
        f"""
        <div class="ciq-hero">
          <div class="ciq-brand">
            <div>{LOGO_SVG}</div>
            <div>
              <div class="ciq-title">ContextIQ</div>
              <div class="ciq-subtitle">AI-Powered Advertising Intelligence &amp; Targeting Optimization</div>
              <div class="ciq-tagline">Turning Web Context into Smarter Advertising Decisions.</div>
            </div>
          </div>
          <div class="ciq-meta">
            <span class="ciq-status-pill {pill_cls}">{escape(pill_txt)}</span>
            <div class="ciq-run-ts">Last run: {escape(ts_label)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Interactive Altair Chart Builders
# ---------------------------------------------------------------------------
def _chart_score_distribution(sm: pd.DataFrame, sms: pd.DataFrame, height: int = 270) -> alt.Chart:
    bins = np.linspace(0, 100, 26)
    rows: List[Dict[str, object]] = []
    for label, df in (("Matched Log", sm), ("Missed Log", sms)):
        if df.empty:
            continue
        hist, edges = np.histogram(df["score"].to_numpy(dtype=float), bins=bins)
        for i, cnt in enumerate(hist):
            lo, hi = float(edges[i]), float(edges[i + 1])
            band = "Relevant (≥60)" if lo >= RELEVANT_THRESHOLD else ("Irrelevant (<35)" if hi <= IRRELEVANT_THRESHOLD else "Review (35–59.9)")
            rows.append({
                "bin_start": lo,
                "bin_end": hi,
                "bin_label": f"{lo:.0f}–{hi:.0f}",
                "dataset": label,
                "count": int(cnt),
                "band": band,
            })
    cdf = pd.DataFrame(rows)
    bars = (
        alt.Chart(cdf)
        .mark_bar(opacity=0.72, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True, step=4), title="Hybrid Relevance Score (0–100)", scale=alt.Scale(domain=[0, 100])),
            x2="bin_end:Q",
            y=alt.Y("count:Q", title="URL Count", stack=None),
            color=alt.Color(
                "dataset:N",
                scale=alt.Scale(domain=["Matched Log", "Missed Log"], range=[COLORS["blue"], COLORS["violet"]]),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("dataset:N", title="Dataset"),
                alt.Tooltip("bin_label:N", title="Score Range"),
                alt.Tooltip("band:N", title="Band"),
                alt.Tooltip("count:Q", title="URLs", format=","),
            ],
        )
    )
    rules_df = pd.DataFrame([
        {"x": IRRELEVANT_THRESHOLD, "label": "Irrelevant < 35", "color": COLORS["rose"]},
        {"x": RELEVANT_THRESHOLD, "label": "Relevant ≥ 60", "color": COLORS["emerald"]},
    ])
    rules = (
        alt.Chart(rules_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.8)
        .encode(
            x="x:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[alt.Tooltip("label:N", title="Threshold")],
        )
    )
    return (bars + rules).properties(height=height)


def _chart_band_comparison(m: Dict[str, object], height: int = 270) -> alt.Chart:
    bands = ["Relevant", "Review", "Irrelevant"]
    rows = []
    for ds, prefix in (("Matched Log", "matched"), ("Missed Log", "missed")):
        total = max(1, int(m[f"{prefix}_urls"]))
        for b in bands:
            cnt = int(m[f"{prefix}_{b.lower()}"])
            rows.append({
                "Band": b,
                "Dataset": ds,
                "URLs": cnt,
                "Share": round(cnt / total * 100.0, 2),
            })
    cdf = pd.DataFrame(rows)
    return (
        alt.Chart(cdf)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Band:N", sort=bands, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Dataset:N",
            y=alt.Y("URLs:Q", title="URL Count"),
            color=alt.Color(
                "Dataset:N",
                scale=alt.Scale(domain=["Matched Log", "Missed Log"], range=[COLORS["blue"], COLORS["violet"]]),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("Dataset:N"),
                alt.Tooltip("Band:N"),
                alt.Tooltip("URLs:Q", format=","),
                alt.Tooltip("Share:Q", title="Share (%)", format=".2f"),
            ],
        )
        .properties(height=height)
    )


def _chart_top_domains(sm: pd.DataFrame, exclude_top: bool = False, height: int = 275) -> alt.Chart:
    hosts = _extract_host_fast(sm["url"])
    grouped = (
        sm.assign(host=hosts)
        .groupby("host", as_index=False)["sampled_count"]
        .sum()
        .sort_values("sampled_count", ascending=False)
    )
    total_samp = max(1, int(grouped["sampled_count"].sum()))
    if exclude_top and len(grouped) > 1:
        grouped = grouped.iloc[1:11].copy()
    else:
        grouped = grouped.head(10).copy()
    grouped["est_full"] = grouped["sampled_count"] * SAMPLE_MULTIPLIER
    grouped["share_pct"] = (grouped["sampled_count"] / total_samp * 100.0).round(2)

    bar_color = COLORS["violet"] if exclude_top else COLORS["blue"]
    return (
        alt.Chart(grouped)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=bar_color)
        .encode(
            y=alt.Y("host:N", sort="-x", title=None, axis=alt.Axis(labelLimit=190)),
            x=alt.X("sampled_count:Q", title="Sampled Traffic (1-in-10)"),
            tooltip=[
                alt.Tooltip("host:N", title="Domain"),
                alt.Tooltip("sampled_count:Q", title="Sampled Traffic", format=","),
                alt.Tooltip("est_full:Q", title="Est. Full Traffic (×10)", format=","),
                alt.Tooltip("share_pct:Q", title="Share of Matched (%)", format=".2f"),
            ],
        )
        .properties(height=height)
    )


def _chart_rec_summary(recs: pd.DataFrame, height: int = 275) -> alt.Chart:
    levels = ["site", "section", "page"]
    rows = []
    for lvl in levels:
        for act in ("add", "remove"):
            cnt = int(((recs["level"].astype(str).str.lower() == lvl) & (recs["action"].astype(str).str.lower() == act)).sum()) if not recs.empty else 0
            rows.append({"Level": lvl, "Action": act, "Count": cnt})
    rdf = pd.DataFrame(rows)
    return (
        alt.Chart(rdf)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Level:N", sort=levels, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Count:Q", title="Actionable Proposals"),
            color=alt.Color(
                "Action:N",
                scale=alt.Scale(domain=["add", "remove"], range=[COLORS["emerald"], COLORS["rose"]]),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("Level:N"),
                alt.Tooltip("Action:N"),
                alt.Tooltip("Count:Q", title="Proposals"),
            ],
        )
        .properties(height=height)
    )


# ---------------------------------------------------------------------------
# Section 1: Executive Overview
# ---------------------------------------------------------------------------
def _page_overview(data: DashboardData) -> None:
    _section_header(
        "Executive Overview",
        "Real-time summary of audited inventory, targeting coverage, traffic volume (1-in-10 sample × 10), and optimization proposals.",
    )
    m = compute_overview_metrics(data)
    total_samp = int(m["matched_sampled"]) + int(m["missed_sampled"])
    total_est = total_samp * SAMPLE_MULTIPLIER

    # KPI Grid (7 executive cards)
    kpis_html = (
        '<div class="ciq-kpi-grid">'
        + _kpi_card("Matched URLs", f"{m['matched_urls']:,}", f"{m['matched_relevant']:,} relevant · {m['matched_irrelevant']:,} irrelevant", COLORS["blue"], "Total URLs in match_log.csv matched by target_list.csv.")
        + _kpi_card("Missed URLs", f"{m['missed_urls']:,}", f"{m['missed_relevant']:,} relevant · {m['missed_review']:,} review", COLORS["violet"], "Total URLs in miss_log.csv not matched by target_list.csv.")
        + _kpi_card("Targeting Coverage", f"{m['targeting_coverage_pct']:.2f}%", "matched ÷ (matched + missed) traffic", COLORS["violet"], f"Calculation: {m['matched_sampled']:,} / ({m['matched_sampled']:,} + {m['missed_sampled']:,}).")
        + _kpi_card("Actionable Recs", f"{m['actionable_recs']:,}", f"{int((data.recommendations['action'].astype(str).str.lower()=='add').sum()) if not data.recommendations.empty else 0} add · {int((data.recommendations['action'].astype(str).str.lower()=='remove').sum()) if not data.recommendations.empty else 0} remove", COLORS["emerald"], "High-confidence proposals in recommendations.csv (require human approval).")
        + _kpi_card("Pending Reviews", f"{m['pending_reviews']:,}", "held in human-review queue", COLORS["amber"], "Uncertain or single-URL items kept strictly separate from actionable proposals.")
        + _kpi_card("Sampled Traffic", f"{total_samp:,}", f"{m['matched_sampled']:,} match · {m['missed_sampled']:,} miss", COLORS["blue"], "Observed 1-in-10 sample sum across both logs.")
        + _kpi_card("Est. Full Traffic", f"{total_est:,}", "sampled_count × 10", COLORS["emerald"], "Estimated full volume = (matched + missed sampled_count) × 10.")
        + "</div>"
    )
    st.markdown(kpis_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="ciq-notice"><strong>Data Provenance &amp; Calculation:</strong> All metrics are read directly from <code>outputs/</code> '
        'and <code>data/</code>. <strong>Targeting coverage</strong> = matched sampled traffic ÷ total sampled traffic '
        f'(<code>{m["matched_sampled"]:,} ÷ {total_samp:,} = {m["targeting_coverage_pct"]:.2f}%</code>). '
        '<strong>Estimated full traffic</strong> = <code>sampled_count × 10</code>. Relevance bands are heuristic model scores (no ground-truth labels).</div>',
        unsafe_allow_html=True,
    )

    # Row 1: Score Distribution + Band Comparison
    c1, c2 = st.columns([1.35, 1.0], gap="medium")
    with c1:
        _card_open("Relevance Score Distribution", "Matched vs. missed URLs with decision thresholds (35 and 60)")
        st.altair_chart(_chart_score_distribution(data.scored_matches, data.scored_misses), width="stretch")
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()
    with c2:
        _card_open("Matched vs. Missed Band Comparison", "URL counts segmented by relevance classification")
        st.altair_chart(_chart_band_comparison(m), width="stretch")
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()

    # Row 2: Top Domains + Recommendation Summary
    c3, c4 = st.columns([1.35, 1.0], gap="medium")
    with c3:
        _card_open("Top Domains by Sampled Traffic", "Toggle zoom to inspect #2–#11 domains without realtor.com scale dominance")
        excl = st.toggle("Exclude #1 domain (realtor.com) to inspect long tail", value=False, key="ov_excl_top")
        st.altair_chart(_chart_top_domains(data.scored_matches, exclude_top=excl), width="stretch")
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()
    with c4:
        _card_open("Recommendation Summary", "Actionable ADD vs. REMOVE proposals by targeting level")
        st.altair_chart(_chart_rec_summary(data.recommendations), width="stretch")
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()


# ---------------------------------------------------------------------------
# Section 2: Relevance Intelligence
# ---------------------------------------------------------------------------
def _page_relevance(data: DashboardData) -> None:
    _section_header(
        "Relevance Intelligence",
        "Explore scored URLs, inspect score distributions, filter by source/band, and examine human-readable explanations.",
    )
    ds_choice = st.radio("Dataset", ["Matched URLs", "Missed URLs"], horizontal=True, label_visibility="collapsed")
    df = data.scored_matches if ds_choice == "Matched URLs" else data.scored_misses
    if df.empty:
        st.info("No rows available in the selected dataset. Run `python main.py` to generate outputs.")
        return

    # Compact filter panel card
    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([1.8, 1.6, 1.3, 2.3, 1.3])
        score_range = f1.slider("Score range", 0.0, 100.0, (0.0, 100.0), 1.0)
        bands_sel = f2.multiselect("Band", ["Relevant", "Review", "Irrelevant"], default=["Relevant", "Review", "Irrelevant"])
        src_opts = sorted(df["scored_from"].dropna().unique().tolist()) if "scored_from" in df.columns else []
        src_sel = f3.multiselect("Scored from", src_opts, default=src_opts)
        query = f4.text_input("Search URL", placeholder="realtor.com, mortgage, kitchen, rental...")
        sort_choice = f5.selectbox("Sort by", ["Score (High→Low)", "Score (Low→High)", "Traffic (High→Low)"])

    filtered = filter_scored_urls(df, score_range=score_range, bands=bands_sel, scored_from=src_sel, query=query)
    if sort_choice == "Score (High→Low)":
        filtered = filtered.sort_values("score", ascending=False)
    elif sort_choice == "Score (Low→High)":
        filtered = filtered.sort_values("score", ascending=True)
    else:
        filtered = filtered.sort_values("estimated_traffic", ascending=False)

    # Mini KPI bar for filtered slice
    f_samp = int(filtered["sampled_count"].sum()) if not filtered.empty else 0
    crawl_cnt = int((filtered["scored_from"] == "crawl").sum()) if (not filtered.empty and "scored_from" in filtered.columns) else 0
    fail_cnt = int((filtered["scored_from"] == "crawl_failed").sum()) if (not filtered.empty and "scored_from" in filtered.columns) else 0
    st.markdown(
        '<div class="ciq-kpi-grid">'
        + _kpi_card("Filtered URLs", f"{len(filtered):,}", f"of {len(df):,} total", COLORS["blue"])
        + _kpi_card("Avg Score", f"{filtered['score'].mean():.1f}" if not filtered.empty else "—", "0–100 integer scale", COLORS["violet"])
        + _kpi_card("Scored From Crawl", f"{crawl_cnt:,}", f"{fail_cnt:,} failed · {len(filtered)-crawl_cnt-fail_cnt:,} url", COLORS["emerald"])
        + _kpi_card("Filtered Est. Traffic", f"{f_samp * SAMPLE_MULTIPLIER:,}", f"{f_samp:,} sampled", COLORS["amber"])
        + "</div>",
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.info("No URLs match the current filters. Try widening the score range or clearing the search box.")
        return

    _card_open("Distribution Overview", "Full matched vs. missed corpus distribution with decision cutoffs")
    st.altair_chart(_chart_score_distribution(data.scored_matches, data.scored_misses, height=225), width="stretch")
    _card_close()

    # Interactive table with visual progress bar for score
    cols = [c for c in ["url", "score", "band", "scored_from", "sampled_count", "estimated_traffic", "matched_target", "reason"] if c in filtered.columns]
    st.caption(f"Showing top **300** of **{len(filtered):,}** matching URLs for snappy laptop performance.")
    st.dataframe(
        filtered[cols].head(300),
        width="stretch",
        hide_index=True,
        column_config={
            "url": st.column_config.TextColumn("URL", width="large"),
            "score": st.column_config.ProgressColumn("Score", format="%.1f", min_value=0, max_value=100),
            "band": st.column_config.TextColumn("Band", width="small"),
            "scored_from": st.column_config.TextColumn("Source", width="small"),
            "sampled_count": st.column_config.NumberColumn("Sampled", format="%d"),
            "estimated_traffic": st.column_config.NumberColumn("Est. Traffic (×10)", format="%d"),
            "matched_target": st.column_config.TextColumn("Matched Target", width="medium"),
            "reason": st.column_config.TextColumn("Reason", width="large"),
        },
    )

    # Expandable URL Explanations (top 8 visible items)
    st.subheader("Expandable URL Explanations")
    for _, row in filtered.head(8).iterrows():
        b_var = "green" if row["band"] == "Relevant" else ("red" if row["band"] == "Irrelevant" else "amber")
        src_var = "violet" if row["scored_from"] == "crawl" else ("amber" if row["scored_from"] == "crawl_failed" else "blue")
        with st.expander(f"[{row['score']:.1f}]  {row['url']}"):
            st.markdown(
                _badge(str(row["band"]), b_var)
                + _badge(f"source: {row['scored_from']}", src_var)
                + _badge(f"sampled: {int(row['sampled_count']):,}", "slate")
                + _badge(f"est. full: {int(row['estimated_traffic']):,}", "slate"),
                unsafe_allow_html=True,
            )
            if "matched_target" in row.index:
                st.markdown(f"**Matched Target:** `{row['matched_target']}`")
            st.markdown(f"**Explanation:** {row['reason']}")


# ---------------------------------------------------------------------------
# Section 3: Match Audit
# ---------------------------------------------------------------------------
def _page_match_audit(data: DashboardData) -> None:
    _section_header(
        "Match Audit",
        "Inspect existing target performance, isolate high-waste REMOVE targets, and identify overly broad targets for narrowing.",
    )
    ta = data.match_audit_targets
    if ta.empty:
        st.info("`match_audit_targets.csv` is not available. Run `python main.py` to generate it.")
        return

    ac = ta["audit_action"].value_counts().to_dict() if "audit_action" in ta.columns else {}
    irr_waste = int(ta["irrelevant_est_traffic"].sum()) if "irrelevant_est_traffic" in ta.columns else 0
    st.markdown(
        '<div class="ciq-kpi-grid">'
        + _kpi_card("Matched Targets", f"{len(ta):,}", "out of 1,000 rules", COLORS["blue"])
        + _kpi_card("REMOVE Targets", f"{ac.get('REMOVE', 0)}", "dominant waste (audit)", COLORS["rose"])
        + _kpi_card("NARROW Overbroad", f"{ac.get('NARROW', 0)}", "mixed relevant + irrelevant", COLORS["amber"])
        + _kpi_card("KEEP Healthy", f"{ac.get('KEEP', 0)}", "strong relevance", COLORS["emerald"])
        + _kpi_card("Est. Irrelevant Waste", f"{irr_waste:,}", "sampled waste × 10", COLORS["rose"], "Total estimated traffic on URLs scored Irrelevant (<35) across matched targets.")
        + "</div>",
        unsafe_allow_html=True,
    )

    # Top problematic targets chart
    prob = ta[ta["audit_action"].isin(["REMOVE", "NARROW"])].sort_values("irrelevant_est_traffic", ascending=False).head(12)
    if not prob.empty:
        _card_open("Highest-Impact Problematic Targets", "Estimated irrelevant full traffic (×10) by audit recommendation")
        ch = (
            alt.Chart(prob)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("target:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                x=alt.X("irrelevant_est_traffic:Q", title="Est. Irrelevant Full Traffic (×10)"),
                color=alt.Color(
                    "audit_action:N",
                    scale=alt.Scale(domain=["REMOVE", "NARROW"], range=[COLORS["rose"], COLORS["amber"]]),
                    legend=alt.Legend(title=None),
                ),
                tooltip=[
                    alt.Tooltip("target:N", title="Target"),
                    alt.Tooltip("audit_action:N", title="Audit Action"),
                    alt.Tooltip("url_count:Q", title="Matched URLs", format=","),
                    alt.Tooltip("relevant_count:Q", title="Relevant", format=","),
                    alt.Tooltip("irrelevant_count:Q", title="Irrelevant", format=","),
                    alt.Tooltip("irrelevant_est_traffic:Q", title="Est. Waste (×10)", format=","),
                    alt.Tooltip("avg_score:Q", title="Avg Score", format=".1f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(ch, width="stretch")
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()

    with st.container(border=True):
        c1, c2 = st.columns([2, 3])
        all_acts = sorted(ta["audit_action"].unique().tolist())
        act_sel = c1.multiselect("Audit action", all_acts, default=["REMOVE", "NARROW"])
        q = c2.text_input("Search target", placeholder="realtor.com, goodhousekeeping, remax.ca...")

    view = ta[ta["audit_action"].isin(act_sel)] if act_sel else ta.copy()
    if q.strip():
        view = view[view["target"].astype(str).str.lower().str.contains(q.strip().lower(), regex=False)]
    view = view.sort_values("irrelevant_est_traffic", ascending=False)

    show_cols = [c for c in ["target", "audit_action", "level", "url_count", "relevant_count", "review_count", "irrelevant_count", "irrelevant_est_traffic", "avg_score", "irrelevant_share", "reason"] if c in view.columns]
    st.dataframe(
        view[show_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "target": st.column_config.TextColumn("Target", width="medium"),
            "avg_score": st.column_config.ProgressColumn("Avg Score", format="%.1f", min_value=0, max_value=100),
            "irrelevant_share": st.column_config.ProgressColumn("Irrelevant %", format="%.2f", min_value=0, max_value=1),
            "irrelevant_est_traffic": st.column_config.NumberColumn("Est. Waste (×10)", format="%d"),
            "reason": st.column_config.TextColumn("Evidence & Action", width="large"),
        },
    )


# ---------------------------------------------------------------------------
# Section 4: Missed Opportunities
# ---------------------------------------------------------------------------
def _page_missed_opportunities(data: DashboardData) -> None:
    _section_header(
        "Missed Opportunities",
        "High-value untargeted inventory discovered from miss_log.csv, strictly separating confirmed additions from human-review candidates.",
    )
    mo = data.missed_opportunities
    if mo.empty:
        st.info("`missed_opportunities.csv` is not available. Run `python main.py` to generate it.")
        return

    confirmed = mo[mo["opportunity_tier"] == "CONFIRMED_RELEVANT"].copy() if "opportunity_tier" in mo.columns else pd.DataFrame()
    review = mo[mo["opportunity_tier"] == "HIGH_POTENTIAL_REVIEW"].copy() if "opportunity_tier" in mo.columns else pd.DataFrame()
    est_conf = int(confirmed["estimated_traffic"].sum()) if (not confirmed.empty and "estimated_traffic" in confirmed.columns) else 0
    est_rev = int(review["estimated_traffic"].sum()) if (not review.empty and "estimated_traffic" in review.columns) else 0

    st.markdown(
        '<div class="ciq-kpi-grid">'
        + _kpi_card("Total Grouped Opps", f"{len(mo)}", "0 duplicates · 0 covered", COLORS["blue"])
        + _kpi_card("Confirmed Relevant", f"{len(confirmed)}", f"{est_conf:,} est. traffic", COLORS["emerald"], "Eligible for automatic ADD proposal (HIGH/MEDIUM confidence, score ≥ 60 or SECTION max ≥ 60).")
        + _kpi_card("Review Candidates", f"{len(review)}", f"{est_rev:,} est. traffic", COLORS["amber"], "High-potential review items (48.0–59.9, LOW confidence) kept separate for human verification.")
        + _kpi_card("Site-Level Adds", f"{int((mo['proposed_level']=='SITE').sum()) if 'proposed_level' in mo.columns else 0}", "strict anti-overgeneralization", COLORS["violet"], "Whole-domain promotion requires ≥3 qualifying URLs & broad relevance.")
        + "</div>",
        unsafe_allow_html=True,
    )

    _card_open("Opportunity Priority vs. Relevance Score", "Bubble size indicates estimated full traffic (×10); separated by tier")
    ch = (
        alt.Chart(mo)
        .mark_circle(opacity=0.88, stroke="#FFFFFF", strokeWidth=1.2)
        .encode(
            x=alt.X("score:Q", title="Relevance Score (0–100)", scale=alt.Scale(domain=[44, 74])),
            y=alt.Y("priority_score:Q", title="Composite Priority Score"),
            size=alt.Size("estimated_traffic:Q", title="Est. Traffic (×10)", scale=alt.Scale(range=[90, 460])),
            color=alt.Color(
                "opportunity_tier:N",
                scale=alt.Scale(domain=["CONFIRMED_RELEVANT", "HIGH_POTENTIAL_REVIEW"], range=[COLORS["emerald"], COLORS["amber"]]),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("proposed_target:N", title="Proposed Target"),
                alt.Tooltip("proposed_level:N", title="Level"),
                alt.Tooltip("opportunity_tier:N", title="Tier"),
                alt.Tooltip("confidence:N", title="Confidence"),
                alt.Tooltip("score:Q", title="Score", format=".1f"),
                alt.Tooltip("url_count:Q", title="Supporting URLs"),
                alt.Tooltip("sampled_count:Q", title="Sampled Traffic"),
                alt.Tooltip("estimated_traffic:Q", title="Est. Traffic (×10)", format=","),
            ],
        )
        .properties(height=280)
    )
    st.altair_chart(ch, width="stretch")
    _card_close()

    t1, t2 = st.tabs([f"✓ Confirmed Relevant ({len(confirmed)})", f"◐ Human-Review Candidates ({len(review)})"])
    show_cols = [c for c in ["proposed_target", "proposed_level", "confidence", "priority_score", "score", "url_count", "sampled_count", "estimated_traffic", "reason"] if c in mo.columns]
    with t1:
        if confirmed.empty:
            st.info("No confirmed missed opportunities.")
        else:
            st.dataframe(confirmed[show_cols], width="stretch", hide_index=True, column_config={"score": st.column_config.ProgressColumn("Score", format="%.1f", min_value=0, max_value=100)})
            for _, row in confirmed.iterrows():
                with st.expander(f"{row['proposed_target']}  ·  {row['proposed_level']}  ·  score {row['score']:.1f}"):
                    st.markdown(
                        _badge("CONFIRMED", "green")
                        + _badge(str(row["confidence"]), "blue")
                        + _badge(f"{int(row['url_count'])} URL(s)", "slate")
                        + _badge(f"est. {int(row['estimated_traffic']):,}", "slate"),
                        unsafe_allow_html=True,
                    )
                    st.write(f"**Supporting URL(s):** `{row.get('supporting_urls', row.get('url', ''))}`")
                    st.write(f"**Reason:** {row['reason']}")
    with t2:
        st.markdown(
            '<div class="ciq-notice ciq-notice-amber">These URLs score <strong>48.0–59.9 (LOW confidence)</strong>. '
            'They are <strong>excluded</strong> from automatic <code>ADD</code> recommendations in <code>recommendations.csv</code> until verified by a human reviewer or crawled.</div>',
            unsafe_allow_html=True,
        )
        if review.empty:
            st.info("No review candidates.")
        else:
            st.dataframe(review[show_cols], width="stretch", hide_index=True, column_config={"score": st.column_config.ProgressColumn("Score", format="%.1f", min_value=0, max_value=100)})


# ---------------------------------------------------------------------------
# Section 5: Recommendations
# ---------------------------------------------------------------------------
def _page_recommendations(data: DashboardData) -> None:
    _section_header(
        "Targeting Recommendations",
        "Deduplicated, contradiction-free proposals generated from Phase 5 & Phase 6 evidence — human approval required before deployment.",
    )
    st.markdown(
        '<div class="ciq-notice ciq-notice-amber"><strong>Governance Notice:</strong> All entries below are '
        '<strong>proposed changes</strong>, NOT automatically applied targeting updates. Pending human-review items are kept in a separate tab.</div>',
        unsafe_allow_html=True,
    )

    recs = data.recommendations
    pending = data.pending_review
    add_cnt = int((recs["action"].astype(str).str.lower() == "add").sum()) if not recs.empty else 0
    rem_cnt = int((recs["action"].astype(str).str.lower() == "remove").sum()) if not recs.empty else 0

    st.markdown(
        '<div class="ciq-kpi-grid">'
        + _kpi_card("Actionable Proposals", f"{len(recs)}", "recommendations.csv", COLORS["blue"])
        + _kpi_card("ADD Proposals", f"{add_cnt}", "new + narrow replacements", COLORS["emerald"])
        + _kpi_card("REMOVE Proposals", f"{rem_cnt}", "waste + narrow parents", COLORS["rose"])
        + _kpi_card("Pending Human Review", f"{len(pending)}", "NOT mixed with actionable", COLORS["amber"])
        + "</div>",
        unsafe_allow_html=True,
    )

    # Separated Traffic Impact Chart (no double counting)
    if not recs.empty:
        c_left, c_right = st.columns([1.25, 1.0], gap="medium")
        with c_left:
            _card_open("Associated Full Traffic by Proposal Type (×10)", "Retained traffic from narrowing is separated from net-new missed traffic")
            t_rows = [
                {"Category": "Pure REMOVE (waste)", "Traffic": int(recs[recs["reason"].str.contains(r"\[CONFIRMED-REMOVE\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER, "Type": "Waste"},
                {"Category": "NARROW Parent (total)", "Traffic": int(recs[recs["reason"].str.contains(r"\[NARROW-PARENT\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER, "Type": "Narrow Parent"},
                {"Category": "NARROW Retained ADD", "Traffic": int(recs[recs["reason"].str.contains(r"\[NARROW-REPLACEMENT\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER, "Type": "Retained"},
                {"Category": "Net-New Missed ADD", "Traffic": int(recs[recs["reason"].str.contains(r"\[CONFIRMED-ADD\]", regex=True, na=False)]["sampled_count"].sum()) * SAMPLE_MULTIPLIER, "Type": "Net-New"},
            ]
            tdf = pd.DataFrame(t_rows)
            ch_t = (
                alt.Chart(tdf)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Category:N", sort=[r["Category"] for r in t_rows], title=None),
                    x=alt.X("Traffic:Q", title="Est. Full Traffic (×10)"),
                    color=alt.Color(
                        "Type:N",
                        scale=alt.Scale(
                            domain=["Waste", "Narrow Parent", "Retained", "Net-New"],
                            range=[COLORS["rose"], COLORS["amber"], COLORS["blue"], COLORS["emerald"]],
                        ),
                        legend=None,
                    ),
                    tooltip=[alt.Tooltip("Category:N"), alt.Tooltip("Traffic:Q", title="Est. Full Traffic", format=",")],
                )
                .properties(height=225)
            )
            st.altair_chart(ch_t, width="stretch")
            _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()
        with c_right:
            _card_open("Proposal Levels", "SITE / SECTION / PAGE breakdown")
            st.altair_chart(_chart_rec_summary(recs, height=225), width="stretch")
            _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()

    tab_act, tab_pen = st.tabs([f"⬡ Actionable Proposals ({len(recs)})", f"◐ Pending Human Review ({len(pending)})"])
    with tab_act:
        if recs.empty:
            st.info("No actionable recommendations available.")
        else:
            with st.container(border=True):
                f1, f2, f3, f4 = st.columns([1.4, 1.5, 3.0, 1.1])
                act_sel = f1.multiselect("Action", ["add", "remove"], default=["add", "remove"])
                lvl_sel = f2.multiselect("Level", ["site", "section", "page"], default=["site", "section", "page"])
                q = f3.text_input("Search target or reason", placeholder="NARROW, realtor.com, remax.ca, elledecor...")
                filtered_r = filter_recommendations(recs, actions=act_sel, levels=lvl_sel, query=q)
                f4.download_button(
                    "Export CSV",
                    data=filtered_r.to_csv(index=False).encode("utf-8"),
                    file_name="recommendations_filtered.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.dataframe(
                filtered_r,
                width="stretch",
                hide_index=True,
                column_config={
                    "target": st.column_config.TextColumn("Target", width="medium"),
                    "action": st.column_config.TextColumn("Action", width="small"),
                    "level": st.column_config.TextColumn("Level", width="small"),
                    "score": st.column_config.ProgressColumn("Score", format="%.1f", min_value=0, max_value=100),
                    "url_count": st.column_config.NumberColumn("URLs", format="%d"),
                    "sampled_count": st.column_config.NumberColumn("Sampled", format="%d"),
                    "reason": st.column_config.TextColumn("Evidence & Rationale", width="large"),
                },
            )

    with tab_pen:
        if pending.empty:
            st.info("No pending human-review items.")
        else:
            with st.container(border=True):
                r1, r2 = st.columns([3, 1])
                rtypes = sorted(pending["review_type"].unique().tolist()) if "review_type" in pending.columns else []
                rt_sel = r1.multiselect("Review category", rtypes, default=rtypes)
                pv = pending[pending["review_type"].isin(rt_sel)] if rt_sel else pending
                r2.download_button(
                    "Export Queue",
                    data=pv.to_csv(index=False).encode("utf-8"),
                    file_name="pending_human_review.csv",
                    mime="text/csv",
                    width="stretch",
                )
            st.dataframe(pv, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Section 6: Production Feedback Loop
# ---------------------------------------------------------------------------
def _page_feedback_loop(data: DashboardData) -> None:
    _section_header(
        "Production Feedback Loop",
        "Continuous drift monitoring, operational alerts, honest prototype vs. ground-truth separation, and 100M-bid-request scale architecture.",
    )
    fm = data.feedback_metrics
    cfg = data.feedback_config
    if not fm:
        st.info("`feedback_metrics.json` is not available. Run `python main.py` to generate monitoring outputs.")
        return

    # Workflow visual strip
    steps = [
        ("01", "Ingest Logs"),
        ("02", "Normalize & Dedup"),
        ("03", "Hybrid Score"),
        ("04", "Selective Crawl"),
        ("05", "Audit & Miss"),
        ("06", "Recommend"),
        ("07", "Human Approval"),
        ("08", "Trie Sync / Rollback"),
    ]
    st.markdown(
        '<div class="ciq-flow">'
        + "".join(f'<div class="ciq-flow-step"><div class="ciq-flow-num">{n}</div><div class="ciq-flow-lbl">{lbl}</div></div>' for n, lbl in steps)
        + "</div>",
        unsafe_allow_html=True,
    )

    # Active Alerts
    alerts = fm.get("active_alerts", [])
    if alerts:
        for a in alerts:
            cls = "ciq-notice-red" if a.get("severity") == "CRITICAL" else "ciq-notice-amber"
            st.markdown(
                f'<div class="ciq-notice {cls}"><strong>[{escape(str(a.get("severity","ALERT")))}] '
                f'<code>{escape(str(a.get("metric")))}</code> = {a.get("current_value")}</strong> '
                f'(threshold {a.get("threshold")}) — {escape(str(a.get("recommended_action","")))}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.success("All monitored drift and concentration indicators are within thresholds.")

    pm = fm.get("prototype_measured_or_heuristic", {})
    gt = fm.get("requires_ground_truth_or_live_campaign", {})
    scale = fm.get("scale_analysis_100m_estimate", {})

    # Measured KPIs
    top_share = pm.get("top_matched_domain_traffic_share")
    irr_share = pm.get("irrelevant_matched_traffic_share")
    miss_share = pm.get("relevant_missed_traffic_share")
    cov = pm.get("targeting_coverage_by_traffic")
    st.markdown(
        '<div class="ciq-kpi-grid">'
        + _kpi_card("Top Domain Share", f"{top_share*100:.2f}%" if top_share is not None else "Unavailable", str(pm.get("top_matched_domain", "—")), COLORS["rose"] if (top_share or 0) >= 0.8 else COLORS["blue"])
        + _kpi_card("Irrelevant Matched", f"{irr_share*100:.2f}%" if irr_share is not None else "Unavailable", "heuristic score < 35", COLORS["emerald"])
        + _kpi_card("Relevant Missed", f"{miss_share*100:.2f}%" if miss_share is not None else "Unavailable", "heuristic score ≥ 60", COLORS["violet"])
        + _kpi_card("Targeting Coverage", f"{cov*100:.2f}%" if cov is not None else "Unavailable", "by sampled traffic", COLORS["blue"])
        + _kpi_card("Crawl Success Rate", f"{pm['crawl_success_rate']*100:.1f}%" if pm.get("crawl_success_rate") is not None else "Unavailable", "offline sandbox", COLORS["slate_500"])
        + "</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.2, 1.0], gap="medium")
    with c1:
        _card_open("Drift & Concentration vs. Alert Thresholds", "Black tick lines represent configurable limits from feedback_loop_config.json")
        m_rows = [
            {"Metric": "Top Domain Concentration", "Current": round((top_share or 0) * 100, 2), "Threshold": round(float(cfg.get("domain_concentration_alert", 0.80)) * 100, 2)},
            {"Metric": "Irrelevant Matched Share", "Current": round((irr_share or 0) * 100, 2), "Threshold": round(float(cfg.get("irrelevant_matched_share_alert", 0.12)) * 100, 2)},
            {"Metric": "Relevant Missed Share", "Current": round((miss_share or 0) * 100, 2), "Threshold": round(float(cfg.get("missed_relevant_share_alert", 0.05)) * 100, 2)},
        ]
        mdf = pd.DataFrame(m_rows)
        mdf["Status"] = np.where(mdf["Current"] >= mdf["Threshold"], "Alert", "Healthy")
        bar_c = (
            alt.Chart(mdf)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=48)
            .encode(
                x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=180)),
                y=alt.Y("Current:Q", title="Percentage (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Status:N", scale=alt.Scale(domain=["Alert", "Healthy"], range=[COLORS["rose"], COLORS["emerald"]]), legend=alt.Legend(title=None)),
                tooltip=[alt.Tooltip("Metric:N"), alt.Tooltip("Current:Q", title="Current (%)", format=".2f"), alt.Tooltip("Threshold:Q", title="Threshold (%)", format=".2f"), alt.Tooltip("Status:N")],
            )
        )
        tick_c = (
            alt.Chart(mdf)
            .mark_tick(color="#0F172A", thickness=2.8, size=56)
            .encode(x="Metric:N", y="Threshold:Q")
        )
        st.altair_chart((bar_c + tick_c).properties(height=255), width="stretch")
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()
    with c2:
        _card_open("Unavailable Metrics (Not Fabricated)", "Explicitly shown as Unavailable — never zeroed out")
        u_rows = [
            {
                "Metric": k.replace("_", " ").title(),
                "Value": "Unavailable" if v is None else str(v),
                "Type": "Requires Ground Truth / Live Data",
            }
            for k, v in gt.items()
            if k != "reason"
        ]
        st.dataframe(pd.DataFrame(u_rows), width="stretch", hide_index=True, height=255)
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()

    # 100M Scale Section
    if scale:
        _card_open(
            "100M Bid Request Production Scale Estimate",
            scale.get("disclaimer", "Proposed production architecture sizing — not current laptop prototype throughput."),
        )
        br = scale.get("bid_requests", {})
        dd = scale.get("deduplication_assumptions", {})
        os_i = scale.get("offline_scoring", {})
        sc_i = scale.get("selective_crawling", {})
        st_i = scale.get("storage_estimates", {})
        sens = scale.get("sensitivity_total_unique_urls", {})

        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Total Bid Requests", f"{br.get('total', 0):,}", "20% matched · 80% missed", COLORS["blue"])
            + _kpi_card("Est. Unique URLs", f"{dd.get('total_unique_urls', 0):,}", f"{dd.get('matched_dedup_ratio')} / {dd.get('missed_dedup_ratio')} dedup", COLORS["violet"])
            + _kpi_card("4-Core Scoring", f"{os_i.get('four_core_minutes', 0)} min", "offline CPU batch", COLORS["emerald"])
            + _kpi_card("Selective Crawls", f"{sc_i.get('selective_crawl_url_count', 0):,}", "2% of unique missed", COLORS["amber"])
            + _kpi_card("Online Bid Latency", str(scale.get("online_bid_path", {}).get("target_p99_latency_ms", "< 1.0 ms")), "in-memory trie / Redis", COLORS["blue"])
            + "</div>",
            unsafe_allow_html=True,
        )

        if sens:
            s_rows = [
                {"Scenario": "Conservative (20:1)", "Unique URLs": int(sens.get("low_dedup_20_to_1", 0))},
                {"Scenario": "Moderate (50:1)", "Unique URLs": int(sens.get("mid_dedup_50_to_1", 0))},
                {"Scenario": "Base Case (100:1 / 80:1)", "Unique URLs": int(sens.get("base_case", 0))},
            ]
            ch_s = (
                alt.Chart(pd.DataFrame(s_rows))
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=COLORS["violet"])
                .encode(
                    y=alt.Y("Scenario:N", sort=[r["Scenario"] for r in s_rows], title=None),
                    x=alt.X("Unique URLs:Q", title="Estimated Unique URLs to Score Offline"),
                    tooltip=[alt.Tooltip("Scenario:N"), alt.Tooltip("Unique URLs:Q", format=",")],
                )
                .properties(height=135)
            )
            st.altair_chart(ch_s, width="stretch")

        st.caption(
            f"Storage estimate: **{st_i.get('raw_uncompressed_logs_gb', 0)} GB** raw JSON → "
            f"**{st_i.get('parquet_compressed_logs_gb', 0)} GB** Parquet compressed · "
            f"**{st_i.get('url_score_cache_mb', 0)} MB** hot URL-score cache. "
            f"Schedules: Daily `{cfg.get('daily_incremental_cron', '0 2 * * *')}` · "
            f"Weekly `{cfg.get('weekly_recommendations_cron', '0 4 * * 1')}` · "
            f"Monthly `{cfg.get('monthly_drift_review_cron', '0 6 1 * *')}`."
        )
        _card_close()

    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()



    # Actual Selective Crawling & URL vs Content Score Comparison
    csum = data.crawl_summary
    comp_s = data.content_comparison_summary
    comp_df = data.content_comparison_df
    if csum:
        _card_open(
            "Selective Crawling & URL vs. Content Score Comparison",
            "Actual records from the latest pipeline run (crawl_execution_summary.json & content_score_comparison.json).",
        )
        st.markdown(
            '<div class="ciq-kpi-grid">'
            + _kpi_card("Eligible Pool", f"{csum.get('candidate_urls_identified', 0):,}", "uncertain / opaque URLs", COLORS["blue"])
            + _kpi_card("Selected / Attempted", f"{csum.get('urls_selected_for_crawling', 0)} / {csum.get('actual_requests_attempted', 0)}", f"budget max {csum.get('max_crawl_urls', 50)}", COLORS["violet"])
            + _kpi_card("Successful Extracts", f"{csum.get('successful_extractions', 0)}", f"{csum.get('cache_hits', 0)} cache hits", COLORS["emerald"])
            + _kpi_card("Failed / Robots", f"{csum.get('failed_requests', 0)} / {csum.get('robots_blocked_urls', 0)}", f"{csum.get('crawl_duration_seconds', 0)}s duration", COLORS["amber"])
            + "</div>",
            unsafe_allow_html=True,
        )
        if comp_s:
            avg_d = comp_s.get("avg_abs_score_difference")
            st.caption(
                f"Compared (SUCCESS only): **{comp_s.get('compared_urls_count', 0)}** | "
                f"Increased: **{comp_s.get('scores_increased', 0)}** | "
                f"Decreased: **{comp_s.get('scores_decreased', 0)}** | "
                f"Unchanged: **{comp_s.get('scores_unchanged', 0)}** | "
                f"Avg |Δ|: **{avg_d if avg_d is not None else 'Unavailable'}** | "
                f"Classifications changed: **{comp_s.get('classification_changed_count', 0)}**. "
                f"_{comp_s.get('disclaimer', '')}_"
            )
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("No successful content comparisons recorded in this run (failed/blocked crawls are excluded).")
        _card_close()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    init_auth_state(st.session_state)
    if not is_authenticated(st.session_state):
        render_login_page()
        return

    _inject_theme_css()
    _configure_altair()

    with st.sidebar:
        st.markdown(
            f'<div class="ciq-sb-brand">{LOGO_SVG}'
            f'<div><div style="font-size:1.05rem;font-weight:800;color:#FFFFFF;line-height:1.1">ContextIQ</div>'
            f'<div style="font-size:0.68rem;color:#93C5FD;letter-spacing:0.03em">INTELLIGENCE SUITE</div></div></div>',
            unsafe_allow_html=True,
        )

        labels = [f"{icon}   {name}" for name, icon in NAV_ITEMS]
        selected_label = st.radio("Navigation", labels, index=0, label_visibility="collapsed")
        selected = selected_label.split("   ", 1)[1]

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        if st.button("↻  Refresh Output Data", width="stretch"):
            _cached_load.clear()

        data = _cached_load(str(DEFAULT_OUTPUT_DIR), str(DEFAULT_DATA_DIR))
        m = compute_overview_metrics(data)
        st.markdown(
            f"""
            <div class="ciq-sb-card">
              <div style="font-size:0.68rem;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:0.4rem">Snapshot</div>
              <div class="ciq-sb-row"><span>Log URLs</span><strong>{m['matched_urls']+m['missed_urls']:,}</strong></div>
              <div class="ciq-sb-row"><span>Coverage</span><strong>{m['targeting_coverage_pct']:.2f}%</strong></div>
              <div class="ciq-sb-row"><span>Actionable</span><strong>{m['actionable_recs']}</strong></div>
              <div class="ciq-sb-row"><span>Pending Review</span><strong>{m['pending_reviews']}</strong></div>
              <div style="font-size:0.66rem;color:#64748B;margin-top:0.45rem;border-top:1px solid #1E293B;padding-top:0.35rem">
                Sampled count = 1-in-10 sample.<br/>Full estimate = sampled × 10.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        signed_in_user = escape(get_current_user_display(st.session_state))
        st.markdown(
            f'<div style="font-size:0.74rem;color:#94A3B8;margin:0.85rem 0 0.35rem 0.1rem;">'
            f'Signed in as <strong style="color:#E2E8F0;">{signed_in_user}</strong></div>',
            unsafe_allow_html=True,
        )
        if st.button("⎋  Sign Out", width="stretch", key="ciq_sign_out_btn"):
            logout(st.session_state)
            st.rerun()

    _render_hero(data)

    if data.errors:
        for err in data.errors:
            st.error(err)
        st.info("Run `python main.py` from your Windows PowerShell terminal to generate required output files.")
        return

    if data.warnings:
        with st.expander(f"System notices ({len(data.warnings)})", expanded=False):
            for w in data.warnings:
                st.warning(w)

    if selected == "Overview":
        _page_overview(data)
    elif selected == "Relevance Intelligence":
        _page_relevance(data)
    elif selected == "Match Audit":
        _page_match_audit(data)
    elif selected == "Missed Opportunities":
        _page_missed_opportunities(data)
    elif selected == "Recommendations":
        _page_recommendations(data)
    elif selected == "Production Feedback Loop":
        _page_feedback_loop(data)


if __name__ == "__main__":
    main()
