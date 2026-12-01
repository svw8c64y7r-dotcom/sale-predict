"""Shared styling, color palettes, and Plotly helpers for the Streamlit dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st


PRODUCT_COLORS: dict[str, str] = {
    "Bread": "#2563EB",
    "Milk": "#0EA5E9",
    "Banana": "#F59E0B",
    "Biscuit": "#10B981",
    "Sugar": "#8B5CF6",
}

ALGO_COLORS: dict[str, str] = {
    "XGBoost": "#2563EB",
    "Random Forest": "#10B981",
    "Gradient Boosting": "#8B5CF6",
    "Decision Tree": "#F59E0B",
    "Baseline: Previous Week Same Day": "#64748B",
    "Baseline: Previous Day": "#94A3B8",
}

FALLBACK_PALETTE: list[str] = [
    "#2563EB",
    "#0EA5E9",
    "#10B981",
    "#F59E0B",
    "#8B5CF6",
    "#EC4899",
    "#14B8A6",
]


def get_product_color(product: str, index: int = 0) -> str:
    """Return a consistent brand color for a product name."""
    return PRODUCT_COLORS.get(product, FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)])


def inject_custom_css() -> None:
    """Apply clean, modern BI dashboard typography, spacing, and card styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }

        div[data-testid="stMetric"] {
            background: var(--secondary-background-color, #FFFFFF);
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
        }

        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricLabel"] > div {
            color: var(--text-color, #475569) !important;
            opacity: 0.8;
            font-weight: 600;
            font-size: 0.84rem;
        }

        div[data-testid="stMetricValue"] > div {
            color: var(--text-color, #0F172A) !important;
            font-weight: 700;
            font-size: 1.55rem;
        }

        .page-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            color: #F8FAFC;
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            border: 1px solid #334155;
        }

        .page-banner h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
        }

        .page-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }

        .info-badge {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        .section-card {
            background: #FFFFFF;
            color: #0F172A;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }

        section[data-testid="stSidebar"] {
            background-color: var(--secondary-background-color, #F8FAFC);
            border-right: 1px solid rgba(148, 163, 184, 0.25);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a consistent header banner at the top of each dashboard page."""
    badge_html = f"<div class='info-badge'>{badge}</div>" if badge else ""
    st.markdown(
        f"""
        {badge_html}
        <div class="page-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent layout, gridlines, and hover formatting to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        font=dict(family="Inter, sans-serif", size=12),
        plot_bgcolor="rgba(0, 0, 0, 0)",
        paper_bgcolor="rgba(0, 0, 0, 0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.2)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.2)")
    return fig
