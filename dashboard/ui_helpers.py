"""Shared styling, color palettes, and Plotly helpers for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.forecasting import generate_forecasts
from src.inventory_analysis import compute_demand_intelligence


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

        /* Mobile-first responsive adjustments for phones and narrow viewports */
        @media (max-width: 768px) {
            .main .block-container {
                padding: 0.85rem 0.75rem 2rem;
                max-width: 100%;
            }
            .page-banner {
                padding: 0.95rem 1rem;
                border-radius: 12px;
                margin-bottom: 0.9rem;
            }
            .page-banner h1 {
                font-size: 1.25rem;
            }
            .page-banner p {
                font-size: 0.84rem;
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.6rem !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.6rem) !important;
                min-width: 145px !important;
                width: auto !important;
            }
            div[data-testid="stMetric"] {
                padding: 0.75rem 0.85rem;
            }
            div[data-testid="stMetricValue"] > div {
                font-size: 1.22rem;
            }
            button, [data-baseweb="select"] > div {
                min-height: 44px;
            }
            [data-testid="stDataFrame"] {
                overflow-x: auto;
                -webkit-overflow-scrolling: touch;
            }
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
    """Apply consistent layout, gridlines, and mobile-safe legend to Plotly figures."""
    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(l=12, r=12, t=48, b=56),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
        ),
        font=dict(family="Inter, sans-serif", size=12),
        plot_bgcolor="rgba(0, 0, 0, 0)",
        paper_bgcolor="rgba(0, 0, 0, 0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.2)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.2)")
    return fig


def get_bundle_cache_key(bundle: dict[str, Any] | None) -> str:
    """Return a stable cache key representing the active trained model bundle."""
    if not bundle:
        return "none"
    cfg = bundle.get("config", {})
    return f"{cfg.get('trained_at_utc', '')}:{cfg.get('total_records', 0)}:{cfg.get('last_observed_date', '')}"


@st.cache_data(show_spinner=False)
def cached_generate_forecasts(
    _bundle: dict[str, Any],
    cache_key: str,
    horizon_days: int,
    products_tuple: tuple[str, ...],
    algorithm_override: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memoize recursive forecasts per bundle version, horizon, products, and algorithm."""
    del cache_key
    return generate_forecasts(
        bundle=_bundle,
        horizon_days=horizon_days,
        products=list(products_tuple),
        algorithm_override=algorithm_override,
    )


@st.cache_data(show_spinner=False)
def cached_demand_intelligence(
    _bundle: dict[str, Any],
    _clean_df: pd.DataFrame,
    cache_key: str,
    trend_window_days: int = 30,
    trend_threshold_pct: float = 2.0,
) -> dict[str, Any]:
    """Memoize 90-day forecast and demand intelligence across UI slider/input reruns."""
    del cache_key
    forecast_90_long, _ = generate_forecasts(bundle=_bundle, horizon_days=90)
    intel = compute_demand_intelligence(
        forecast_90_long=forecast_90_long,
        historical_df=_clean_df,
        trend_window_days=trend_window_days,
        trend_threshold_pct=trend_threshold_pct,
    )
    return {"forecast_90_long": forecast_90_long, "intel": intel}
