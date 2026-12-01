"""Page 1: Executive Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import (
    apply_chart_theme,
    get_product_color,
    render_page_header,
)


def render_overview_page(clean_df: pd.DataFrame, bundle: dict | None = None) -> None:
    """Render high-level historical sales KPIs, overall daily trend, and product comparison."""
    render_page_header(
        title="Overview Dashboard",
        subtitle=(
            "Executive snapshot of historical daily product sales, demand distribution, "
            "and recent 30-day momentum."
        ),
        badge="Synthetic Historical Dataset • Business Intelligence Summary",
    )

    df = clean_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "Product"]).reset_index(drop=True)

    total_sales = int(df["Units_Sold"].sum())
    total_products = int(df["Product"].nunique())
    total_records = int(len(df))
    daily_totals = df.groupby("Date", as_index=False)["Units_Sold"].sum()
    daily_avg_basket = float(daily_totals["Units_Sold"].mean())
    daily_avg_per_product = float(df["Units_Sold"].mean())

    prod_totals = (
        df.groupby("Product", as_index=False)["Units_Sold"]
        .agg(Total_Units="sum", Avg_Daily="mean", Max_Daily="max", Min_Daily="min")
        .sort_values("Total_Units", ascending=False)
        .reset_index(drop=True)
    )
    highest_prod = prod_totals.iloc[0]
    lowest_prod = prod_totals.iloc[-1]

    # Recent 30-day vs prior 30-day trend
    max_date = df["Date"].max()
    last_30 = daily_totals[daily_totals["Date"] > max_date - pd.Timedelta(days=30)]
    prev_30 = daily_totals[
        (daily_totals["Date"] <= max_date - pd.Timedelta(days=30))
        & (daily_totals["Date"] > max_date - pd.Timedelta(days=60))
    ]
    last_30_avg = float(last_30["Units_Sold"].mean()) if not last_30.empty else 0.0
    prev_30_avg = float(prev_30["Units_Sold"].mean()) if not prev_30.empty else last_30_avg
    recent_delta_pct = (
        ((last_30_avg - prev_30_avg) / prev_30_avg) * 100.0 if prev_30_avg > 0 else 0.0
    )

    # Row 1 KPI cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Historical Sales", f"{total_sales:,} units")
    c2.metric("Tracked Products", f"{total_products}")
    c3.metric("Total Historical Records", f"{total_records:,}")
    c4.metric(
        "Daily Average Sales (Total)",
        f"{daily_avg_basket:,.1f} units/day",
        delta=f"{daily_avg_per_product:,.1f} per product",
        delta_color="off",
    )

    # Row 2 KPI cards
    c5, c6, c7, c8 = st.columns(4)
    c5.metric(
        "Highest-Selling Product",
        str(highest_prod["Product"]),
        delta=f"{int(highest_prod['Total_Units']):,} total units",
        delta_color="off",
    )
    c6.metric(
        "Lowest-Selling Product",
        str(lowest_prod["Product"]),
        delta=f"{int(lowest_prod['Total_Units']):,} total units",
        delta_color="off",
    )
    c7.metric(
        "Recent 30D Daily Avg",
        f"{last_30_avg:,.1f} units/day",
        delta=f"{recent_delta_pct:+.1f}% vs prior 30D",
    )
    model_status = (
        f"Ready ({len(bundle['best_models'])} models)"
        if bundle and bundle.get("best_models")
        else "Not Trained Yet"
    )
    c8.metric("AI Forecasting Status", model_status)

    st.markdown("---")

    # Overall daily sales trend chart with smoothing option
    col_header, col_ctrl = st.columns([3, 1])
    with col_header:
        st.subheader("Overall Daily Sales Trend")
    with col_ctrl:
        show_rolling = st.checkbox("Show 30-Day Moving Average", value=True, key="overview_ma")

    daily_totals["MA_30"] = daily_totals["Units_Sold"].rolling(30, min_periods=1).mean()
    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=daily_totals["Date"],
            y=daily_totals["Units_Sold"],
            mode="lines",
            name="Total Daily Units",
            line=dict(color="rgba(37, 99, 235, 0.38)", width=1.4),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
        )
    )
    if show_rolling:
        fig_trend.add_trace(
            go.Scatter(
                x=daily_totals["Date"],
                y=daily_totals["MA_30"],
                mode="lines",
                name="30-Day Moving Avg",
                line=dict(color="#1D4ED8", width=2.6),
            )
        )
    fig_trend.update_layout(
        title="Combined Daily Units Sold Across All Products",
        xaxis_title="Date",
        yaxis_title="Units Sold",
    )
    st.plotly_chart(apply_chart_theme(fig_trend, height=390), use_container_width=True)

    # Product-wise comparison & recent 90-day multi-product trend
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Product-Wise Total Sales Comparison")
        bar_colors = [
            get_product_color(p, idx) for idx, p in enumerate(prod_totals["Product"])
        ]
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=prod_totals["Product"],
                    y=prod_totals["Total_Units"],
                    marker_color=bar_colors,
                    text=prod_totals["Total_Units"].map(lambda v: f"{int(v):,}"),
                    textposition="outside",
                )
            ]
        )
        fig_bar.update_layout(
            title="Total Historical Units Sold by Product",
            xaxis_title="Product",
            yaxis_title="Total Units Sold",
            showlegend=False,
        )
        st.plotly_chart(apply_chart_theme(fig_bar, height=380), use_container_width=True)

    with right_col:
        st.subheader("Recent 90-Day Sales Trends by Product")
        recent_90 = df[df["Date"] > max_date - pd.Timedelta(days=90)].copy()
        fig_recent = px.line(
            recent_90,
            x="Date",
            y="Units_Sold",
            color="Product",
            color_discrete_map={
                p: get_product_color(p, i)
                for i, p in enumerate(sorted(df["Product"].unique()))
            },
            title="Last 90 Days Daily Sales Trajectory",
        )
        fig_recent.update_layout(xaxis_title="Date", yaxis_title="Daily Units Sold")
        st.plotly_chart(apply_chart_theme(fig_recent, height=380), use_container_width=True)

    st.subheader("Product Performance Snapshot")
    display_stats = prod_totals.copy()
    display_stats["Share_%"] = (
        display_stats["Total_Units"] / total_sales * 100.0
    ).round(1)
    display_stats["Avg_Daily"] = display_stats["Avg_Daily"].round(1)
    st.dataframe(display_stats, use_container_width=True, hide_index=True)
