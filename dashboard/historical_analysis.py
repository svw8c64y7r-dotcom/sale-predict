"""Page 2: Historical Sales Analysis."""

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


def render_historical_analysis_page(clean_df: pd.DataFrame) -> None:
    """Render interactive historical analysis with daily/weekly/monthly views and comparisons."""
    render_page_header(
        title="Historical Sales Analysis",
        subtitle=(
            "Explore daily, weekly, and monthly demand patterns, seasonality, and "
            "cross-product sales comparisons."
        ),
        badge="Exploratory Analytics • Synthetic Historical Records",
    )

    df = clean_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    all_products = sorted(df["Product"].unique().tolist())

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    # Filter controls
    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    with ctrl1:
        selected_products = st.multiselect(
            "Select Product(s)",
            options=all_products,
            default=all_products,
            key="hist_products",
        )
    with ctrl2:
        date_range = st.date_input(
            "Select Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="hist_date_range",
        )
    with ctrl3:
        granularity = st.selectbox(
            "Primary Chart Granularity",
            options=["Daily", "Weekly", "Monthly"],
            index=0,
            key="hist_granularity",
        )

    if not selected_products:
        st.warning("Please select at least one product to visualize historical sales.")
        return

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    filtered = df[
        (df["Product"].isin(selected_products))
        & (df["Date"].dt.date >= start_d)
        & (df["Date"].dt.date <= end_d)
    ].copy()

    if filtered.empty:
        st.warning("No records match the selected product and date range.")
        return

    color_map = {p: get_product_color(p, i) for i, p in enumerate(all_products)}

    # Summary KPIs for filtered selection
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Total Sales", f"{int(filtered['Units_Sold'].sum()):,} units")
    k2.metric("Filtered Records", f"{len(filtered):,}")
    k3.metric("Mean Daily Units / Product", f"{filtered['Units_Sold'].mean():.1f}")
    k4.metric("Peak Single-Day Sale", f"{int(filtered['Units_Sold'].max()):,} units")

    # Daily / Weekly / Monthly aggregations
    daily_df = filtered.sort_values(["Date", "Product"])
    weekly_df = (
        filtered.set_index("Date")
        .groupby("Product")["Units_Sold"]
        .resample("W-MON")
        .sum()
        .reset_index()
    )
    monthly_df = (
        filtered.set_index("Date")
        .groupby("Product")["Units_Sold"]
        .resample("MS")
        .sum()
        .reset_index()
    )

    tab_main, tab_all, tab_seasonality = st.tabs(
        [
            f"{granularity} Sales View",
            "Daily • Weekly • Monthly Breakdown",
            "Product Comparison & Seasonality",
        ]
    )

    with tab_main:
        if granularity == "Daily":
            plot_df, y_title = daily_df, "Daily Units Sold"
        elif granularity == "Weekly":
            plot_df, y_title = weekly_df, "Weekly Units Sold"
        else:
            plot_df, y_title = monthly_df, "Monthly Units Sold"

        fig = px.line(
            plot_df,
            x="Date",
            y="Units_Sold",
            color="Product",
            color_discrete_map=color_map,
            title=f"{granularity} Sales Trend ({start_d} to {end_d})",
        )
        fig.update_layout(xaxis_title="Date", yaxis_title=y_title)
        st.plotly_chart(apply_chart_theme(fig, height=430), use_container_width=True)

    with tab_all:
        st.subheader("Daily Sales")
        fig_d = px.line(
            daily_df,
            x="Date",
            y="Units_Sold",
            color="Product",
            color_discrete_map=color_map,
        )
        st.plotly_chart(apply_chart_theme(fig_d, height=320), use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Weekly Sales")
            fig_w = px.line(
                weekly_df,
                x="Date",
                y="Units_Sold",
                color="Product",
                color_discrete_map=color_map,
            )
            st.plotly_chart(apply_chart_theme(fig_w, height=320), use_container_width=True)

        with c_right:
            st.subheader("Monthly Sales")
            fig_m = px.bar(
                monthly_df,
                x="Date",
                y="Units_Sold",
                color="Product",
                barmode="group",
                color_discrete_map=color_map,
            )
            st.plotly_chart(apply_chart_theme(fig_m, height=320), use_container_width=True)

    with tab_seasonality:
        col_a, col_b = st.columns(2)
        with col_a:
            day_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            dow_df = (
                filtered.groupby(["Day_Of_Week", "Product"], as_index=False)["Units_Sold"]
                .mean()
            )
            dow_df["Day_Of_Week"] = pd.Categorical(
                dow_df["Day_Of_Week"], categories=day_order, ordered=True
            )
            dow_df = dow_df.sort_values("Day_Of_Week")
            fig_dow = px.bar(
                dow_df,
                x="Day_Of_Week",
                y="Units_Sold",
                color="Product",
                barmode="group",
                color_discrete_map=color_map,
                title="Average Daily Sales by Day of Week",
            )
            st.plotly_chart(apply_chart_theme(fig_dow, height=380), use_container_width=True)

        with col_b:
            yr_df = (
                filtered.groupby(["Year", "Product"], as_index=False)["Units_Sold"]
                .mean()
            )
            fig_yr = px.line(
                yr_df,
                x="Year",
                y="Units_Sold",
                color="Product",
                markers=True,
                color_discrete_map=color_map,
                title="Year-over-Year Average Daily Demand",
            )
            fig_yr.update_xaxes(dtick=1)
            st.plotly_chart(apply_chart_theme(fig_yr, height=380), use_container_width=True)

        comp_table = (
            filtered.groupby("Product", as_index=False)["Units_Sold"]
            .agg(
                Records="count",
                Total_Units="sum",
                Mean_Daily="mean",
                Median_Daily="median",
                Std_Dev="std",
                Min_Daily="min",
                Max_Daily="max",
            )
            .sort_values("Total_Units", ascending=False)
        )
        comp_table[["Mean_Daily", "Std_Dev"]] = comp_table[["Mean_Daily", "Std_Dev"]].round(2)
        st.subheader("Filtered Product Comparison Table")
        st.dataframe(comp_table, use_container_width=True, hide_index=True)
