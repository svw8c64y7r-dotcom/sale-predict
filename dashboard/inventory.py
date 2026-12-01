"""Page 5: Inventory Intelligence & Stock Sufficiency Analysis."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import (
    apply_chart_theme,
    cached_demand_intelligence,
    get_bundle_cache_key,
    get_product_color,
    render_page_header,
)
from src.inventory_analysis import evaluate_stock_sufficiency


def render_inventory_page(
    clean_df: pd.DataFrame,
    bundle: dict[str, Any] | None,
) -> None:
    """Render predicted demand intelligence and user-entered stock sufficiency analysis."""
    render_page_header(
        title="Inventory Insights",
        subtitle=(
            "Translate 7, 30, and 90-day ML demand forecasts into stock requirements, "
            "demand momentum signals, and shortage risk alerts."
        ),
        badge="Demand Intelligence • Predicted Demand vs User-Entered Stock",
    )

    if bundle is None:
        st.warning(
            "Trained forecasting models are required for inventory demand intelligence. "
            "Please train models on the **AI Model Training** page first."
        )
        return

    st.info(
        "**Important Distinction:** Predicted demand figures come from your trained ML models. "
        "This application **does not know actual warehouse inventory levels** unless you enter "
        "your current available stock quantities below."
    )

    try:
        cached = cached_demand_intelligence(
            _bundle=bundle,
            _clean_df=clean_df,
            cache_key=f"{get_bundle_cache_key(bundle)}:{len(clean_df)}",
            trend_window_days=30,
            trend_threshold_pct=2.0,
        )
        forecast_90_long = cached["forecast_90_long"]
        intel = cached["intel"]
    except Exception as exc:
        st.error(f"Could not compute inventory demand intelligence: {exc}")
        return

    summary_df: pd.DataFrame = intel["summary_df"]

    # High-level demand KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Highest-Demanding Product",
        intel["highest_demand_product"],
        delta=f"{intel['highest_demand_monthly']:,} units / 30D",
        delta_color="off",
    )
    k2.metric(
        "Lowest-Demanding Product",
        intel["lowest_demand_product"],
        delta=f"{intel['lowest_demand_monthly']:,} units / 30D",
        delta_color="off",
    )
    inc_str = ", ".join(intel["increasing_products"]) if intel["increasing_products"] else "None (>+2%)"
    dec_str = ", ".join(intel["decreasing_products"]) if intel["decreasing_products"] else "None (<-2%)"
    k3.metric("Increasing Demand (>+2%)", inc_str)
    k4.metric("Decreasing Demand (<-2%)", dec_str)

    st.subheader("Predicted Demand & Stock Requirement Summary (7 / 30 / 90 Days)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Demand requirement bar chart across horizons
    req_melted = summary_df.melt(
        id_vars="Product",
        value_vars=["Est_Stock_7D", "Est_Stock_30D", "Est_Stock_90D"],
        var_name="Horizon",
        value_name="Estimated_Units_Required",
    )
    req_melted["Horizon"] = req_melted["Horizon"].map(
        {
            "Est_Stock_7D": "Next 7 Days",
            "Est_Stock_30D": "Next 30 Days",
            "Est_Stock_90D": "Next 90 Days",
        }
    )
    fig_req = px.bar(
        req_melted,
        x="Product",
        y="Estimated_Units_Required",
        color="Horizon",
        barmode="group",
        title="Estimated Stock Requirements by Product (7, 30, and 90 Days)",
        color_discrete_sequence=["#0EA5E9", "#2563EB", "#1E293B"],
    )
    st.plotly_chart(apply_chart_theme(fig_req, height=370), use_container_width=True)

    st.markdown("---")
    st.subheader("User-Entered Current Stock & Sufficiency Calculator")

    safety_buffer = st.slider(
        "Safety Stock Buffer (%)",
        min_value=0,
        max_value=50,
        value=10,
        step=5,
        help="Adds a percentage cushion on top of baseline predicted demand.",
        key="inv_safety_buffer",
    )

    products_sorted = summary_df["Product"].tolist()
    input_cols = st.columns(len(products_sorted))
    current_stock: dict[str, float] = {}

    for col, prod in zip(input_cols, products_sorted):
        default_qty = int(
            summary_df.loc[summary_df["Product"] == prod, "Est_Stock_30D"].iloc[0] * 0.75
        )
        with col:
            current_stock[prod] = float(
                st.number_input(
                    f"{prod} Stock",
                    min_value=0,
                    max_value=1_000_000,
                    value=default_qty,
                    step=50,
                    key=f"stock_input_{prod}",
                    help=f"Enter your actual available inventory for {prod}.",
                )
            )

    sufficiency_df = evaluate_stock_sufficiency(
        forecast_90_long=forecast_90_long,
        current_stock=current_stock,
        safety_buffer_pct=float(safety_buffer),
    )

    # Shortage warnings
    critical = sufficiency_df[sufficiency_df["Shortage_7D"] > 0]
    warning_30 = sufficiency_df[
        (sufficiency_df["Shortage_7D"] == 0) & (sufficiency_df["Shortage_30D"] > 0)
    ]

    if not critical.empty:
        crit_items = ", ".join(
            f"{r['Product']} (short {int(r['Shortage_7D']):,} units in 7D)"
            for _, r in critical.iterrows()
        )
        st.error(f"**7-Day Shortage Warning:** {crit_items}")
    if not warning_30.empty:
        warn_items = ", ".join(
            f"{r['Product']} (short {int(r['Shortage_30D']):,} units in 30D)"
            for _, r in warning_30.iterrows()
        )
        st.warning(f"**30-Day Low Stock Warning:** {warn_items}")
    if critical.empty and warning_30.empty:
        st.success(
            "User-entered stock levels cover at least 30 days of predicted demand "
            f"(with {safety_buffer}% safety buffer) across all products."
        )

    # Visual comparison: User-Entered Stock vs 30-Day Predicted Requirement
    fig_cov = go.Figure()
    fig_cov.add_trace(
        go.Bar(
            x=sufficiency_df["Product"],
            y=sufficiency_df["User_Entered_Stock"],
            name="User-Entered Current Stock",
            marker_color="#10B981",
        )
    )
    fig_cov.add_trace(
        go.Bar(
            x=sufficiency_df["Product"],
            y=sufficiency_df["Predicted_Req_30D"],
            name=f"Predicted 30-Day Need (+{safety_buffer}% buffer)",
            marker_color="#2563EB",
        )
    )
    fig_cov.update_layout(
        title="Current Available Stock vs. 30-Day Predicted Demand Requirement",
        xaxis_title="Product",
        yaxis_title="Units",
        barmode="group",
    )
    st.plotly_chart(apply_chart_theme(fig_cov, height=370), use_container_width=True)

    display_suff = sufficiency_df.drop(columns=["Days_Covered", "Days_Numeric"], errors="ignore")
    st.dataframe(display_suff, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Inventory Sufficiency & Reorder Plan (CSV)",
        data=display_suff.to_csv(index=False).encode("utf-8"),
        file_name="inventory_sufficiency_plan.csv",
        mime="text/csv",
    )
