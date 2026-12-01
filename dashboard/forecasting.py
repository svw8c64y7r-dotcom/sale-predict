"""Page 4: Future Sales Prediction & Multi-Step Recursive Forecasting."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import (
    apply_chart_theme,
    cached_generate_forecasts,
    get_bundle_cache_key,
    get_product_color,
    render_page_header,
)
from src.forecasting import (
    DEFAULT_FORECAST_DIR,
    VALID_HORIZONS,
    aggregate_monthly_forecast,
    aggregate_weekly_forecast,
    save_forecast_outputs,
)


def render_forecasting_page(
    clean_df: pd.DataFrame,
    bundle: dict[str, Any] | None,
) -> None:
    """Render future daily/weekly/monthly forecasts, CSV export, and test actual-vs-predicted."""
    render_page_header(
        title="Future Sales Prediction",
        subtitle=(
            "Generate leak-free recursive multi-step daily sales forecasts for the next "
            "7, 30, 60, or 90 days using trained per-product ML models."
        ),
        badge="Recursive Multi-Step Forecasting • Estimates on Synthetic History",
    )

    if bundle is None:
        st.warning(
            "No trained models are currently loaded. Please visit **AI Model Training** "
            "to train and save models before generating forecasts."
        )
        return

    cfg = bundle["config"]
    last_obs = pd.Timestamp(cfg["last_observed_date"])
    forecast_start = (last_obs + pd.Timedelta(days=1)).date().isoformat()
    available_products = sorted(bundle["best_models"].keys())
    available_algos = ["Best Model (Auto-Selected)"] + cfg.get("algorithms", [])

    # Controls
    c1, c2, c3 = st.columns([2, 1.2, 1.5])
    with c1:
        selection_mode = st.radio(
            "Product Scope",
            options=["All Products", "Select Specific Product(s)"],
            horizontal=True,
            key="fc_scope",
        )
        if selection_mode == "All Products":
            selected_products = available_products
        else:
            selected_products = st.multiselect(
                "Choose Product(s)",
                options=available_products,
                default=available_products[:2],
                key="fc_products",
            )
    with c2:
        horizon_days = st.selectbox(
            "Forecast Horizon",
            options=VALID_HORIZONS,
            index=1,  # Default: 30 days
            format_func=lambda d: f"Next {d} days",
            key="fc_horizon",
        )
    with c3:
        algo_choice = st.selectbox(
            "Model Selection",
            options=available_algos,
            index=0,
            key="fc_algo",
        )

    if not selected_products:
        st.warning("Select at least one product to generate forecasts.")
        return

    st.info(
        f"Forecast window starts on **{forecast_start}** (the day immediately after the final "
        f"historical observation `{cfg['last_observed_date']}`). Each predicted day feeds back into "
        "lag and rolling features without using unavailable future actuals."
    )

    try:
        long_df, wide_df = cached_generate_forecasts(
            _bundle=bundle,
            cache_key=get_bundle_cache_key(bundle),
            horizon_days=int(horizon_days),
            products_tuple=tuple(selected_products),
            algorithm_override=algo_choice,
        )
        save_forecast_outputs(
            wide_df=wide_df,
            long_df=long_df,
            horizon_days=int(horizon_days),
            output_dir=DEFAULT_FORECAST_DIR,
        )
    except Exception as exc:
        st.error(f"Failed to generate forecasts: {exc}")
        return

    # Summary KPIs
    total_pred_units = int(long_df["Predicted_Units_Sold"].sum())
    avg_daily_basket = float(wide_df["Total_Units"].mean())
    prod_sums = long_df.groupby("Product")["Predicted_Units_Sold"].sum().sort_values(ascending=False)
    top_prod = prod_sums.index[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Total {horizon_days}-Day Forecast", f"{total_pred_units:,} units")
    k2.metric("Expected Daily Basket Avg", f"{avg_daily_basket:,.1f} units/day")
    k3.metric("Highest Forecast Demand", str(top_prod), delta=f"{int(prod_sums.iloc[0]):,} units", delta_color="off")
    k4.metric("Forecast Date Range", f"{forecast_start} → {wide_df['Date_Str'].iloc[-1]}")

    # Historical context (last 60 days) + recursive forecast chart
    st.subheader(f"Historical Context & Next {horizon_days}-Day Forecast")
    hist_df = clean_df.copy()
    hist_df["Date"] = pd.to_datetime(hist_df["Date"])
    cutoff_hist = last_obs - pd.Timedelta(days=60)
    recent_hist = hist_df[
        (hist_df["Product"].isin(selected_products)) & (hist_df["Date"] >= cutoff_hist)
    ]

    fig_fc = go.Figure()
    for idx, prod in enumerate(selected_products):
        color = get_product_color(prod, idx)
        h_sub = recent_hist[recent_hist["Product"] == prod].sort_values("Date")
        f_sub = long_df[long_df["Product"] == prod].sort_values("Date")

        fig_fc.add_trace(
            go.Scatter(
                x=h_sub["Date"],
                y=h_sub["Units_Sold"],
                mode="lines",
                name=f"{prod} (Historical)",
                line=dict(color=color, width=1.8, dash="solid"),
                opacity=0.6,
            )
        )
        # Connect forecast cleanly from last historical observation
        if not h_sub.empty and not f_sub.empty:
            bridge_x = [h_sub["Date"].iloc[-1]] + f_sub["Date"].tolist()
            bridge_y = [h_sub["Units_Sold"].iloc[-1]] + f_sub["Predicted_Units_Sold"].tolist()
        else:
            bridge_x = f_sub["Date"].tolist()
            bridge_y = f_sub["Predicted_Units_Sold"].tolist()

        fig_fc.add_trace(
            go.Scatter(
                x=bridge_x,
                y=bridge_y,
                mode="lines+markers",
                name=f"{prod} (Forecast)",
                line=dict(color=color, width=2.6, dash="dot"),
                marker=dict(size=4),
            )
        )

    fig_fc.add_vline(
        x=last_obs.timestamp() * 1000,
        line_dash="dash",
        line_color="#475569",
        annotation_text="Forecast Start",
        annotation_position="top left",
    )
    fig_fc.update_layout(
        title=f"Last 60 Days Actual vs Next {horizon_days} Days Recursive Forecast",
        xaxis_title="Date",
        yaxis_title="Units Sold",
    )
    st.plotly_chart(apply_chart_theme(fig_fc, height=440), use_container_width=True)

    # Structured forecast table & CSV download
    tab_daily, tab_weekly, tab_monthly, tab_test = st.tabs(
        [
            "Daily Forecast Table",
            "Weekly Demand",
            "Monthly Demand",
            "Historical Test: Actual vs Predicted",
        ]
    )

    with tab_daily:
        display_wide = wide_df.drop(columns=["Date"], errors="ignore").rename(columns={"Date_Str": "Date"})
        cols = ["Date"] + [c for c in display_wide.columns if c != "Date"]
        display_wide = display_wide[cols]
        st.dataframe(display_wide, use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label=f"Download {horizon_days}-Day Forecast Table (CSV)",
                data=display_wide.to_csv(index=False).encode("utf-8"),
                file_name=f"sales_forecast_next_{horizon_days}_days_wide.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            export_long = long_df.copy()
            export_long["Date"] = pd.to_datetime(export_long["Date"]).dt.strftime("%Y-%m-%d")
            st.download_button(
                label=f"Download {horizon_days}-Day Detailed Forecast (Long CSV)",
                data=export_long.to_csv(index=False).encode("utf-8"),
                file_name=f"sales_forecast_next_{horizon_days}_days_long.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with tab_weekly:
        weekly_df = aggregate_weekly_forecast(long_df)
        fig_w = px.bar(
            weekly_df,
            x="Week_Label",
            y="Predicted_Weekly_Units",
            color="Product",
            barmode="group",
            color_discrete_map={p: get_product_color(p, i) for i, p in enumerate(available_products)},
            title=f"Predicted Weekly Demand (Next {horizon_days} Days)",
        )
        st.plotly_chart(apply_chart_theme(fig_w, height=370), use_container_width=True)
        st.dataframe(weekly_df.drop(columns=["Week_Start"]), use_container_width=True, hide_index=True)

    with tab_monthly:
        monthly_df = aggregate_monthly_forecast(long_df)
        fig_m = px.bar(
            monthly_df,
            x="Month_Label",
            y="Predicted_Monthly_Units",
            color="Product",
            barmode="group",
            color_discrete_map={p: get_product_color(p, i) for i, p in enumerate(available_products)},
            title=f"Predicted Monthly Demand (Next {horizon_days} Days)",
        )
        st.plotly_chart(apply_chart_theme(fig_m, height=370), use_container_width=True)
        st.dataframe(monthly_df.drop(columns=["Month_Start"]), use_container_width=True, hide_index=True)

    with tab_test:
        test_preds_df = bundle.get("test_predictions_df", pd.DataFrame())
        if test_preds_df.empty:
            st.info("No holdout test predictions available.")
        else:
            test_prod = st.selectbox(
                "Inspect Holdout Test Period Actual vs Predicted for Product",
                options=selected_products,
                key="fc_test_prod",
            )
            best_algo = bundle["best_algorithm_by_product"].get(test_prod)
            sub_t = test_preds_df[
                (test_preds_df["Product"] == test_prod)
                & (test_preds_df["Algorithm"] == best_algo)
            ].sort_values("Date")
            fig_t = go.Figure()
            fig_t.add_trace(
                go.Scatter(
                    x=sub_t["Date"],
                    y=sub_t["Actual_Units_Sold"],
                    mode="lines",
                    name="Actual Sales",
                    line=dict(color="#0F172A", width=2.2),
                )
            )
            fig_t.add_trace(
                go.Scatter(
                    x=sub_t["Date"],
                    y=sub_t["Predicted_Units_Sold"],
                    mode="lines",
                    name=f"Predicted ({best_algo})",
                    line=dict(color=get_product_color(test_prod), width=2.2, dash="dash"),
                )
            )
            fig_t.update_layout(
                title=f"Holdout Test Period Actual vs Predicted — {test_prod} ({best_algo})",
                xaxis_title="Date",
                yaxis_title="Units Sold",
            )
            st.plotly_chart(apply_chart_theme(fig_t, height=380), use_container_width=True)
