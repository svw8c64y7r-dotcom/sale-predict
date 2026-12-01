"""Page 7: Model Performance & Evaluation Comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui_helpers import ALGO_COLORS, apply_chart_theme, render_page_header
from src.model_evaluation import METRIC_EXPLANATIONS, build_best_model_summary


def render_model_performance_page(bundle: dict[str, Any] | None) -> None:
    """Render metric comparisons, actual-vs-predicted plots, and beginner-friendly metric guides."""
    render_page_header(
        title="Model Performance",
        subtitle=(
            "Compare Decision Tree, Random Forest, Gradient Boosting, XGBoost, and naive "
            "baselines across all five products using leak-free 90-day multi-step evaluation."
        ),
        badge="Chronological Evaluation • MAE, MSE, RMSE, R² Score",
    )

    if bundle is None:
        st.warning(
            "No trained evaluation results found. Please run training on the "
            "**AI Model Training** page first."
        )
        return

    metrics_df: pd.DataFrame = bundle["metrics_df"].copy()
    test_preds_df: pd.DataFrame = bundle.get("test_predictions_df", pd.DataFrame()).copy()
    best_summary = build_best_model_summary(metrics_df)

    st.subheader("Best-Performing Model per Product")
    st.dataframe(best_summary, use_container_width=True, hide_index=True)

    # Interactive metric comparison charts
    c_left, c_right = st.columns(2)
    with c_left:
        fig_rmse = px.bar(
            metrics_df,
            x="Product",
            y="RMSE",
            color="Algorithm",
            barmode="group",
            color_discrete_map=ALGO_COLORS,
            title="Test RMSE Comparison by Product & Algorithm (Lower is Better)",
        )
        st.plotly_chart(apply_chart_theme(fig_rmse, height=390), use_container_width=True)

    with c_right:
        fig_mae = px.bar(
            metrics_df,
            x="Product",
            y="MAE",
            color="Algorithm",
            barmode="group",
            color_discrete_map=ALGO_COLORS,
            title="Test MAE Comparison by Product & Algorithm (Lower is Better)",
        )
        st.plotly_chart(apply_chart_theme(fig_mae, height=390), use_container_width=True)

    fig_r2 = px.bar(
        metrics_df,
        x="Product",
        y="R2",
        color="Algorithm",
        barmode="group",
        color_discrete_map=ALGO_COLORS,
        title="Test R² Score Comparison (Higher is Better; 0 = Test Mean Baseline)",
    )
    fig_r2.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
    st.plotly_chart(apply_chart_theme(fig_r2, height=360), use_container_width=True)

    st.subheader("Full Evaluation Metrics Table (MAE, MSE, RMSE, R²)")
    st.dataframe(
        metrics_df.sort_values(["Product", "Is_Baseline", "RMSE"]),
        use_container_width=True,
        hide_index=True,
    )

    # Actual vs Predicted interactive inspection
    if not test_preds_df.empty:
        st.markdown("---")
        st.subheader("Actual vs. Predicted Sales (90-Day Chronological Holdout Test)")

        products = sorted(metrics_df["Product"].unique().tolist())
        algos = metrics_df["Algorithm"].unique().tolist()

        p_col1, p_col2 = st.columns([1.2, 2.8])
        with p_col1:
            sel_product = st.selectbox("Select Product", options=products, key="perf_prod")
        with p_col2:
            best_for_prod = bundle["best_algorithm_by_product"].get(sel_product)
            default_algos = [a for a in [best_for_prod, "Baseline: Previous Week Same Day"] if a in algos]
            sel_algos = st.multiselect(
                "Compare Algorithms on Test Window",
                options=algos,
                default=default_algos,
                key="perf_algos",
            )

        if sel_algos:
            prod_preds = test_preds_df[test_preds_df["Product"] == sel_product].copy()
            actual_series = (
                prod_preds[["Date", "Actual_Units_Sold"]]
                .drop_duplicates(subset=["Date"])
                .sort_values("Date")
            )

            fig_avp = go.Figure()
            fig_avp.add_trace(
                go.Scatter(
                    x=actual_series["Date"],
                    y=actual_series["Actual_Units_Sold"],
                    mode="lines",
                    name="Actual Sales",
                    line=dict(color="#0F172A", width=2.5),
                )
            )
            for algo in sel_algos:
                sub = prod_preds[prod_preds["Algorithm"] == algo].sort_values("Date")
                fig_avp.add_trace(
                    go.Scatter(
                        x=sub["Date"],
                        y=sub["Predicted_Units_Sold"],
                        mode="lines",
                        name=algo,
                        line=dict(color=ALGO_COLORS.get(algo, "#2563EB"), width=2.0, dash="dash"),
                    )
                )
            fig_avp.update_layout(
                title=f"Actual vs Predicted Units Sold — {sel_product} (Multi-Step Holdout Test)",
                xaxis_title="Date",
                yaxis_title="Units Sold",
            )
            st.plotly_chart(apply_chart_theme(fig_avp, height=400), use_container_width=True)

            # Residuals scatter/histogram for selected best or first algorithm
            primary_algo = sel_algos[0]
            sub_res = prod_preds[prod_preds["Algorithm"] == primary_algo].copy()
            sub_res["Residual"] = sub_res["Actual_Units_Sold"] - sub_res["Predicted_Units_Sold"]
            fig_res = px.histogram(
                sub_res,
                x="Residual",
                nbins=25,
                title=f"Prediction Error Distribution (Actual − Predicted) for {sel_product} ({primary_algo})",
                color_discrete_sequence=[ALGO_COLORS.get(primary_algo, "#2563EB")],
            )
            fig_res.add_vline(x=0.0, line_dash="dash", line_color="#0F172A")
            st.plotly_chart(apply_chart_theme(fig_res, height=300), use_container_width=True)

    # Beginner-friendly metric explanations
    st.markdown("---")
    st.subheader("Understanding Model Evaluation Metrics (Beginner's Guide)")
    exp_cols = st.columns(2)
    for idx, (metric_key, info) in enumerate(METRIC_EXPLANATIONS.items()):
        with exp_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="section-card">
                    <strong>{metric_key} — {info['full_name']}</strong><br/>
                    <span style="color:#334155;">{info['meaning']}</span><br/>
                    <em style="color:#1D4ED8;">How to read it: {info['interpretation']}</em>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "Note on Multi-Step Recursive R²: Evaluating 90 days ahead recursively without seeing "
        "actual test-period sales is substantially harder than 1-day-ahead forecasting because "
        "random daily noise cannot be corrected day-by-day. Lower R² values reflect realistic "
        "multi-month forecast uncertainty on synthetic noisy daily sales."
    )
