"""Page 8: Interactive AI Sales & Forecast Assistant powered by trained ML models."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import apply_chart_theme, get_product_color, render_page_header
from src.ai_assistant import answer_sales_question


def _render_result_visuals(result: dict[str, Any], key_prefix: str) -> None:
    """Render structured table and Plotly bar chart for an assistant answer."""
    table_rows = result.get("table", [])
    chart_series = result.get("chart_series", [])

    if chart_series:
        chart_df = pd.DataFrame(chart_series)
        fig = px.bar(
            chart_df,
            x="label",
            y="value",
            color="label",
            color_discrete_map={
                row["label"]: get_product_color(row["label"], idx)
                for idx, row in enumerate(chart_series)
            },
            text="value",
            title=f"AI Breakdown ({chart_series[0].get('kind', 'Units')})",
            labels={"label": "Product", "value": "Units"},
        )
        fig.update_traces(textposition="outside", showlegend=False)
        st.plotly_chart(apply_chart_theme(fig, height=320), use_container_width=True, key=key_prefix)

    if table_rows:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


def render_ai_assistant_page(clean_df: pd.DataFrame, bundle: dict[str, Any] | None) -> None:
    """Render natural-language Q&A and arbitrary-date forecast assistant."""
    render_page_header(
        "AI Sales Assistant",
        "Ask about any future day, specific product, forecast window, inventory stock coverage, or model accuracy.",
        badge="Natural-Language Forecasting & Data Lookup",
    )

    if bundle is None:
        st.warning("No trained model bundle is loaded. Train models on **3. AI Model Training** first.")
        return

    last_obs = pd.Timestamp(bundle["config"]["last_observed_date"]).date()
    default_future = last_obs + timedelta(days=1)

    with st.expander("Quick Lookup: Predict All Products for Any Specific Date", expanded=True):
        c1, c2 = st.columns([2, 1])
        with c1:
            picked_date = st.date_input(
                "Pick any historical or future date",
                value=default_future,
                min_value=pd.Timestamp(clean_df["Date"].min()).date(),
                max_value=last_obs + timedelta(days=730),
                key="ai_date_picker",
            )
        with c2:
            st.markdown("<br/>", unsafe_allow_html=True)
            lookup_clicked = st.button(
                "Get All Products for Selected Date",
                type="primary",
                use_container_width=True,
            )

        if lookup_clicked and isinstance(picked_date, date):
            prompt = f"What will sales be for all products on {picked_date.isoformat()}?"
            st.session_state.setdefault("ai_chat_history", []).append({"role": "user", "content": prompt})
            res = answer_sales_question(prompt, clean_df=clean_df, bundle=bundle)
            st.session_state["ai_chat_history"].append({"role": "assistant", "result": res})

    st.markdown("**Try Sample Questions:**")
    sample_cols = st.columns(4)
    samples = [
        f"What will sales be for all products on {(last_obs + timedelta(days=25)).isoformat()}?",
        "Predict Bread and Milk for next 14 days",
        "Show December 2026 forecast for every product",
        "If I have 1200 Milk and 600 Bread, how long will stock last?",
    ]
    for idx, sample_q in enumerate(samples):
        if sample_cols[idx].button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
            st.session_state.setdefault("ai_chat_history", []).append({"role": "user", "content": sample_q})
            res = answer_sales_question(sample_q, clean_df=clean_df, bundle=bundle)
            st.session_state["ai_chat_history"].append({"role": "assistant", "result": res})

    user_prompt = st.chat_input(
        "Ask about any future day (e.g. 'Sales for all products on 2027-01-15' or 'Next 21 days for Sugar')..."
    )
    if user_prompt:
        st.session_state.setdefault("ai_chat_history", []).append({"role": "user", "content": user_prompt})
        res = answer_sales_question(user_prompt, clean_df=clean_df, bundle=bundle)
        st.session_state["ai_chat_history"].append({"role": "assistant", "result": res})

    history = st.session_state.get("ai_chat_history", [])
    if not history:
        st.info(
            f"Ready! Ask about any historical date (`{clean_df['Date'].min().strftime('%Y-%m-%d')}` to "
            f"`{last_obs.isoformat()}`) or any future date up to `{(last_obs + timedelta(days=730)).isoformat()}`."
        )
        return

    for idx, msg in enumerate(history):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant"):
                res = msg["result"]
                st.markdown(res["answer"])
                _render_result_visuals(res, key_prefix=f"ai_chart_{idx}")
