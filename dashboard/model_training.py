"""Page 3: AI Model Training & Chronological Pipeline Control."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard.ui_helpers import render_page_header
from src.feature_engineering import DATE_FEATURE_COLUMNS, LAG_FEATURE_COLUMNS
from src.model_evaluation import build_best_model_summary
from src.model_training import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_CV_SPLITS,
    DEFAULT_METRICS_PATH,
    DEFAULT_TEST_DAYS,
    XGBOOST_AVAILABLE,
    train_and_evaluate_models,
)


def render_model_training_page(clean_df: pd.DataFrame) -> dict[str, Any] | None:
    """Render model training controls, progress tracking, status, and evaluation summary."""
    render_page_header(
        title="AI Model Training",
        subtitle=(
            "Train separate time-series regression models per product using chronological splits, "
            "TimeSeriesSplit cross-validation, and leak-free recursive test evaluation."
        ),
        badge="Scikit-Learn + XGBoost + Joblib Persistence",
    )

    bundle: dict[str, Any] | None = st.session_state.get("model_bundle")

    # Training status banner
    if bundle is not None:
        cfg = bundle["config"]
        st.success(
            f"Model Status: **Trained & Saved** | Last trained (UTC): `{cfg.get('trained_at_utc', 'N/A')}` | "
            f"History: `{cfg.get('origin_date')}` to `{cfg.get('last_observed_date')}` | "
            f"Test Window: `{cfg.get('test_days')}` days | Products: `{len(cfg.get('products', []))}`"
        )
    else:
        st.warning(
            "Model Status: **Not Trained** — Click **Train Models** below to train and save "
            "forecasting models for all products."
        )

    # Training configuration & details
    col_cfg, col_info = st.columns([1.2, 1.8])
    with col_cfg:
        st.subheader("Training Configuration")
        test_days = st.slider(
            "Chronological Holdout Test Window (days)",
            min_value=30,
            max_value=180,
            value=DEFAULT_TEST_DAYS,
            step=15,
            help="Final N days held out chronologically for recursive multi-step evaluation.",
        )
        cv_splits = st.slider(
            "TimeSeriesSplit CV Folds",
            min_value=3,
            max_value=7,
            value=DEFAULT_CV_SPLITS,
            step=1,
            help="Expanding-window chronological cross-validation folds on training history.",
        )
        train_clicked = st.button(
            "Train / Retrain All Product Models",
            type="primary",
            use_container_width=True,
        )

    with col_info:
        st.subheader("Pipeline Architecture & Leakage Safeguards")
        algos_text = "Random Forest, Decision Tree, Gradient Boosting"
        if XGBOOST_AVAILABLE:
            algos_text += ", XGBoost"
        else:
            algos_text += " (XGBoost not installed)"
        st.markdown(
            f"""
            - **ML Algorithms**: {algos_text}
            - **Naive Baselines**: Previous-Day Sales, Previous-Week Same-Day Sales
            - **Chronological Split**: Zero random shuffling; last **{test_days} days** evaluated strictly via recursive multi-step forecasting (no future actuals used as features).
            - **Date Features ({len(DATE_FEATURE_COLUMNS)})**: `{', '.join(DATE_FEATURE_COLUMNS)}`
            - **Causal Lag Features ({len(LAG_FEATURE_COLUMNS)})**: `{', '.join(LAG_FEATURE_COLUMNS)}` (all shifted by ≥ 1 day)
            - **Model Selection**: Best algorithm chosen per product by lowest recursive test **RMSE** (tie-broken by MAE).
            """
        )

    if train_clicked:
        progress_bar = st.progress(0.0, text="Initializing training pipeline...")
        status_slot = st.empty()

        def _update_progress(pct: float, msg: str) -> None:
            progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)
            status_slot.caption(msg)

        try:
            trained_bundle = train_and_evaluate_models(
                clean_df=clean_df,
                test_days=test_days,
                cv_splits=cv_splits,
                bundle_path=DEFAULT_BUNDLE_PATH,
                metrics_path=DEFAULT_METRICS_PATH,
                progress_callback=_update_progress,
            )
            st.session_state["model_bundle"] = trained_bundle
            st.session_state["needs_retrain"] = False
            bundle = trained_bundle
            progress_bar.progress(1.0, text="Training and evaluation completed successfully!")
            st.success(
                f"Models trained and saved to `{DEFAULT_BUNDLE_PATH}`. "
                f"Metrics report saved to `{DEFAULT_METRICS_PATH}`."
            )
        except ValueError as exc:
            progress_bar.empty()
            st.error(f"Training Validation Error: {exc}")
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Unexpected error during model training: {exc}")

    if bundle is not None:
        st.markdown("---")
        metrics_df: pd.DataFrame = bundle["metrics_df"]
        best_summary = build_best_model_summary(metrics_df)

        st.subheader("Selected Best Model per Product")
        st.dataframe(best_summary, use_container_width=True, hide_index=True)

        st.subheader("Complete Model & Baseline Comparison Table")
        display_df = metrics_df.sort_values(["Product", "RMSE"]).reset_index(drop=True)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    return bundle
