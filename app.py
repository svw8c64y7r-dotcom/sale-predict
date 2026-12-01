"""Main Streamlit application for the AI-Based Product Sales Prediction & Forecasting System."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.ai_assistant import render_ai_assistant_page
from dashboard.dataset_management import render_dataset_management_page
from dashboard.forecasting import render_forecasting_page
from dashboard.historical_analysis import render_historical_analysis_page
from dashboard.inventory import render_inventory_page
from dashboard.model_performance import render_model_performance_page
from dashboard.model_training import render_model_training_page
from dashboard.overview import render_overview_page
from dashboard.ui_helpers import inject_custom_css
from src.data_preprocessing import load_sales_csv, preprocess_sales_data
from src.model_training import DEFAULT_BUNDLE_PATH, load_model_bundle


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "daily_product_sales_2021-01-01_to_2026-11-30.csv"
BUNDLE_PATH = BASE_DIR / DEFAULT_BUNDLE_PATH

PAGES: list[str] = [
    "1. Overview Dashboard",
    "2. Historical Sales Analysis",
    "3. AI Model Training",
    "4. Future Sales Prediction",
    "5. Inventory Insights",
    "6. Dataset Management",
    "7. Model Performance",
    "8. AI Sales Assistant",
]


@st.cache_data(show_spinner=False)
def _load_default_dataset_cached(path_str: str):
    """Load and preprocess the default dataset once per server process."""
    raw_df = load_sales_csv(Path(path_str))
    clean_df, report = preprocess_sales_data(raw_df)
    return raw_df, clean_df, report


def _initialize_session_state() -> None:
    """Load the default dataset and persisted Joblib model bundle on first app run."""
    if "clean_df" not in st.session_state:
        if not DEFAULT_DATA_PATH.exists():
            st.error(
                f"Default dataset not found at `{DEFAULT_DATA_PATH}`. "
                "Upload a dataset in **Dataset Management**."
            )
            st.stop()
        raw_df, clean_df, report = _load_default_dataset_cached(str(DEFAULT_DATA_PATH))
        st.session_state["raw_df"] = raw_df
        st.session_state["clean_df"] = clean_df
        st.session_state["quality_report"] = report
        st.session_state["dataset_source_name"] = DEFAULT_DATA_PATH.name
        st.session_state["needs_retrain"] = False

    if "model_bundle" not in st.session_state:
        st.session_state["model_bundle"] = load_model_bundle(BUNDLE_PATH)


def main() -> None:
    """Configure Streamlit app, render sidebar navigation, and route to active page."""
    st.set_page_config(
        page_title="AI Product Sales Prediction & Forecasting",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    _initialize_session_state()

    with st.sidebar:
        st.markdown("## 📈 SalesForecast AI")
        st.caption("Product Demand & Inventory Analytics")
        st.markdown("---")

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            index=0,
            key="sidebar_nav",
        )

        st.markdown("---")
        bundle = st.session_state.get("model_bundle")
        source_name = st.session_state.get("dataset_source_name", DEFAULT_DATA_PATH.name)
        clean_df = st.session_state["clean_df"]

        st.markdown("**Active Dataset**")
        st.caption(f"`{source_name}` ({len(clean_df):,} rows)")

        st.markdown("**Model Persistence Status**")
        if bundle is not None:
            st.success(f"Loaded ({len(bundle['best_models'])} products)")
            if st.session_state.get("needs_retrain"):
                st.warning("Dataset updated — retrain recommended.")
        else:
            st.warning("No saved model bundle found.")

        st.markdown("---")
        st.info(
            "**Data Notice:** The included dataset (`2021-01-01` to `2026-11-30`) contains "
            "synthetically generated historical sales figures for modeling and analytics "
            "demonstration, not actual business transactions."
        )

    clean_df = st.session_state["clean_df"]
    bundle = st.session_state.get("model_bundle")

    if selected_page == PAGES[0]:
        render_overview_page(clean_df, bundle)
    elif selected_page == PAGES[1]:
        render_historical_analysis_page(clean_df)
    elif selected_page == PAGES[2]:
        render_model_training_page(clean_df)
    elif selected_page == PAGES[3]:
        render_forecasting_page(clean_df, bundle)
    elif selected_page == PAGES[4]:
        render_inventory_page(clean_df, bundle)
    elif selected_page == PAGES[5]:
        render_dataset_management_page(DEFAULT_DATA_PATH)
    elif selected_page == PAGES[6]:
        render_model_performance_page(bundle)
    elif selected_page == PAGES[7]:
        render_ai_assistant_page(clean_df, bundle)


if __name__ == "__main__":
    main()
