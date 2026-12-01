"""Page 6: Dataset Management, Upload Validation, and Data Quality Summary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.ui_helpers import render_page_header
from src.data_preprocessing import (
    DataQualityReport,
    EXPECTED_PRODUCTS,
    REQUIRED_COLUMNS,
    load_sales_csv,
    preprocess_sales_data,
    validate_schema,
)


def render_dataset_management_page(
    default_csv_path: Path,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Allow CSV upload, schema & data quality inspection, and active dataset switching."""
    render_page_header(
        title="Dataset Management",
        subtitle=(
            "Inspect the active historical dataset or upload a new daily sales CSV with "
            "automated schema validation, missing-value auditing, and duplicate checks."
        ),
        badge="Data Validation & Quality Assurance",
    )

    st.markdown(
        f"""
        **Required CSV Columns:** `{', '.join(REQUIRED_COLUMNS)}`  
        **Optional Calendar Columns (auto-generated if omitted or standardized):** `Day_Of_Week, Day_Of_Month, Month, Quarter, Year, Is_Weekend, Is_Month_Start, Is_Month_End`  
        **Expected Default Products:** `{', '.join(EXPECTED_PRODUCTS)}`
        """
    )

    col_up, col_rst = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload New Historical Daily Sales CSV",
            type=["csv"],
            help="Upload a CSV containing at least Date, Product, and Units_Sold columns.",
            key="dataset_uploader",
        )
    with col_rst:
        st.write("")
        st.write("")
        reset_default = st.button("Reset to Default Dataset", use_container_width=True)

    if reset_default:
        raw_default = load_sales_csv(default_csv_path)
        clean_default, report_default = preprocess_sales_data(raw_default)
        st.session_state["raw_df"] = raw_default
        st.session_state["clean_df"] = clean_default
        st.session_state["quality_report"] = report_default
        st.session_state["dataset_source_name"] = default_csv_path.name
        st.session_state["needs_retrain"] = True
        st.success(f"Restored default dataset `{default_csv_path.name}`.")

    if uploaded_file is not None:
        try:
            raw_uploaded = load_sales_csv(uploaded_file)
            schema_ok, schema_errors = validate_schema(raw_uploaded)

            st.subheader("Uploaded File Validation Preview")
            st.dataframe(raw_uploaded.head(20), use_container_width=True, hide_index=True)

            if not schema_ok:
                st.error(f"Uploaded CSV failed schema validation: {'; '.join(schema_errors)}")
            else:
                fill_gaps = st.checkbox(
                    "Interpolate missing calendar dates per product (recommended for lag features)",
                    value=True,
                    key="upload_fill_gaps",
                )
                clean_uploaded, report_uploaded = preprocess_sales_data(
                    raw_uploaded, fill_missing_dates=fill_gaps
                )
                st.success(
                    f"Schema validated! `{uploaded_file.name}` yielded "
                    f"**{report_uploaded.clean_rows:,}** clean records across "
                    f"**{len(report_uploaded.products_found)}** product(s)."
                )
                if st.button("Apply Uploaded Dataset to System", type="primary"):
                    st.session_state["raw_df"] = raw_uploaded
                    st.session_state["clean_df"] = clean_uploaded
                    st.session_state["quality_report"] = report_uploaded
                    st.session_state["dataset_source_name"] = uploaded_file.name
                    st.session_state["needs_retrain"] = True
                    st.success(
                        f"Activated `{uploaded_file.name}`. Please visit **AI Model Training** "
                        "to retrain models on this new dataset."
                    )
        except Exception as exc:
            st.error(f"Failed to parse or validate uploaded CSV: {exc}")

    if st.session_state.get("needs_retrain"):
        st.warning(
            "Dataset changed since the last training run. Go to **AI Model Training** to "
            "retrain models on the active dataset."
        )

    clean_df: pd.DataFrame = st.session_state["clean_df"]
    raw_df: pd.DataFrame = st.session_state["raw_df"]
    report: DataQualityReport = st.session_state["quality_report"]
    source_name: str = st.session_state.get("dataset_source_name", default_csv_path.name)

    st.markdown("---")
    st.subheader(f"Active Dataset Quality Summary — `{source_name}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Raw Rows", f"{report.raw_rows:,}")
    m2.metric("Clean Rows", f"{report.clean_rows:,}")
    m3.metric("Missing Cells (Raw)", f"{report.total_missing_values:,}")
    m4.metric("Duplicate Records", f"{report.exact_duplicates + report.product_date_duplicates:,}")
    m5.metric("Missing Calendar Gaps", f"{report.total_missing_dates:,}")

    for msg in report.validation_messages:
        if "All validation checks passed" in msg:
            st.success(msg)
        else:
            st.info(msg)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Missing Values by Column (Raw CSV)")
        missing_tbl = pd.DataFrame(
            [
                {"Column": col, "Missing_Count": cnt}
                for col, cnt in report.missing_values_by_col.items()
            ]
        )
        st.dataframe(missing_tbl, use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("Data Integrity & Anomaly Checks")
        checks_tbl = pd.DataFrame(
            [
                {"Check": "Date Range", "Result": f"{report.date_min} to {report.date_max} ({report.total_days} days)"},
                {"Check": "Products Present", "Result": ", ".join(report.products_found)},
                {"Check": "Missing Expected Products", "Result": ", ".join(report.missing_expected_products) or "None"},
                {"Check": "Invalid Date Rows", "Result": str(report.invalid_dates)},
                {"Check": "Non-Numeric Units_Sold", "Result": str(report.non_numeric_units)},
                {"Check": "Negative Units_Sold", "Result": str(report.negative_units)},
                {"Check": "Exact Row Duplicates", "Result": str(report.exact_duplicates)},
                {"Check": "Duplicate (Product, Date) Keys", "Result": str(report.product_date_duplicates)},
                {"Check": "Interpolated Missing Dates", "Result": str(report.filled_missing_dates)},
            ]
        )
        st.dataframe(checks_tbl, use_container_width=True, hide_index=True)

    st.subheader("Per-Product Statistical Summary")
    st.dataframe(pd.DataFrame(report.product_stats), use_container_width=True, hide_index=True)

    with st.expander("Preview Cleaned Dataset (First 50 & Last 20 Rows)"):
        preview_df = clean_df.copy()
        preview_df["Date"] = pd.to_datetime(preview_df["Date"]).dt.strftime("%Y-%m-%d")
        st.write("**First 50 rows:**")
        st.dataframe(preview_df.head(50), use_container_width=True, hide_index=True)
        st.write("**Last 20 rows:**")
        st.dataframe(preview_df.tail(20), use_container_width=True, hide_index=True)

    return clean_df, report
