"""Data loading, validation, and preprocessing pipeline for daily product sales."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd


EXPECTED_PRODUCTS: list[str] = ["Bread", "Milk", "Banana", "Biscuit", "Sugar"]
REQUIRED_COLUMNS: list[str] = ["Date", "Product", "Units_Sold"]
OPTIONAL_DATE_COLUMNS: list[str] = [
    "Day_Of_Week",
    "Day_Of_Month",
    "Month",
    "Quarter",
    "Year",
    "Is_Weekend",
    "Is_Month_Start",
    "Is_Month_End",
]


@dataclass
class DataQualityReport:
    """Structured summary of dataset validation and preprocessing checks."""

    raw_rows: int
    clean_rows: int
    columns: list[str]
    date_min: str
    date_max: str
    total_days: int
    products_found: list[str]
    missing_expected_products: list[str]
    missing_values_by_col: dict[str, int]
    total_missing_values: int
    exact_duplicates: int
    product_date_duplicates: int
    invalid_dates: int
    non_numeric_units: int
    negative_units: int
    missing_products: int
    missing_dates_by_product: dict[str, int]
    total_missing_dates: int
    filled_missing_dates: int
    is_valid: bool
    validation_messages: list[str] = field(default_factory=list)
    product_stats: list[dict[str, Any]] = field(default_factory=list)


def load_sales_csv(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Load a daily sales CSV from a file path or file-like object."""
    if hasattr(source, "seek"):
        source.seek(0)
    df = pd.read_csv(source, encoding="utf-8-sig")
    df.columns = [str(col).strip() for col in df.columns]
    return df


def validate_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate that required columns exist and the dataframe is non-empty."""
    errors: list[str] = []
    if df is None or df.empty:
        errors.append("Dataset is empty.")
        return False, errors

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
    return len(errors) == 0, errors


def add_standard_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive standard calendar columns consistently from the Date column."""
    out = df.copy()
    dt = out["Date"]
    out["Day_Of_Week"] = dt.dt.day_name()
    out["Day_Of_Month"] = dt.dt.day.astype(int)
    out["Month"] = dt.dt.month.astype(int)
    out["Quarter"] = dt.dt.quarter.astype(int)
    out["Year"] = dt.dt.year.astype(int)
    out["Is_Weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    out["Is_Month_Start"] = dt.dt.is_month_start.astype(int)
    out["Is_Month_End"] = dt.dt.is_month_end.astype(int)
    return out


def preprocess_sales_data(
    raw_df: pd.DataFrame,
    expected_products: list[str] | None = None,
    fill_missing_dates: bool = True,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate, clean, deduplicate, and chronologically sort daily sales data."""
    expected = expected_products if expected_products is not None else EXPECTED_PRODUCTS
    schema_ok, schema_errors = validate_schema(raw_df)
    if not schema_ok:
        raise ValueError("; ".join(schema_errors))

    df = raw_df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    raw_rows = int(len(df))
    missing_values_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing_values = int(sum(missing_values_by_col.values()))
    exact_duplicates = int(df.duplicated().sum())

    # Parse Date and clean Product / Units_Sold before counting invalid entries.
    parsed_dates = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    df["Date"] = parsed_dates

    df["Product"] = df["Product"].astype(str).str.strip()
    df.loc[df["Product"].isin(["", "nan", "None", "NaN"]), "Product"] = np.nan
    missing_products = int(df["Product"].isna().sum())

    raw_units_na = int(df["Units_Sold"].isna().sum())
    numeric_units = pd.to_numeric(df["Units_Sold"], errors="coerce")
    non_numeric_units = int(numeric_units.isna().sum() - raw_units_na)
    negative_units = int((numeric_units < 0).sum())
    df["Units_Sold"] = numeric_units

    # Drop invalid records (missing Date, missing Product, NaN/negative Units_Sold).
    valid_mask = (
        df["Date"].notna()
        & df["Product"].notna()
        & df["Units_Sold"].notna()
        & (df["Units_Sold"] >= 0)
    )
    df = df.loc[valid_mask, ["Date", "Product", "Units_Sold"]].copy()

    if df.empty:
        raise ValueError("No valid sales records remain after preprocessing.")

    # Resolve duplicate (Product, Date) records by aggregating daily units sold.
    product_date_duplicates = int(df.duplicated(subset=["Product", "Date"]).sum())
    if product_date_duplicates > 0:
        df = (
            df.groupby(["Product", "Date"], as_index=False)["Units_Sold"]
            .sum()
        )

    df = df.sort_values(["Product", "Date"]).reset_index(drop=True)

    products_found = sorted(df["Product"].unique().tolist())
    missing_expected = [p for p in expected if p not in products_found]

    # Check continuous daily calendar coverage per product.
    missing_dates_by_product: dict[str, int] = {}
    filled_frames: list[pd.DataFrame] = []
    filled_missing_dates = 0

    for product in products_found:
        pdf = df[df["Product"] == product].sort_values("Date").copy()
        full_range = pd.date_range(pdf["Date"].min(), pdf["Date"].max(), freq="D")
        missing_count = int(len(full_range) - pdf["Date"].nunique())
        missing_dates_by_product[product] = max(0, missing_count)

        if fill_missing_dates and missing_count > 0:
            reindexed = pd.DataFrame({"Date": full_range})
            reindexed["Product"] = product
            merged = reindexed.merge(pdf[["Date", "Units_Sold"]], on="Date", how="left")
            merged["Units_Sold"] = (
                merged["Units_Sold"]
                .interpolate(method="linear")
                .ffill()
                .bfill()
                .clip(lower=0)
            )
            filled_missing_dates += missing_count
            filled_frames.append(merged)
        else:
            filled_frames.append(pdf)

    clean_df = pd.concat(filled_frames, ignore_index=True)
    clean_df = clean_df.sort_values(["Date", "Product"]).reset_index(drop=True)
    clean_df = add_standard_date_columns(clean_df)

    # Order columns cleanly to match dataset schema.
    ordered_cols = ["Date", "Product", "Units_Sold"] + OPTIONAL_DATE_COLUMNS
    clean_df = clean_df[ordered_cols]

    total_missing_dates = int(sum(missing_dates_by_product.values()))
    date_min = clean_df["Date"].min()
    date_max = clean_df["Date"].max()
    total_days = int((date_max - date_min).days + 1)

    validation_messages: list[str] = []
    if total_missing_values > 0:
        validation_messages.append(f"Found {total_missing_values} missing cell(s) in raw CSV.")
    if invalid_dates > 0:
        validation_messages.append(f"Removed {invalid_dates} row(s) with invalid dates.")
    if non_numeric_units > 0:
        validation_messages.append(f"Removed {non_numeric_units} row(s) with non-numeric sales.")
    if negative_units > 0:
        validation_messages.append(f"Removed {negative_units} row(s) with negative sales quantities.")
    if product_date_duplicates > 0:
        validation_messages.append(
            f"Aggregated {product_date_duplicates} duplicate (Product, Date) record(s)."
        )
    if missing_expected:
        validation_messages.append(
            f"Missing expected product(s): {', '.join(missing_expected)}."
        )
    if total_missing_dates > 0:
        action = "interpolated" if fill_missing_dates else "detected"
        validation_messages.append(
            f"{total_missing_dates} missing daily calendar gap(s) {action} across products."
        )
    if not validation_messages:
        validation_messages.append(
            "All validation checks passed: zero missing values, zero duplicates, "
            "no negative quantities, all 5 products present, continuous daily dates."
        )

    product_stats: list[dict[str, Any]] = []
    for product in products_found:
        sub = clean_df[clean_df["Product"] == product]
        product_stats.append(
            {
                "Product": product,
                "Records": int(len(sub)),
                "Total_Units": float(sub["Units_Sold"].sum()),
                "Mean_Daily": round(float(sub["Units_Sold"].mean()), 2),
                "Std_Dev": round(float(sub["Units_Sold"].std()), 2),
                "Min_Daily": float(sub["Units_Sold"].min()),
                "Median_Daily": float(sub["Units_Sold"].median()),
                "Max_Daily": float(sub["Units_Sold"].max()),
                "Start_Date": sub["Date"].min().date().isoformat(),
                "End_Date": sub["Date"].max().date().isoformat(),
            }
        )

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=int(len(clean_df)),
        columns=raw_df.columns.tolist(),
        date_min=date_min.date().isoformat(),
        date_max=date_max.date().isoformat(),
        total_days=total_days,
        products_found=products_found,
        missing_expected_products=missing_expected,
        missing_values_by_col=missing_values_by_col,
        total_missing_values=total_missing_values,
        exact_duplicates=exact_duplicates,
        product_date_duplicates=product_date_duplicates,
        invalid_dates=invalid_dates,
        non_numeric_units=non_numeric_units,
        negative_units=negative_units,
        missing_products=missing_products,
        missing_dates_by_product=missing_dates_by_product,
        total_missing_dates=total_missing_dates,
        filled_missing_dates=filled_missing_dates,
        is_valid=len(clean_df) > 0,
        validation_messages=validation_messages,
        product_stats=product_stats,
    )
    return clean_df, report
