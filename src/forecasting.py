"""Recursive multi-step future sales forecasting and CSV export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.feature_engineering import MIN_HISTORY_DAYS, build_single_forecast_row


VALID_HORIZONS: list[int] = [7, 30, 60, 90]
DEFAULT_FORECAST_DIR = Path("outputs/forecasts")


def forecast_single_product(
    model: Any,
    product: str,
    history: list[float],
    last_observed_date: pd.Timestamp,
    origin_date: pd.Timestamp,
    horizon_days: int,
    model_name: str = "Best Model",
) -> pd.DataFrame:
    """Run leak-free recursive multi-step forecasting for a single product."""
    if horizon_days <= 0:
        raise ValueError("Forecast horizon must be a positive integer.")
    if len(history) < MIN_HISTORY_DAYS:
        raise ValueError(
            f"Product '{product}' requires at least {MIN_HISTORY_DAYS} days of history."
        )

    rolling_history = [float(val) for val in history]
    start_date = pd.Timestamp(last_observed_date) + pd.Timedelta(days=1)
    rows: list[dict[str, Any]] = []

    if hasattr(model, "n_jobs"):
        try:
            model.n_jobs = 1
        except Exception:
            pass

    for offset in range(horizon_days):
        forecast_date = start_date + pd.Timedelta(days=offset)
        feature_row = build_single_forecast_row(
            forecast_date=forecast_date,
            history=rolling_history,
            origin_date=origin_date,
        )
        raw_pred = max(0.0, float(model.predict(feature_row)[0]))
        predicted_units = int(round(raw_pred))

        rows.append(
            {
                "Date": forecast_date,
                "Product": product,
                "Predicted_Units_Sold": predicted_units,
                "Predicted_Raw": round(raw_pred, 2),
                "Model_Used": model_name,
                "Day_Of_Week": forecast_date.day_name(),
                "Week_Label": f"{forecast_date.isocalendar().year}-W{int(forecast_date.isocalendar().week):02d}",
                "Month_Label": forecast_date.strftime("%Y-%m"),
            }
        )
        # Feed predicted value back into history so future lags never use unavailable actuals.
        rolling_history.append(raw_pred)

    return pd.DataFrame(rows)


def generate_forecasts(
    bundle: dict[str, Any],
    horizon_days: int = 30,
    products: list[str] | None = None,
    algorithm_override: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate daily future sales forecasts in both long and wide table formats."""
    config = bundle["config"]
    origin_date = pd.Timestamp(config["origin_date"])
    last_observed_date = pd.Timestamp(config["last_observed_date"])

    available_products = sorted(bundle["best_models"].keys())
    target_products = (
        [p for p in products if p in available_products]
        if products
        else available_products
    )
    if not target_products:
        raise ValueError("No valid trained products selected for forecasting.")

    frames: list[pd.DataFrame] = []
    for product in target_products:
        if algorithm_override and algorithm_override != "Best Model (Auto-Selected)":
            algo_map = bundle.get("all_models", {}).get(product, {})
            if algorithm_override not in algo_map:
                raise ValueError(
                    f"Algorithm '{algorithm_override}' is not trained for product '{product}'."
                )
            model = algo_map[algorithm_override]
            model_name = algorithm_override
        else:
            model = bundle["best_models"][product]
            model_name = bundle["best_algorithm_by_product"].get(product, "Best Model")

        history = bundle["product_histories"][product]
        prod_forecast = forecast_single_product(
            model=model,
            product=product,
            history=history,
            last_observed_date=last_observed_date,
            origin_date=origin_date,
            horizon_days=horizon_days,
            model_name=model_name,
        )
        frames.append(prod_forecast)

    long_df = pd.concat(frames, ignore_index=True)
    long_df = long_df.sort_values(["Date", "Product"]).reset_index(drop=True)

    wide_df = (
        long_df.pivot(index="Date", columns="Product", values="Predicted_Units_Sold")
        .reset_index()
    )
    wide_df.columns.name = None
    product_cols = [p for p in ["Bread", "Milk", "Banana", "Biscuit", "Sugar"] if p in wide_df.columns]
    other_cols = [c for c in wide_df.columns if c not in ["Date"] + product_cols]
    ordered_product_cols = product_cols + other_cols
    wide_df = wide_df[["Date"] + ordered_product_cols]
    wide_df["Total_Units"] = wide_df[ordered_product_cols].sum(axis=1)
    wide_df["Date_Str"] = pd.to_datetime(wide_df["Date"]).dt.strftime("%Y-%m-%d")

    return long_df, wide_df


def aggregate_weekly_forecast(long_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily forecasts into weekly demand by product."""
    if long_df.empty:
        return long_df.copy()
    df = long_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    weekly = (
        df.groupby(["Week_Label", "Product"], as_index=False)
        .agg(
            Week_Start=("Date", "min"),
            Days_Count=("Date", "count"),
            Predicted_Weekly_Units=("Predicted_Units_Sold", "sum"),
            Avg_Daily_Units=("Predicted_Units_Sold", "mean"),
        )
        .sort_values(["Week_Start", "Product"])
        .reset_index(drop=True)
    )
    weekly["Avg_Daily_Units"] = weekly["Avg_Daily_Units"].round(1)
    return weekly


def aggregate_monthly_forecast(long_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily forecasts into monthly demand by product."""
    if long_df.empty:
        return long_df.copy()
    df = long_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    monthly = (
        df.groupby(["Month_Label", "Product"], as_index=False)
        .agg(
            Month_Start=("Date", "min"),
            Days_Count=("Date", "count"),
            Predicted_Monthly_Units=("Predicted_Units_Sold", "sum"),
            Avg_Daily_Units=("Predicted_Units_Sold", "mean"),
        )
        .sort_values(["Month_Start", "Product"])
        .reset_index(drop=True)
    )
    monthly["Avg_Daily_Units"] = monthly["Avg_Daily_Units"].round(1)
    return monthly


def save_forecast_outputs(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    horizon_days: int,
    output_dir: str | Path = DEFAULT_FORECAST_DIR,
) -> tuple[Path, Path]:
    """Save wide and long forecast tables to CSV files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    export_wide = wide_df.drop(columns=["Date_Str"], errors="ignore").copy()
    export_wide["Date"] = pd.to_datetime(export_wide["Date"]).dt.strftime("%Y-%m-%d")

    export_long = long_df.copy()
    export_long["Date"] = pd.to_datetime(export_long["Date"]).dt.strftime("%Y-%m-%d")

    wide_path = out_dir / f"forecast_next_{horizon_days}_days_table.csv"
    long_path = out_dir / f"forecast_next_{horizon_days}_days_long.csv"

    export_wide.to_csv(wide_path, index=False)
    export_long.to_csv(long_path, index=False)
    return wide_path, long_path
