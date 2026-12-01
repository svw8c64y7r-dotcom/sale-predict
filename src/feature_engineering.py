"""Leak-free feature engineering for daily product sales forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


DATE_FEATURE_COLUMNS: list[str] = [
    "day",
    "day_of_week",
    "week",
    "month",
    "quarter",
    "year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "day_of_year",
    "trend_day",
]

LAG_FEATURE_COLUMNS: list[str] = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30",
]

FEATURE_COLUMNS: list[str] = DATE_FEATURE_COLUMNS + LAG_FEATURE_COLUMNS
MIN_HISTORY_DAYS: int = 30


def add_calendar_features(
    df: pd.DataFrame,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Add calendar and chronological trend features derived solely from Date."""
    out = df.copy()
    dates = pd.to_datetime(out["Date"])
    out["day"] = dates.dt.day.astype(int)
    out["day_of_week"] = dates.dt.dayofweek.astype(int)
    out["week"] = dates.dt.isocalendar().week.astype(int)
    out["month"] = dates.dt.month.astype(int)
    out["quarter"] = dates.dt.quarter.astype(int)
    out["year"] = dates.dt.year.astype(int)
    out["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    out["is_month_start"] = dates.dt.is_month_start.astype(int)
    out["is_month_end"] = dates.dt.is_month_end.astype(int)
    out["day_of_year"] = dates.dt.dayofyear.astype(int)
    out["trend_day"] = (dates - origin_date).dt.days.astype(int)
    return out


def build_product_features(
    product_df: pd.DataFrame,
    origin_date: pd.Timestamp,
    dropna: bool = True,
) -> pd.DataFrame:
    """Build strictly causal lag and rolling-average features for one product.

    All lag and rolling features use ``shift(1)`` or positive lags so no
    information from the target date or future dates leaks into predictors.
    """
    ordered = product_df.sort_values("Date").reset_index(drop=True).copy()
    featured = add_calendar_features(ordered, origin_date)

    sales = featured["Units_Sold"].astype(float)
    featured["lag_1"] = sales.shift(1)
    featured["lag_7"] = sales.shift(7)
    featured["lag_14"] = sales.shift(14)
    featured["lag_28"] = sales.shift(28)

    # shift(1) guarantees rolling averages only aggregate prior observed days.
    prior_sales = sales.shift(1)
    featured["rolling_mean_7"] = prior_sales.rolling(window=7, min_periods=7).mean()
    featured["rolling_mean_14"] = prior_sales.rolling(window=14, min_periods=14).mean()
    featured["rolling_mean_30"] = prior_sales.rolling(window=30, min_periods=30).mean()

    if dropna:
        featured = featured.dropna(subset=FEATURE_COLUMNS + ["Units_Sold"]).reset_index(drop=True)
    return featured


def build_all_product_features(
    df: pd.DataFrame,
    dropna: bool = True,
) -> pd.DataFrame:
    """Build engineered features independently per product without cross-product leakage."""
    if df.empty:
        return df.copy()
    origin_date = pd.to_datetime(df["Date"]).min()
    frames = [
        build_product_features(group, origin_date=origin_date, dropna=dropna)
        for _, group in df.groupby("Product", sort=True)
    ]
    return pd.concat(frames, ignore_index=True)


def build_single_forecast_row(
    forecast_date: pd.Timestamp,
    history: list[float],
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Create a single-row feature DataFrame for recursive forecasting.

    ``history`` must contain at least ``MIN_HISTORY_DAYS`` chronological values
    strictly preceding ``forecast_date``.
    """
    if len(history) < MIN_HISTORY_DAYS:
        raise ValueError(
            f"At least {MIN_HISTORY_DAYS} days of prior history are required; got {len(history)}."
        )

    row = {
        "day": int(forecast_date.day),
        "day_of_week": int(forecast_date.dayofweek),
        "week": int(forecast_date.isocalendar().week),
        "month": int(forecast_date.month),
        "quarter": int(forecast_date.quarter),
        "year": int(forecast_date.year),
        "is_weekend": int(forecast_date.dayofweek >= 5),
        "is_month_start": int(forecast_date.is_month_start),
        "is_month_end": int(forecast_date.is_month_end),
        "day_of_year": int(forecast_date.dayofyear),
        "trend_day": int((forecast_date - origin_date).days),
        "lag_1": float(history[-1]),
        "lag_7": float(history[-7]),
        "lag_14": float(history[-14]),
        "lag_28": float(history[-28]),
        "rolling_mean_7": float(np.mean(history[-7:])),
        "rolling_mean_14": float(np.mean(history[-14:])),
        "rolling_mean_30": float(np.mean(history[-30:])),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
