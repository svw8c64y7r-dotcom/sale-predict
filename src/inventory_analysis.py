"""Inventory intelligence and stock sufficiency analysis based on predicted demand."""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_demand_intelligence(
    forecast_90_long: pd.DataFrame,
    historical_df: pd.DataFrame,
    trend_window_days: int = 30,
    trend_threshold_pct: float = 2.0,
) -> dict[str, Any]:
    """Compute product demand summaries, trend directions, and 7/30/90-day stock needs."""
    if forecast_90_long.empty:
        raise ValueError("90-day forecast data is required for inventory intelligence.")

    f_df = forecast_90_long.copy()
    f_df["Date"] = pd.to_datetime(f_df["Date"])
    f_df = f_df.sort_values(["Product", "Date"]).reset_index(drop=True)

    hist_df = historical_df.copy()
    hist_df["Date"] = pd.to_datetime(hist_df["Date"])
    max_hist_date = hist_df["Date"].max()
    recent_cutoff = max_hist_date - pd.Timedelta(days=trend_window_days - 1)
    recent_hist = hist_df[hist_df["Date"] >= recent_cutoff]

    rows: list[dict[str, Any]] = []
    for product, group in f_df.groupby("Product", sort=True):
        group = group.sort_values("Date").reset_index(drop=True)
        demand_7d = int(group.head(7)["Predicted_Units_Sold"].sum())
        demand_30d = int(group.head(30)["Predicted_Units_Sold"].sum())
        demand_90d = int(group.head(90)["Predicted_Units_Sold"].sum())

        expected_daily = float(group.head(30)["Predicted_Units_Sold"].mean())
        expected_weekly = float(demand_7d)
        expected_monthly = float(demand_30d)

        prod_recent = recent_hist[recent_hist["Product"] == product]["Units_Sold"]
        recent_daily_avg = float(prod_recent.mean()) if not prod_recent.empty else expected_daily

        if recent_daily_avg > 0:
            pct_change = ((expected_daily - recent_daily_avg) / recent_daily_avg) * 100.0
        else:
            pct_change = 0.0

        if pct_change >= trend_threshold_pct:
            trend_label = "Increasing"
        elif pct_change <= -trend_threshold_pct:
            trend_label = "Decreasing"
        else:
            trend_label = "Stable"

        rows.append(
            {
                "Product": product,
                "Recent_30D_Avg_Daily": round(recent_daily_avg, 1),
                "Predicted_Daily_Demand": round(expected_daily, 1),
                "Predicted_Weekly_Demand": int(round(expected_weekly)),
                "Predicted_Monthly_Demand": int(round(expected_monthly)),
                "Est_Stock_7D": demand_7d,
                "Est_Stock_30D": demand_30d,
                "Est_Stock_90D": demand_90d,
                "Demand_Change_Pct": round(pct_change, 2),
                "Demand_Trend": trend_label,
            }
        )

    summary_df = pd.DataFrame(rows).sort_values(
        "Predicted_Monthly_Demand", ascending=False
    ).reset_index(drop=True)

    highest_row = summary_df.iloc[0]
    lowest_row = summary_df.iloc[-1]

    increasing_products = summary_df[summary_df["Demand_Trend"] == "Increasing"][
        "Product"
    ].tolist()
    decreasing_products = summary_df[summary_df["Demand_Trend"] == "Decreasing"][
        "Product"
    ].tolist()
    stable_products = summary_df[summary_df["Demand_Trend"] == "Stable"][
        "Product"
    ].tolist()

    return {
        "summary_df": summary_df,
        "highest_demand_product": str(highest_row["Product"]),
        "highest_demand_monthly": int(highest_row["Predicted_Monthly_Demand"]),
        "lowest_demand_product": str(lowest_row["Product"]),
        "lowest_demand_monthly": int(lowest_row["Predicted_Monthly_Demand"]),
        "increasing_products": increasing_products,
        "decreasing_products": decreasing_products,
        "stable_products": stable_products,
    }


def evaluate_stock_sufficiency(
    forecast_90_long: pd.DataFrame,
    current_stock: dict[str, float],
    safety_buffer_pct: float = 0.0,
) -> pd.DataFrame:
    """Compare user-entered stock against predicted daily demand to estimate coverage and gaps.

    Note: Inventory values must be supplied explicitly by the user; the model only
    provides predicted demand and never assumes real warehouse stock levels.
    """
    f_df = forecast_90_long.copy()
    f_df["Date"] = pd.to_datetime(f_df["Date"])
    f_df = f_df.sort_values(["Product", "Date"]).reset_index(drop=True)

    multiplier = 1.0 + max(0.0, float(safety_buffer_pct)) / 100.0
    rows: list[dict[str, Any]] = []

    for product, group in f_df.groupby("Product", sort=True):
        group = group.sort_values("Date").reset_index(drop=True)
        stock_qty = max(0.0, float(current_stock.get(product, 0.0)))

        daily_demand = group["Predicted_Units_Sold"].astype(float) * multiplier
        cum_demand = daily_demand.cumsum()

        req_7d = int(round(float(daily_demand.head(7).sum())))
        req_30d = int(round(float(daily_demand.head(30).sum())))
        req_90d = int(round(float(daily_demand.head(90).sum())))

        # Determine exact number of full days covered by user-entered stock.
        covered_mask = cum_demand <= stock_qty
        days_covered = int(covered_mask.sum())
        if days_covered >= len(group):
            avg_daily = float(daily_demand.mean())
            est_days_display = f">{len(group)} days"
            stockout_date = "No stockout in 90-day window"
            days_numeric = float(stock_qty / avg_daily) if avg_daily > 0 else 999.0
        else:
            est_days_display = f"{days_covered} day(s)"
            stockout_date = group.loc[days_covered, "Date"].strftime("%Y-%m-%d")
            days_numeric = float(days_covered)

        shortage_7d = max(0, int(round(req_7d - stock_qty)))
        shortage_30d = max(0, int(round(req_30d - stock_qty)))
        shortage_90d = max(0, int(round(req_90d - stock_qty)))

        if days_covered < 7:
            status = "Critical Shortage (<7d)"
        elif days_covered < 30:
            status = "Low Stock Warning (<30d)"
        elif days_covered < 90:
            status = "Adequate (30-89d)"
        else:
            status = "Healthy (90+ days)"

        rows.append(
            {
                "Product": product,
                "User_Entered_Stock": int(round(stock_qty)),
                "Predicted_Req_7D": req_7d,
                "Predicted_Req_30D": req_30d,
                "Predicted_Req_90D": req_90d,
                "Days_Covered": days_covered,
                "Coverage_Estimate": est_days_display,
                "Days_Numeric": round(days_numeric, 1),
                "Projected_Stockout_Date": stockout_date,
                "Shortage_7D": shortage_7d,
                "Shortage_30D": shortage_30d,
                "Shortage_90D": shortage_90d,
                "Status": status,
            }
        )

    return pd.DataFrame(rows).sort_values("Days_Covered", ascending=True).reset_index(drop=True)
