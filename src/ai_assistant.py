"""Natural-language AI Sales & Forecast Assistant powered by trained ML models and historical data."""

from __future__ import annotations

import calendar
import re
from typing import Any

import pandas as pd

from src.forecasting import generate_forecasts
from src.inventory_analysis import compute_demand_intelligence, evaluate_stock_sufficiency


MAX_FUTURE_HORIZON_DAYS = 730

MONTH_ALIASES: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def _extract_products(question: str, available_products: list[str]) -> list[str]:
    """Identify specific products mentioned in the prompt, or return all products."""
    q_lower = question.lower()
    matched = [
        prod
        for prod in available_products
        if re.search(rf"\b{re.escape(prod.lower())}s?\b", q_lower)
    ]
    return matched if matched else list(available_products)


def _try_parse_date(
    question: str,
    last_observed_date: pd.Timestamp,
) -> tuple[pd.Timestamp | None, tuple[pd.Timestamp, pd.Timestamp] | None, int | None]:
    """Extract an explicit date, month-year range, or relative horizon from user text."""
    q_lower = question.lower().strip()

    # 1. Explicit ISO date YYYY-MM-DD or YYYY/MM/DD
    iso_match = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", q_lower)
    if iso_match:
        try:
            dt = pd.Timestamp(
                year=int(iso_match.group(1)),
                month=int(iso_match.group(2)),
                day=int(iso_match.group(3)),
            )
            return dt, None, None
        except ValueError:
            pass

    # 2. Numeric DD-MM-YYYY or DD/MM/YYYY
    dmy_match = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b", q_lower)
    if dmy_match:
        a, b, yr = int(dmy_match.group(1)), int(dmy_match.group(2)), int(dmy_match.group(3))
        # Prefer DD/MM/YYYY if first number > 12, otherwise try DD/MM then MM/DD
        for m, d in ([(b, a), (a, b)] if a <= 12 else [(b, a)]):
            try:
                return pd.Timestamp(year=yr, month=m, day=d), None, None
            except ValueError:
                continue

    # 3. Month DD, YYYY or DD Month YYYY
    month_names = "|".join(MONTH_ALIASES.keys())
    mdy_match = re.search(
        rf"\b({month_names})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(20\d{{2}}))?\b",
        q_lower,
    )
    if mdy_match:
        m = MONTH_ALIASES[mdy_match.group(1)]
        d = int(mdy_match.group(2))
        yr = int(mdy_match.group(3)) if mdy_match.group(3) else _infer_year_for_month(m, last_observed_date)
        try:
            return pd.Timestamp(year=yr, month=m, day=d), None, None
        except ValueError:
            pass

    dmy_word_match = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_names})(?:,?\s*(20\d{{2}}))?\b",
        q_lower,
    )
    if dmy_word_match:
        d = int(dmy_word_match.group(1))
        m = MONTH_ALIASES[dmy_word_match.group(2)]
        yr = int(dmy_word_match.group(3)) if dmy_word_match.group(3) else _infer_year_for_month(m, last_observed_date)
        try:
            return pd.Timestamp(year=yr, month=m, day=d), None, None
        except ValueError:
            pass

    # 4. Month + Year range (e.g., "December 2026", "Jan 2027")
    my_match = re.search(rf"\b({month_names})\s+(20\d{{2}})\b", q_lower)
    if my_match:
        m = MONTH_ALIASES[my_match.group(1)]
        yr = int(my_match.group(2))
        last_day = calendar.monthrange(yr, m)[1]
        start = pd.Timestamp(year=yr, month=m, day=1)
        end = pd.Timestamp(year=yr, month=m, day=last_day)
        return None, (start, end), None

    # 5. Relative future keywords anchored at forecast start (last_observed_date + 1)
    forecast_day1 = last_observed_date + pd.Timedelta(days=1)
    if "day after tomorrow" in q_lower:
        return forecast_day1 + pd.Timedelta(days=1), None, None
    if "tomorrow" in q_lower or "first forecast day" in q_lower or "day 1" in q_lower:
        return forecast_day1, None, None

    in_days = re.search(r"\b(?:in|after)\s+(\d{1,3})\s+days?\b", q_lower)
    if in_days:
        offset = max(1, int(in_days.group(1)))
        return last_observed_date + pd.Timedelta(days=offset), None, None

    next_span = re.search(r"\b(?:next|coming|for)\s+(\d{1,3})\s+(days?|weeks?|months?)\b", q_lower)
    if next_span:
        qty = max(1, int(next_span.group(1)))
        unit = next_span.group(2)
        if unit.startswith("week"):
            return None, None, qty * 7
        if unit.startswith("month"):
            return None, None, qty * 30
        return None, None, qty

    if "next week" in q_lower:
        return None, None, 7
    if "next month" in q_lower:
        return None, None, 30
    if "next quarter" in q_lower:
        return None, None, 90

    return None, None, None


def _infer_year_for_month(month: int, last_observed_date: pd.Timestamp) -> int:
    """Pick the upcoming forecast year when the user omits the year."""
    if month > last_observed_date.month:
        return int(last_observed_date.year)
    return int(last_observed_date.year) + 1


def _build_product_lookup(
    clean_df: pd.DataFrame,
    bundle: dict[str, Any],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    """Compute recent 30D averages, same-weekday averages, and winning model metrics."""
    max_date = clean_df["Date"].max()
    recent_cutoff = max_date - pd.Timedelta(days=29)
    recent_df = clean_df[clean_df["Date"] >= recent_cutoff]

    hist_stats: dict[str, dict[str, float]] = {}
    for prod, grp in clean_df.groupby("Product"):
        r30 = recent_df[recent_df["Product"] == prod]["Units_Sold"]
        hist_stats[prod] = {
            "overall_avg": round(float(grp["Units_Sold"].mean()), 1),
            "recent_30d_avg": round(float(r30.mean()), 1) if not r30.empty else round(float(grp["Units_Sold"].mean()), 1),
        }

    metrics_df: pd.DataFrame = bundle["metrics_df"]
    best_metrics: dict[str, dict[str, Any]] = {}
    for _, row in metrics_df[metrics_df["Is_Best"]].iterrows():
        best_metrics[str(row["Product"])] = {
            "algorithm": str(row["Algorithm"]),
            "mae": round(float(row["MAE"]), 2),
            "rmse": round(float(row["RMSE"]), 2),
            "r2": round(float(row["R2"]), 4),
        }
    return hist_stats, best_metrics


def answer_sales_question(
    question: str,
    clean_df: pd.DataFrame,
    bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    """Answer natural-language questions about future forecasts, historical dates, models, or inventory."""
    q = (question or "").strip()
    if not q:
        raise ValueError("Please enter a question about product sales, a future date, or inventory.")

    available_products = sorted(clean_df["Product"].unique().tolist())
    selected_products = _extract_products(q, available_products)
    min_hist_date = pd.Timestamp(clean_df["Date"].min())
    max_hist_date = pd.Timestamp(clean_df["Date"].max())

    if bundle is None:
        return {
            "intent": "no_model",
            "answer": (
                "No trained model bundle is currently loaded. Please train the ML models first "
                "on the **AI Model Training** page so I can generate future predictions."
            ),
            "table": [],
            "chart_series": [],
            "products": selected_products,
        }

    last_obs_date = pd.Timestamp(bundle["config"]["last_observed_date"])
    hist_stats, best_metrics = _build_product_lookup(clean_df, bundle)

    q_lower = q.lower()
    target_date, date_range, rel_horizon = _try_parse_date(q, last_obs_date)

    # Check if user mentions stock numbers or asks about inventory/shortages
    asks_inventory = any(
        kw in q_lower
        for kw in ["inventory", "stock", "shortage", "warehouse", "cover", "reorder", "last", "enough"]
    )
    asks_metrics = any(
        kw in q_lower
        for kw in ["model", "accuracy", "rmse", "mae", "r2", "r²", "xgboost", "random forest", "best algorithm", "metric", "perform"]
    )

    # Case 1: Specific date asked (either historical or future)
    if target_date is not None:
        if target_date <= max_hist_date and target_date >= min_hist_date:
            day_df = clean_df[
                (clean_df["Date"] == target_date) & (clean_df["Product"].isin(selected_products))
            ].sort_values("Product")
            rows = []
            for _, r in day_df.iterrows():
                prod = str(r["Product"])
                units = int(r["Units_Sold"])
                avg30 = hist_stats[prod]["recent_30d_avg"]
                rows.append(
                    {
                        "Date": target_date.strftime("%Y-%m-%d"),
                        "Day": target_date.day_name(),
                        "Product": prod,
                        "Actual_Units_Sold": units,
                        "Recent_30D_Daily_Avg": avg30,
                        "Overall_Historical_Avg": hist_stats[prod]["overall_avg"],
                        "Source": "Historical Dataset (Synthetic)",
                    }
                )
            total_units = sum(r["Actual_Units_Sold"] for r in rows)
            lines = [
                f"Here are the recorded historical sales for **{target_date.strftime('%Y-%m-%d')} ({target_date.day_name()})**:",
                f"- **Combined Sales ({len(rows)} products):** **{total_units:,} units**",
            ]
            for r in rows:
                lines.append(
                    f"- **{r['Product']}:** **{r['Actual_Units_Sold']:,} units** "
                    f"(Overall historical avg: {r['Overall_Historical_Avg']} units/day)"
                )
            return {
                "intent": "historical_date",
                "target_date": target_date.strftime("%Y-%m-%d"),
                "answer": "\n".join(lines),
                "table": rows,
                "chart_series": [
                    {"label": r["Product"], "value": r["Actual_Units_Sold"], "kind": "Actual"}
                    for r in rows
                ],
                "products": selected_products,
            }

        if target_date < min_hist_date:
            return {
                "intent": "out_of_range",
                "answer": (
                    f"Requested date **{target_date.strftime('%Y-%m-%d')}** precedes the dataset start "
                    f"(`{min_hist_date.strftime('%Y-%m-%d')}`). Please choose a date between "
                    f"`{min_hist_date.strftime('%Y-%m-%d')}` and `{(last_obs_date + pd.Timedelta(days=MAX_FUTURE_HORIZON_DAYS)).strftime('%Y-%m-%d')}`."
                ),
                "table": [],
                "chart_series": [],
                "products": selected_products,
            }

        # Future date prediction via leak-free recursive multi-step forecasting
        days_ahead = int((target_date - last_obs_date).days)
        if days_ahead > MAX_FUTURE_HORIZON_DAYS:
            return {
                "intent": "horizon_too_far",
                "answer": (
                    f"**{target_date.strftime('%Y-%m-%d')}** is **{days_ahead} days** past the last historical date "
                    f"(`{last_obs_date.strftime('%Y-%m-%d')}`). Recursive multi-step forecasting is capped at "
                    f"**{MAX_FUTURE_HORIZON_DAYS} days (2 years)** to prevent excessive error compounding."
                ),
                "table": [],
                "chart_series": [],
                "products": selected_products,
            }

        long_df, _ = generate_forecasts(
            bundle=bundle,
            horizon_days=days_ahead,
            products=selected_products,
        )
        day_fc = long_df[long_df["Date"] == target_date].sort_values("Product")
        target_weekday = target_date.day_name()

        rows = []
        for _, r in day_fc.iterrows():
            prod = str(r["Product"])
            pred_units = int(r["Predicted_Units_Sold"])
            same_dow_mask = (clean_df["Product"] == prod) & (clean_df["Date"].dt.day_name() == target_weekday)
            same_dow_avg = round(float(clean_df.loc[same_dow_mask, "Units_Sold"].mean()), 1)
            recent_avg = hist_stats[prod]["recent_30d_avg"]
            delta_pct = round(((pred_units - recent_avg) / recent_avg) * 100.0, 1) if recent_avg > 0 else 0.0
            bm = best_metrics.get(prod, {"algorithm": r["Model_Used"], "mae": None, "rmse": None, "r2": None})
            rows.append(
                {
                    "Date": target_date.strftime("%Y-%m-%d"),
                    "Day_Of_Week": target_weekday,
                    "Product": prod,
                    "Predicted_Units": pred_units,
                    "Recent_30D_Avg": recent_avg,
                    "Historical_Same_Weekday_Avg": same_dow_avg,
                    "Vs_Recent_30D_Pct": delta_pct,
                    "Model_Used": bm["algorithm"],
                    "Holdout_MAE": bm["mae"],
                    "Holdout_RMSE": bm["rmse"],
                }
            )

        rows_sorted = sorted(rows, key=lambda x: x["Predicted_Units"], reverse=True)
        total_pred = sum(r["Predicted_Units"] for r in rows_sorted)
        top_p = rows_sorted[0]
        low_p = rows_sorted[-1]

        lines = [
            f"### AI Forecast for **{target_date.strftime('%Y-%m-%d')} ({target_weekday})**",
            f"Generated via **recursive multi-step forecasting** (`{days_ahead}` day(s) ahead from `{last_obs_date.strftime('%Y-%m-%d')}` without using future actuals):",
            f"- **Total Predicted Demand ({len(rows_sorted)} products):** **{total_pred:,} units**",
            f"- **Highest Demand:** **{top_p['Product']}** (`{top_p['Predicted_Units']:,}` units) • **Lowest:** **{low_p['Product']}** (`{low_p['Predicted_Units']:,}` units)",
            "",
            "**Product-by-Product Breakdown:**",
        ]
        for r in rows_sorted:
            sign = "+" if r["Vs_Recent_30D_Pct"] >= 0 else ""
            lines.append(
                f"- **{r['Product']}:** **{r['Predicted_Units']:,} units** "
                f"({sign}{r['Vs_Recent_30D_Pct']}% vs recent 30D avg `{r['Recent_30D_Avg']}`, "
                f"historical {target_weekday} avg `{r['Historical_Same_Weekday_Avg']}`, "
                f"Model: `{r['Model_Used']}`, Holdout RMSE `{r['Holdout_RMSE']}`)"
            )
        if days_ahead > 90:
            lines.append(
                "\n*Note: Forecasts beyond 90 days compound recursive uncertainty and should be treated as directional estimates.*"
            )

        return {
            "intent": "future_date",
            "target_date": target_date.strftime("%Y-%m-%d"),
            "days_ahead": days_ahead,
            "answer": "\n".join(lines),
            "table": rows_sorted,
            "chart_series": [
                {"label": r["Product"], "value": r["Predicted_Units"], "kind": "Predicted"}
                for r in rows_sorted
            ],
            "products": selected_products,
        }

    # Case 2: Month-Year range asked (e.g., "December 2026" or "Jan 2027")
    if date_range is not None:
        start_dt, end_dt = date_range
        if end_dt <= max_hist_date:
            sub = clean_df[
                (clean_df["Date"] >= start_dt)
                & (clean_df["Date"] <= end_dt)
                & (clean_df["Product"].isin(selected_products))
            ]
            agg = (
                sub.groupby("Product", as_index=False)
                .agg(Days=("Date", "count"), Total_Units=("Units_Sold", "sum"), Avg_Daily=("Units_Sold", "mean"))
                .sort_values("Total_Units", ascending=False)
            )
            agg["Avg_Daily"] = agg["Avg_Daily"].round(1)
            rows = agg.to_dict(orient="records")
            lines = [
                f"### Historical Sales Summary for **{start_dt.strftime('%B %Y')}**",
                *(f"- **{r['Product']}:** **{int(r['Total_Units']):,} units** (`{r['Avg_Daily']}` units/day across {r['Days']} days)" for r in rows),
            ]
            return {
                "intent": "historical_range",
                "answer": "\n".join(lines),
                "table": rows,
                "chart_series": [{"label": r["Product"], "value": int(r["Total_Units"]), "kind": "Actual"} for r in rows],
                "products": selected_products,
            }

        horizon_needed = int((end_dt - last_obs_date).days)
        if horizon_needed > MAX_FUTURE_HORIZON_DAYS:
            return {
                "intent": "horizon_too_far",
                "answer": f"Requested window ends **{horizon_needed} days** ahead, exceeding the {MAX_FUTURE_HORIZON_DAYS}-day maximum.",
                "table": [],
                "chart_series": [],
                "products": selected_products,
            }
        long_df, _ = generate_forecasts(bundle=bundle, horizon_days=horizon_needed, products=selected_products)
        sub_fc = long_df[(long_df["Date"] >= start_dt) & (long_df["Date"] <= end_dt)]
        agg = (
            sub_fc.groupby("Product", as_index=False)
            .agg(
                Days=("Date", "count"),
                Predicted_Total=("Predicted_Units_Sold", "sum"),
                Avg_Daily=("Predicted_Units_Sold", "mean"),
            )
            .sort_values("Predicted_Total", ascending=False)
        )
        agg["Avg_Daily"] = agg["Avg_Daily"].round(1)
        rows = agg.to_dict(orient="records")
        total_all = int(sum(r["Predicted_Total"] for r in rows))
        lines = [
            f"### AI Predicted Demand for **{start_dt.strftime('%B %Y')}** (`{start_dt.strftime('%Y-%m-%d')}` to `{end_dt.strftime('%Y-%m-%d')}`)",
            f"- **Total Predicted Demand:** **{total_all:,} units**",
            *(
                f"- **{r['Product']}:** **{int(r['Predicted_Total']):,} units** (`{r['Avg_Daily']}` units/day, Model: `{best_metrics[r['Product']]['algorithm']}`)"
                for r in rows
            ),
        ]
        return {
            "intent": "future_range",
            "answer": "\n".join(lines),
            "table": rows,
            "chart_series": [{"label": r["Product"], "value": int(r["Predicted_Total"]), "kind": "Predicted"} for r in rows],
            "products": selected_products,
        }

    # Case 3: Model performance / accuracy inquiry
    if asks_metrics and rel_horizon is None:
        rows = []
        for prod in selected_products:
            bm = best_metrics.get(prod, {})
            rows.append({"Product": prod, **bm})
        lines = [
            "### Best-Performing ML Models (90-Day Recursive Holdout Evaluation)",
            *(
                f"- **{r['Product']}:** **{r['algorithm']}** — MAE `{r['mae']}`, RMSE `{r['rmse']}`, R² `{r['r2']}`"
                for r in rows
            ),
        ]
        return {
            "intent": "model_metrics",
            "answer": "\n".join(lines),
            "table": rows,
            "chart_series": [{"label": r["Product"], "value": r["rmse"], "kind": "Holdout RMSE"} for r in rows],
            "products": selected_products,
        }

    # Case 4: Inventory / demand trends inquiry or default next-N-days forecast
    horizon = min(MAX_FUTURE_HORIZON_DAYS, rel_horizon if rel_horizon is not None else 30)
    if asks_inventory and rel_horizon is None:
        long90, _ = generate_forecasts(bundle=bundle, horizon_days=90, products=available_products)
        intel = compute_demand_intelligence(long90, clean_df)
        summary_df = intel["summary_df"]
        filtered_summary = summary_df[summary_df["Product"].isin(selected_products)]
        rows = filtered_summary.to_dict(orient="records")

        # Check if user included explicit stock qty in question like "500 Bread" or "stock 1000"
        stock_matches = re.findall(r"(\d{2,6})\s*(?:units?\s*(?:of\s*)?)?([a-zA-Z]+)", q_lower)
        user_stock = {p: 0.0 for p in available_products}
        has_user_stock = False
        for qty_str, word in stock_matches:
            for p in available_products:
                if word.startswith(p.lower()):
                    user_stock[p] = float(qty_str)
                    has_user_stock = True

        lines = [
            "### AI Demand & Inventory Intelligence (Next 90 Days)",
            f"- **Highest Demanding:** **{intel['highest_demand_product']}** (`{intel['highest_demand_monthly']:,}` units / 30D) • **Lowest:** **{intel['lowest_demand_product']}** (`{intel['lowest_demand_monthly']:,}` units / 30D)",
            f"- **Increasing Trend:** {', '.join(intel['increasing_products']) or 'None'} • **Decreasing Trend:** {', '.join(intel['decreasing_products']) or 'None'}",
        ]
        for r in rows:
            lines.append(
                f"- **{r['Product']}:** `{r['Predicted_Daily_Demand']}`/day • 7D: `{r['Est_Stock_7D']:,}` • 30D: `{r['Est_Stock_30D']:,}` • 90D: `{r['Est_Stock_90D']:,}` ({r['Demand_Trend']} {r['Demand_Change_Pct']}%)"
            )
        if has_user_stock:
            suff_df = evaluate_stock_sufficiency(long90, user_stock)
            entered_rows = suff_df[suff_df["User_Entered_Stock"] > 0].to_dict(orient="records")
            if entered_rows:
                lines.append("\n**Stock Coverage for Your Entered Quantities:**")
                for sr in entered_rows:
                    lines.append(
                        f"- **{sr['Product']}** (`{sr['User_Entered_Stock']:,}` units entered): Covers **{sr['Coverage_Estimate']}** — `{sr['Status']}` (30D shortfall: `{sr['Shortage_30D']:,}`)"
                    )
        else:
            lines.append("\n*Note: Enter your current warehouse stock on the Inventory Insights page (or include quantities like `1000 Milk`) to calculate exact days of cover.*")

        return {
            "intent": "inventory_insights",
            "answer": "\n".join(lines),
            "table": rows,
            "chart_series": [{"label": r["Product"], "value": r["Predicted_Monthly_Demand"], "kind": "30D Demand"} for r in rows],
            "products": selected_products,
        }

    # General multi-day forecast (e.g., "next 7 days", "next 14 days", or fallback query)
    long_df, _ = generate_forecasts(bundle=bundle, horizon_days=horizon, products=selected_products)
    agg = (
        long_df.groupby("Product", as_index=False)
        .agg(
            Predicted_Total=("Predicted_Units_Sold", "sum"),
            Predicted_Daily_Avg=("Predicted_Units_Sold", "mean"),
            Min_Day=("Predicted_Units_Sold", "min"),
            Max_Day=("Predicted_Units_Sold", "max"),
        )
        .sort_values("Predicted_Total", ascending=False)
    )
    agg["Predicted_Daily_Avg"] = agg["Predicted_Daily_Avg"].round(1)
    rows = []
    for _, r in agg.iterrows():
        prod = str(r["Product"])
        bm = best_metrics.get(prod, {"algorithm": "Best Model", "rmse": None})
        rows.append(
            {
                "Product": prod,
                "Predicted_Total": int(r["Predicted_Total"]),
                "Predicted_Daily_Avg": float(r["Predicted_Daily_Avg"]),
                "Min_Day": int(r["Min_Day"]),
                "Max_Day": int(r["Max_Day"]),
                "Model_Used": bm["algorithm"],
                "Holdout_RMSE": bm["rmse"],
            }
        )

    start_s = long_df["Date"].min().strftime("%Y-%m-%d")
    end_s = long_df["Date"].max().strftime("%Y-%m-%d")
    total_units = sum(r["Predicted_Total"] for r in rows)
    lines = [
        f"### AI Multi-Day Forecast: Next **{horizon} Days** (`{start_s}` to `{end_s}`)",
        f"- **Combined Predicted Demand:** **{total_units:,} units** (`{round(total_units / horizon, 1)}` units/day)",
        *(
            f"- **{r['Product']}:** **{r['Predicted_Total']:,} units** (`{r['Predicted_Daily_Avg']}`/day, range `{r['Min_Day']}–{r['Max_Day']}`, Model: `{r['Model_Used']}`)"
            for r in rows
        ),
        "\n*Tip: You can also ask about **any exact future date**, such as `2026-12-25` or `January 15, 2027`, to see each product's daily forecast.*",
    ]
    return {
        "intent": "future_horizon",
        "horizon_days": horizon,
        "answer": "\n".join(lines),
        "table": rows,
        "chart_series": [{"label": r["Product"], "value": r["Predicted_Total"], "kind": f"Next {horizon}D"} for r in rows],
        "products": selected_products,
    }
