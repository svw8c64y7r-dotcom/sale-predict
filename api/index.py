"""FastAPI backend for Vercel serverless deployment of the Sales Forecasting System."""

from __future__ import annotations

import io
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ai_assistant import answer_sales_question
from src.data_preprocessing import DataQualityReport, load_sales_csv, preprocess_sales_data
from src.forecasting import (
    VALID_HORIZONS,
    aggregate_monthly_forecast,
    aggregate_weekly_forecast,
    generate_forecasts,
)
from src.inventory_analysis import compute_demand_intelligence, evaluate_stock_sufficiency
from src.model_evaluation import METRIC_EXPLANATIONS, build_best_model_summary
from src.model_training import (
    DEFAULT_BUNDLE_PATH,
    load_model_bundle,
    train_and_evaluate_models,
)

DEFAULT_DATA_PATH = BASE_DIR / "data" / "daily_product_sales_2021-01-01_to_2026-11-30.csv"
DEFAULT_MODEL_PATH = BASE_DIR / DEFAULT_BUNDLE_PATH
STATE_DIR = Path(os.environ.get("SALES_STATE_DIR", Path(tempfile.gettempdir()) / "sales_forecast_state"))
RUNTIME_UPLOAD_PATH = STATE_DIR / "uploaded_sales.csv"
RUNTIME_BUNDLE_PATH = STATE_DIR / "sales_forecasting_bundle.joblib"
RUNTIME_METRICS_PATH = STATE_DIR / "model_evaluation_metrics.csv"

app = FastAPI(
    title="AI Product Sales Prediction & Forecasting API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=500)

_STATE: dict[str, Any] = {
    "clean_df": None,
    "raw_df": None,
    "quality_report": None,
    "dataset_source_name": DEFAULT_DATA_PATH.name,
    "bundle": None,
    "needs_retrain": False,
}
_RESPONSE_CACHE: dict[tuple[Any, ...], Any] = {}


class InventoryRequest(BaseModel):
    current_stock: dict[str, float] = Field(default_factory=dict)
    safety_buffer_pct: float = 0.0


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame into JSON-safe Python records without NaN/Timestamp errors."""
    if df is None or df.empty:
        return []
    clean = df.copy()
    for col in clean.columns:
        if pd.api.types.is_datetime64_any_dtype(clean[col]):
            clean[col] = clean[col].dt.strftime("%Y-%m-%d")
    clean = clean.replace({np.nan: None, np.inf: None, -np.inf: None})
    records: list[dict[str, Any]] = []
    for row in clean.to_dict(orient="records"):
        fixed: dict[str, Any] = {}
        for k, v in row.items():
            if hasattr(v, "item"):
                v = v.item()
            if isinstance(v, float) and np.isnan(v):
                v = None
            fixed[str(k)] = v
        records.append(fixed)
    return records


def _ensure_loaded() -> None:
    """Lazily load active dataset and persisted model bundle."""
    if _STATE["clean_df"] is None:
        if RUNTIME_UPLOAD_PATH.exists():
            raw_df = load_sales_csv(RUNTIME_UPLOAD_PATH)
            source_name = "Uploaded CSV (Session)"
        else:
            raw_df = load_sales_csv(DEFAULT_DATA_PATH)
            source_name = DEFAULT_DATA_PATH.name
        clean_df, report = preprocess_sales_data(raw_df)
        _STATE["raw_df"] = raw_df
        _STATE["clean_df"] = clean_df
        _STATE["quality_report"] = report
        _STATE["dataset_source_name"] = source_name

    if _STATE["bundle"] is None:
        loaded_bundle = None
        for candidate in (RUNTIME_BUNDLE_PATH, DEFAULT_MODEL_PATH):
            if candidate.exists():
                try:
                    loaded_bundle = load_model_bundle(candidate)
                    break
                except Exception:
                    loaded_bundle = None
        if loaded_bundle is None and _STATE["clean_df"] is not None:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            loaded_bundle = train_and_evaluate_models(
                clean_df=_STATE["clean_df"],
                bundle_path=RUNTIME_BUNDLE_PATH,
                metrics_path=RUNTIME_METRICS_PATH,
            )
        _STATE["bundle"] = loaded_bundle


@app.get("/")
def serve_home() -> FileResponse:
    """Serve frontend HTML when run directly via FastAPI/Uvicorn."""
    index_path = BASE_DIR / "public" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service status, active dataset metadata, and loaded model count."""
    _ensure_loaded()
    clean_df: pd.DataFrame = _STATE["clean_df"]
    bundle = _STATE["bundle"]
    return {
        "status": "ok",
        "dataset_source_name": _STATE["dataset_source_name"],
        "total_records": int(len(clean_df)),
        "products": sorted(clean_df["Product"].unique().tolist()),
        "date_min": clean_df["Date"].min().strftime("%Y-%m-%d"),
        "date_max": clean_df["Date"].max().strftime("%Y-%m-%d"),
        "model_loaded": bundle is not None,
        "trained_products": sorted(bundle["best_models"].keys()) if bundle else [],
        "needs_retrain": bool(_STATE["needs_retrain"]),
        "is_synthetic_data": _STATE["dataset_source_name"] == DEFAULT_DATA_PATH.name,
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return KPI metrics and chart series for the Overview Dashboard page."""
    _ensure_loaded()
    bundle = _STATE["bundle"]
    trained_at = bundle["config"].get("trained_at_utc", "") if bundle else "none"
    cache_key = ("overview", _STATE["dataset_source_name"], len(_STATE["clean_df"]), trained_at)
    if cache_key in _RESPONSE_CACHE:
        return _RESPONSE_CACHE[cache_key]

    df: pd.DataFrame = _STATE["clean_df"]

    daily_total = (
        df.groupby("Date", as_index=False)["Units_Sold"]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )
    daily_total["MA_30"] = daily_total["Units_Sold"].rolling(30, min_periods=1).mean().round(1)

    product_totals = (
        df.groupby("Product", as_index=False)
        .agg(
            Total_Units=("Units_Sold", "sum"),
            Avg_Daily=("Units_Sold", "mean"),
        )
        .sort_values("Total_Units", ascending=False)
        .reset_index(drop=True)
    )
    product_totals["Avg_Daily"] = product_totals["Avg_Daily"].round(1)

    total_sales = int(df["Units_Sold"].sum())
    total_products = int(df["Product"].nunique())
    total_records = int(len(df))
    daily_avg = round(float(daily_total["Units_Sold"].mean()), 1)

    highest_row = product_totals.iloc[0]
    lowest_row = product_totals.iloc[-1]

    recent_30 = float(daily_total.tail(30)["Units_Sold"].mean())
    prev_30_df = daily_total.iloc[-60:-30]
    prev_30 = float(prev_30_df["Units_Sold"].mean()) if not prev_30_df.empty else recent_30
    recent_delta_pct = round(((recent_30 - prev_30) / prev_30) * 100.0, 2) if prev_30 > 0 else 0.0

    cutoff_90 = df["Date"].max() - pd.Timedelta(days=89)
    recent_90_df = df[df["Date"] >= cutoff_90].sort_values(["Date", "Product"])

    payload = {
        "kpis": {
            "total_sales": total_sales,
            "total_products": total_products,
            "total_records": total_records,
            "daily_avg": daily_avg,
            "per_product_daily_avg": round(daily_avg / max(1, total_products), 1),
            "highest_product": str(highest_row["Product"]),
            "highest_total": int(highest_row["Total_Units"]),
            "lowest_product": str(lowest_row["Product"]),
            "lowest_total": int(lowest_row["Total_Units"]),
            "recent_30_avg": round(recent_30, 1),
            "recent_delta_pct": recent_delta_pct,
            "model_count": len(bundle["best_models"]) if bundle else 0,
        },
        "daily_total": _df_to_records(daily_total),
        "product_totals": _df_to_records(product_totals),
        "recent_90_series": _df_to_records(recent_90_df[["Date", "Product", "Units_Sold"]]),
    }
    _RESPONSE_CACHE[cache_key] = payload
    return payload


@app.get("/api/historical")
def get_historical(
    products: str = Query(default=""),
    start_date: str = Query(default=""),
    end_date: str = Query(default=""),
    granularity: str = Query(default="Daily"),
) -> dict[str, Any]:
    """Return filtered historical sales by daily, weekly, or monthly granularity."""
    _ensure_loaded()
    df: pd.DataFrame = _STATE["clean_df"].copy()

    all_products = sorted(df["Product"].unique().tolist())
    selected_products = [p.strip() for p in products.split(",") if p.strip() in all_products]
    if not selected_products:
        selected_products = all_products

    min_d = df["Date"].min().strftime("%Y-%m-%d")
    max_d = df["Date"].max().strftime("%Y-%m-%d")
    s_date = pd.to_datetime(start_date or min_d)
    e_date = pd.to_datetime(end_date or max_d)

    filtered = df[
        (df["Product"].isin(selected_products))
        & (df["Date"] >= s_date)
        & (df["Date"] <= e_date)
    ].sort_values(["Date", "Product"])

    if filtered.empty:
        return {
            "all_products": all_products,
            "date_min": min_d,
            "date_max": max_d,
            "series": [],
            "weekday_avg": [],
            "yearly_summary": [],
            "product_stats": [],
        }

    if granularity == "Weekly":
        grouped = (
            filtered.assign(Period=filtered["Date"].dt.to_period("W").dt.start_time)
            .groupby(["Period", "Product"], as_index=False)["Units_Sold"]
            .sum()
            .rename(columns={"Period": "Date"})
        )
    elif granularity == "Monthly":
        grouped = (
            filtered.assign(Period=filtered["Date"].dt.to_period("M").dt.start_time)
            .groupby(["Period", "Product"], as_index=False)["Units_Sold"]
            .sum()
            .rename(columns={"Period": "Date"})
        )
    else:
        grouped = filtered[["Date", "Product", "Units_Sold"]].copy()

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = (
        filtered.assign(Day_Name=filtered["Date"].dt.day_name())
        .groupby(["Day_Name", "Product"], as_index=False)["Units_Sold"]
        .mean()
    )
    dow["Units_Sold"] = dow["Units_Sold"].round(1)
    dow["Day_Order"] = dow["Day_Name"].map({d: i for i, d in enumerate(weekday_order)})
    dow = dow.sort_values(["Day_Order", "Product"]).drop(columns=["Day_Order"])

    yearly = (
        filtered.assign(Year=filtered["Date"].dt.year)
        .groupby(["Year", "Product"], as_index=False)["Units_Sold"]
        .sum()
        .sort_values(["Year", "Product"])
    )

    stats = (
        filtered.groupby("Product", as_index=False)
        .agg(
            Days=("Date", "count"),
            Total_Units=("Units_Sold", "sum"),
            Mean_Daily=("Units_Sold", "mean"),
            Median_Daily=("Units_Sold", "median"),
            Min_Daily=("Units_Sold", "min"),
            Max_Daily=("Units_Sold", "max"),
        )
        .sort_values("Total_Units", ascending=False)
    )
    stats["Mean_Daily"] = stats["Mean_Daily"].round(1)
    stats["Median_Daily"] = stats["Median_Daily"].round(1)

    return {
        "all_products": all_products,
        "date_min": min_d,
        "date_max": max_d,
        "series": _df_to_records(grouped),
        "weekday_avg": _df_to_records(dow),
        "yearly_summary": _df_to_records(yearly),
        "product_stats": _df_to_records(stats),
    }


@app.get("/api/models")
def get_models(product: str = Query(default="")) -> dict[str, Any]:
    """Return model comparison metrics, best models per product, and holdout test series."""
    _ensure_loaded()
    bundle = _STATE["bundle"]
    if bundle is None:
        return {
            "loaded": False,
            "metrics": [],
            "best_summary": [],
            "best_algorithm_by_product": {},
            "config": {},
            "metric_explanations": METRIC_EXPLANATIONS,
            "test_predictions": [],
        }

    metrics_df: pd.DataFrame = bundle["metrics_df"]
    best_summary_df = build_best_model_summary(metrics_df)
    test_df: pd.DataFrame = bundle.get("test_predictions_df", pd.DataFrame())
    products = sorted(bundle["best_models"].keys())
    selected_product = product if product in products else (products[0] if products else "")

    prod_test = (
        test_df[test_df["Product"] == selected_product].sort_values(["Date", "Algorithm"])
        if not test_df.empty and selected_product
        else pd.DataFrame()
    )

    return {
        "loaded": True,
        "selected_product": selected_product,
        "products": products,
        "metrics": _df_to_records(metrics_df),
        "best_summary": _df_to_records(best_summary_df),
        "best_algorithm_by_product": bundle["best_algorithm_by_product"],
        "config": bundle["config"],
        "metric_explanations": METRIC_EXPLANATIONS,
        "test_predictions": _df_to_records(prod_test),
    }


@app.post("/api/train")
def train_models() -> dict[str, Any]:
    """Chronologically train, evaluate, and save models on the active dataset."""
    _ensure_loaded()
    clean_df: pd.DataFrame = _STATE["clean_df"]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        bundle = train_and_evaluate_models(
            clean_df=clean_df,
            bundle_path=RUNTIME_BUNDLE_PATH,
            metrics_path=RUNTIME_METRICS_PATH,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Training failed: {exc}") from exc

    _STATE["bundle"] = bundle
    _STATE["needs_retrain"] = False
    _RESPONSE_CACHE.clear()
    best_summary_df = build_best_model_summary(bundle["metrics_df"])
    return {
        "status": "trained",
        "config": bundle["config"],
        "best_algorithm_by_product": bundle["best_algorithm_by_product"],
        "best_summary": _df_to_records(best_summary_df),
        "metrics": _df_to_records(bundle["metrics_df"]),
    }


@app.get("/api/forecast")
def get_forecast(
    horizon: int = Query(default=30),
    products: str = Query(default=""),
    algorithm: str = Query(default="Best Model (Auto-Selected)"),
) -> dict[str, Any]:
    """Generate recursive future sales forecasts and return daily/weekly/monthly tables."""
    _ensure_loaded()
    bundle = _STATE["bundle"]
    if bundle is None:
        raise HTTPException(status_code=400, detail="No trained model bundle loaded. Train models first.")

    if horizon not in VALID_HORIZONS:
        raise HTTPException(status_code=400, detail=f"Horizon must be one of {VALID_HORIZONS}.")

    available = sorted(bundle["best_models"].keys())
    selected = [p.strip() for p in products.split(",") if p.strip() in available]
    if not selected:
        selected = available

    cache_key = (
        "forecast",
        bundle["config"].get("trained_at_utc", ""),
        horizon,
        tuple(selected),
        algorithm,
    )
    if cache_key in _RESPONSE_CACHE:
        return _RESPONSE_CACHE[cache_key]

    long_df, wide_df = generate_forecasts(
        bundle=bundle,
        horizon_days=horizon,
        products=selected,
        algorithm_override=algorithm,
    )
    weekly_df = aggregate_weekly_forecast(long_df)
    monthly_df = aggregate_monthly_forecast(long_df)

    hist_df: pd.DataFrame = _STATE["clean_df"]
    cutoff = hist_df["Date"].max() - pd.Timedelta(days=59)
    recent_hist = (
        hist_df[(hist_df["Date"] >= cutoff) & (hist_df["Product"].isin(selected))]
        .sort_values(["Date", "Product"])
        [["Date", "Product", "Units_Sold"]]
    )

    test_df: pd.DataFrame = bundle.get("test_predictions_df", pd.DataFrame())
    selected_best_algos = bundle["best_algorithm_by_product"]
    if not test_df.empty:
        if algorithm == "Best Model (Auto-Selected)":
            mask = test_df.apply(
                lambda r: r["Product"] in selected and r["Algorithm"] == selected_best_algos.get(r["Product"]),
                axis=1,
            )
        else:
            mask = (test_df["Product"].isin(selected)) & (test_df["Algorithm"] == algorithm)
        test_overlay = test_df[mask].sort_values(["Date", "Product"])
    else:
        test_overlay = pd.DataFrame()

    payload = {
        "horizon": horizon,
        "algorithm": algorithm,
        "available_algorithms": ["Best Model (Auto-Selected)"] + bundle["config"].get("algorithms", []),
        "products": selected,
        "all_products": available,
        "start_date": long_df["Date"].min().strftime("%Y-%m-%d"),
        "end_date": long_df["Date"].max().strftime("%Y-%m-%d"),
        "total_predicted_units": int(long_df["Predicted_Units_Sold"].sum()),
        "daily_wide": _df_to_records(wide_df.drop(columns=["Date_Str"], errors="ignore")),
        "daily_long": _df_to_records(long_df),
        "weekly": _df_to_records(weekly_df),
        "monthly": _df_to_records(monthly_df),
        "recent_history": _df_to_records(recent_hist),
        "test_overlay": _df_to_records(test_overlay),
    }
    _RESPONSE_CACHE[cache_key] = payload
    return payload


@app.get("/api/forecast/csv")
def download_forecast_csv(
    horizon: int = Query(default=30),
    products: str = Query(default=""),
    algorithm: str = Query(default="Best Model (Auto-Selected)"),
) -> Response:
    """Download wide forecast table as CSV."""
    _ensure_loaded()
    bundle = _STATE["bundle"]
    if bundle is None:
        raise HTTPException(status_code=400, detail="No trained model bundle loaded.")
    if horizon not in VALID_HORIZONS:
        raise HTTPException(status_code=400, detail=f"Horizon must be one of {VALID_HORIZONS}.")
    available = sorted(bundle["best_models"].keys())
    selected = [p.strip() for p in products.split(",") if p.strip() in available] or available
    _, wide_df = generate_forecasts(bundle, horizon_days=horizon, products=selected, algorithm_override=algorithm)
    export_df = wide_df.drop(columns=["Date_Str"], errors="ignore").copy()
    export_df["Date"] = pd.to_datetime(export_df["Date"]).dt.strftime("%Y-%m-%d")
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=sales_next_{horizon}_days_forecast.csv"},
    )


@app.post("/api/inventory")
def analyze_inventory(payload: InventoryRequest) -> dict[str, Any]:
    """Compute demand intelligence and stock sufficiency from user-entered stock levels."""
    _ensure_loaded()
    bundle = _STATE["bundle"]
    if bundle is None:
        raise HTTPException(status_code=400, detail="No trained model bundle loaded.")

    inv_key = ("inv_base", bundle["config"].get("trained_at_utc", ""), len(_STATE["clean_df"]))
    if inv_key in _RESPONSE_CACHE:
        long90, intel = _RESPONSE_CACHE[inv_key]
    else:
        long90, _ = generate_forecasts(bundle=bundle, horizon_days=90)
        intel = compute_demand_intelligence(long90, _STATE["clean_df"])
        _RESPONSE_CACHE[inv_key] = (long90, intel)
    products = sorted(bundle["best_models"].keys())
    stock_map = {p: max(0.0, float(payload.current_stock.get(p, 0.0))) for p in products}
    sufficiency_df = evaluate_stock_sufficiency(
        forecast_90_long=long90,
        current_stock=stock_map,
        safety_buffer_pct=payload.safety_buffer_pct,
    )
    return {
        "highest_demand_product": intel["highest_demand_product"],
        "highest_demand_monthly": intel["highest_demand_monthly"],
        "lowest_demand_product": intel["lowest_demand_product"],
        "lowest_demand_monthly": intel["lowest_demand_monthly"],
        "increasing_products": intel["increasing_products"],
        "decreasing_products": intel["decreasing_products"],
        "stable_products": intel["stable_products"],
        "demand_summary": _df_to_records(intel["summary_df"]),
        "stock_sufficiency": _df_to_records(sufficiency_df),
    }


@app.get("/api/dataset")
def get_dataset_info() -> dict[str, Any]:
    """Return active dataset validation report, preview rows, and summary stats."""
    _ensure_loaded()
    report: DataQualityReport = _STATE["quality_report"]
    clean_df: pd.DataFrame = _STATE["clean_df"]
    return {
        "source_name": _STATE["dataset_source_name"],
        "needs_retrain": bool(_STATE["needs_retrain"]),
        "quality_report": asdict(report),
        "preview": _df_to_records(clean_df.head(50)),
    }


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate and activate a newly uploaded sales CSV file."""
    content = await file.read()
    try:
        raw_df = load_sales_csv(io.BytesIO(content))
        clean_df, report = preprocess_sales_data(raw_df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV validation failed: {exc}") from exc

    if not report.is_valid or clean_df.empty:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV did not pass structural validation: " + "; ".join(report.validation_messages),
        )

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(RUNTIME_UPLOAD_PATH, index=False)

    _STATE["raw_df"] = raw_df
    _STATE["clean_df"] = clean_df
    _STATE["quality_report"] = report
    _STATE["dataset_source_name"] = file.filename or "uploaded_sales.csv"
    _STATE["needs_retrain"] = True
    _RESPONSE_CACHE.clear()

    return {
        "status": "uploaded",
        "source_name": _STATE["dataset_source_name"],
        "needs_retrain": True,
        "quality_report": asdict(report),
        "preview": _df_to_records(clean_df.head(50)),
    }


@app.post("/api/dataset/reset")
def reset_dataset() -> dict[str, Any]:
    """Restore the default synthetic historical sales dataset."""
    if RUNTIME_UPLOAD_PATH.exists():
        RUNTIME_UPLOAD_PATH.unlink()
    if RUNTIME_BUNDLE_PATH.exists():
        RUNTIME_BUNDLE_PATH.unlink()
    _STATE["clean_df"] = None
    _STATE["bundle"] = None
    _STATE["needs_retrain"] = False
    _RESPONSE_CACHE.clear()
    _ensure_loaded()
    return {"status": "reset", "source_name": _STATE["dataset_source_name"]}


@app.post("/api/ask")
def ask_sales_ai(payload: AskRequest) -> dict[str, Any]:
    """Answer natural-language questions about future dates, products, inventory, or metrics."""
    _ensure_loaded()
    try:
        result = answer_sales_question(
            question=payload.question,
            clean_df=_STATE["clean_df"],
            bundle=_STATE["bundle"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result
