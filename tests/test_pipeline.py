"""End-to-end test suite for preprocessing, features, ML pipeline, forecasting, and UI."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import (
    EXPECTED_PRODUCTS,
    load_sales_csv,
    preprocess_sales_data,
    validate_schema,
)
from src.feature_engineering import (
    FEATURE_COLUMNS,
    build_product_features,
    build_single_forecast_row,
)
from src.forecasting import (
    aggregate_monthly_forecast,
    aggregate_weekly_forecast,
    generate_forecasts,
    save_forecast_outputs,
)
from src.inventory_analysis import (
    compute_demand_intelligence,
    evaluate_stock_sufficiency,
)
from src.model_evaluation import compute_regression_metrics, select_best_models
from src.model_training import (
    DEFAULT_BUNDLE_PATH,
    load_model_bundle,
    train_and_evaluate_models,
)


DATASET_PATH = Path("data/daily_product_sales_2021-01-01_to_2026-11-30.csv")


def test_load_and_preprocess_official_dataset() -> None:
    """Official synthetic dataset must pass all quality checks cleanly."""
    raw_df = load_sales_csv(DATASET_PATH)
    ok, errors = validate_schema(raw_df)
    assert ok and not errors

    clean_df, report = preprocess_sales_data(raw_df)
    assert report.raw_rows == 10800
    assert report.clean_rows == 10800
    assert report.total_days == 2160
    assert report.date_min == "2021-01-01"
    assert report.date_max == "2026-11-30"
    assert set(report.products_found) == set(EXPECTED_PRODUCTS)
    assert report.missing_expected_products == []
    assert report.total_missing_values == 0
    assert report.exact_duplicates == 0
    assert report.product_date_duplicates == 0
    assert report.negative_units == 0
    assert report.total_missing_dates == 0
    assert len(clean_df) == 10800


def test_preprocess_handles_dirty_uploaded_csv() -> None:
    """Preprocessing must handle missing values, negatives, duplicates, and missing dates."""
    csv_text = "\n".join(
        [
            "Date,Product,Units_Sold",
            "2026-01-01,Bread,100",
            "2026-01-01,Bread,20",  # duplicate Product/Date -> should sum to 120
            "2026-01-02,Bread,-5",  # negative -> invalid
            "2026-01-03,Bread,130",  # 2026-01-02 missing after drop -> interpolated
            "bad-date,Bread,50",  # invalid date -> dropped
            "2026-01-01,Milk,abc",  # non-numeric -> dropped
            "2026-01-01,Milk,250",
            "2026-01-02,Milk,260",
            "2026-01-03,Milk,270",
        ]
    )
    raw_df = load_sales_csv(io.StringIO(csv_text))
    clean_df, report = preprocess_sales_data(raw_df, fill_missing_dates=True)

    assert report.invalid_dates == 1
    assert report.non_numeric_units == 1
    assert report.negative_units == 1
    assert report.product_date_duplicates == 1
    assert set(report.missing_expected_products) == {"Banana", "Biscuit", "Sugar"}
    assert report.filled_missing_dates >= 1

    bread_rows = clean_df[clean_df["Product"] == "Bread"].sort_values("Date")
    assert len(bread_rows) == 3
    assert float(bread_rows.iloc[0]["Units_Sold"]) == 120.0
    assert float(bread_rows.iloc[1]["Units_Sold"]) == 125.0


def test_feature_engineering_has_no_future_leakage() -> None:
    """Modifying future Units_Sold must not alter features on earlier dates."""
    dates = pd.date_range("2025-01-01", periods=50, freq="D")
    df_a = pd.DataFrame(
        {
            "Date": dates,
            "Product": "Bread",
            "Units_Sold": np.arange(100, 150, dtype=float),
        }
    )
    df_b = df_a.copy()
    # Mutate the last 5 days drastically in df_b.
    df_b.loc[df_b.index[-5:], "Units_Sold"] = 9999.0

    feat_a = build_product_features(df_a, origin_date=dates[0], dropna=True)
    feat_b = build_product_features(df_b, origin_date=dates[0], dropna=True)

    # All rows strictly before index -5 in original series must have identical features.
    cutoff = dates[-5]
    sub_a = feat_a[feat_a["Date"] < cutoff][FEATURE_COLUMNS].reset_index(drop=True)
    sub_b = feat_b[feat_b["Date"] < cutoff][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub_a, sub_b)

    # Verify single forecast row matches batch feature construction.
    history = df_a["Units_Sold"].tolist()
    single = build_single_forecast_row(
        forecast_date=dates[-1] + pd.Timedelta(days=1),
        history=history,
        origin_date=dates[0],
    )
    assert list(single.columns) == FEATURE_COLUMNS
    assert single.iloc[0]["lag_1"] == history[-1]
    assert single.iloc[0]["lag_7"] == history[-7]
    assert single.iloc[0]["rolling_mean_7"] == pytest.approx(np.mean(history[-7:]))


def test_metrics_and_best_model_selection() -> None:
    """Metric computation and per-product best model selection must work deterministically."""
    m = compute_regression_metrics([100, 110, 120], [100, 110, 120])
    assert m["MAE"] == 0.0
    assert m["RMSE"] == 0.0
    assert m["R2"] == 1.0

    sample = pd.DataFrame(
        [
            {"Product": "Bread", "Algorithm": "Baseline: Previous Day", "Is_Baseline": True, "MAE": 5.0, "RMSE": 6.0, "R2": 0.1},
            {"Product": "Bread", "Algorithm": "Decision Tree", "Is_Baseline": False, "MAE": 12.0, "RMSE": 15.0, "R2": 0.2},
            {"Product": "Bread", "Algorithm": "XGBoost", "Is_Baseline": False, "MAE": 10.0, "RMSE": 13.0, "R2": 0.4},
        ]
    )
    ranked = select_best_models(sample, ml_only=True)
    winner = ranked[ranked["Is_Best"]].iloc[0]
    assert winner["Algorithm"] == "XGBoost"


def test_persisted_bundle_and_forecasts_7_30_60_90(tmp_path: Path) -> None:
    """Saved Joblib bundle must load cleanly and produce 7/30/60/90-day forecasts starting 2026-12-01."""
    bundle = load_model_bundle(DEFAULT_BUNDLE_PATH)
    assert bundle is not None, "Expected trained Joblib bundle to exist."

    raw_df = load_sales_csv(DATASET_PATH)
    clean_df, _ = preprocess_sales_data(raw_df)

    for horizon in (7, 30, 60, 90):
        long_df, wide_df = generate_forecasts(bundle, horizon_days=horizon)
        assert len(wide_df) == horizon
        assert len(long_df) == horizon * 5
        assert wide_df["Date_Str"].iloc[0] == "2026-12-01"
        assert (long_df["Predicted_Units_Sold"] >= 0).all()

        weekly = aggregate_weekly_forecast(long_df)
        monthly = aggregate_monthly_forecast(long_df)
        assert not weekly.empty and not monthly.empty

        wide_path, long_path = save_forecast_outputs(
            wide_df, long_df, horizon_days=horizon, output_dir=tmp_path
        )
        assert wide_path.exists() and long_path.exists()

    # Inventory intelligence & sufficiency check
    long_90, _ = generate_forecasts(bundle, horizon_days=90)
    intel = compute_demand_intelligence(long_90, clean_df)
    assert len(intel["summary_df"]) == 5
    suff = evaluate_stock_sufficiency(
        long_90,
        current_stock={"Bread": 500, "Milk": 10000, "Banana": 100, "Biscuit": 3000, "Sugar": 2000},
        safety_buffer_pct=10.0,
    )
    assert len(suff) == 5
    assert "Shortage_7D" in suff.columns


def test_train_save_and_reload_roundtrip(tmp_path: Path) -> None:
    """Training on a small valid synthetic series should save and reload identically via Joblib."""
    dates = pd.date_range("2025-01-01", periods=120, freq="D")
    rows = []
    for prod, base in [("Bread", 120.0), ("Milk", 280.0)]:
        for idx, d in enumerate(dates):
            rows.append(
                {
                    "Date": d,
                    "Product": prod,
                    "Units_Sold": base + (idx % 7) * 3.0,
                }
            )
    clean_df, _ = preprocess_sales_data(pd.DataFrame(rows))
    bundle_file = tmp_path / "test_bundle.joblib"
    metrics_file = tmp_path / "test_metrics.csv"

    trained = train_and_evaluate_models(
        clean_df,
        test_days=20,
        cv_splits=3,
        bundle_path=bundle_file,
        metrics_path=metrics_file,
    )
    assert bundle_file.exists()
    assert metrics_file.exists()

    reloaded = load_model_bundle(bundle_file)
    assert reloaded is not None
    long_1, _ = generate_forecasts(trained, horizon_days=7)
    long_2, _ = generate_forecasts(reloaded, horizon_days=7)
    pd.testing.assert_frame_equal(long_1, long_2)
