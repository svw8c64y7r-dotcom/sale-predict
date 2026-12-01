"""Chronological ML training, time-series CV, evaluation, and Joblib persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor

from src.feature_engineering import (
    FEATURE_COLUMNS,
    MIN_HISTORY_DAYS,
    build_product_features,
    build_single_forecast_row,
)
from src.model_evaluation import compute_regression_metrics, save_metrics_report, select_best_models

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except Exception:
    XGBRegressor = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False


RANDOM_STATE = 42
DEFAULT_TEST_DAYS = 90
DEFAULT_CV_SPLITS = 5
DEFAULT_BUNDLE_PATH = Path("models/saved_models/sales_forecasting_bundle.joblib")
DEFAULT_METRICS_PATH = Path("outputs/reports/model_evaluation_metrics.csv")


def get_candidate_model_factories() -> dict[str, Callable[[], Any]]:
    """Return constructors for all supported Scikit-learn and XGBoost regressors."""
    factories: dict[str, Callable[[], Any]] = {
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Decision Tree": lambda: DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": lambda: GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
    }
    if XGBOOST_AVAILABLE and XGBRegressor is not None:
        factories["XGBoost"] = lambda: XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        )
    return factories


def recursive_predict_horizon(
    model: Any,
    initial_history: list[float],
    forecast_dates: list[pd.Timestamp],
    origin_date: pd.Timestamp,
) -> np.ndarray:
    """Predict chronologically day-by-day using prior predictions instead of future actuals."""
    history = [float(x) for x in initial_history]
    preds: list[float] = []
    for f_date in forecast_dates:
        row_df = build_single_forecast_row(
            forecast_date=pd.Timestamp(f_date),
            history=history,
            origin_date=origin_date,
        )
        pred = float(model.predict(row_df)[0])
        pred = max(0.0, pred)
        preds.append(pred)
        history.append(pred)
    return np.asarray(preds, dtype=float)


def _compute_baseline_predictions(
    train_history: list[float],
    horizon_len: int,
) -> dict[str, np.ndarray]:
    """Generate leak-free recursive baseline predictions over the test horizon."""
    last_observed = float(train_history[-1])
    prev_day_baseline = np.full(horizon_len, last_observed, dtype=float)

    last_week = [float(x) for x in train_history[-7:]]
    prev_week_same_day_baseline = np.asarray(
        [last_week[i % len(last_week)] for i in range(horizon_len)],
        dtype=float,
    )
    return {
        "Baseline: Previous Day": prev_day_baseline,
        "Baseline: Previous Week Same Day": prev_week_same_day_baseline,
    }


def _evaluate_timeseries_cv(
    model_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = DEFAULT_CV_SPLITS,
) -> tuple[float, float]:
    """Compute mean TimeSeriesSplit CV MAE and RMSE on training rows."""
    if len(X_train) < max(60, n_splits * 10):
        return float("nan"), float("nan")

    effective_splits = min(n_splits, max(2, len(X_train) // 30))
    tscv = TimeSeriesSplit(n_splits=effective_splits)
    maes: list[float] = []
    rmses: list[float] = []

    for train_idx, val_idx in tscv.split(X_train):
        est = model_factory()
        est.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        preds = np.maximum(est.predict(X_train.iloc[val_idx]), 0.0)
        fold_metrics = compute_regression_metrics(y_train.iloc[val_idx].to_numpy(), preds)
        maes.append(fold_metrics["MAE"])
        rmses.append(fold_metrics["RMSE"])

    return round(float(np.mean(maes)), 3), round(float(np.mean(rmses)), 3)


def train_and_evaluate_models(
    clean_df: pd.DataFrame,
    test_days: int = DEFAULT_TEST_DAYS,
    cv_splits: int = DEFAULT_CV_SPLITS,
    bundle_path: str | Path = DEFAULT_BUNDLE_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Train all ML models & baselines per product, evaluate chronologically, and save artifacts."""
    if clean_df.empty:
        raise ValueError("Cannot train models on an empty dataset.")

    df = clean_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Product", "Date"]).reset_index(drop=True)

    products = sorted(df["Product"].unique().tolist())
    origin_date = df["Date"].min()
    final_date = df["Date"].max()
    total_span_days = int((final_date - origin_date).days + 1)

    if total_span_days <= MIN_HISTORY_DAYS + 14:
        raise ValueError(
            f"Dataset spans only {total_span_days} days. At least {MIN_HISTORY_DAYS + 15} days "
            "are required for lag features and chronological evaluation."
        )

    effective_test_days = min(test_days, max(14, total_span_days // 5))
    test_start = final_date - pd.Timedelta(days=effective_test_days - 1)

    factories = get_candidate_model_factories()
    total_steps = max(1, len(products) * (len(factories) + 1))
    completed_steps = 0

    metrics_rows: list[dict[str, Any]] = []
    test_prediction_rows: list[dict[str, Any]] = []
    all_models_full: dict[str, dict[str, Any]] = {}
    best_models: dict[str, Any] = {}
    best_algorithm_by_product: dict[str, str] = {}
    product_histories: dict[str, list[float]] = {}
    product_recent_dates: dict[str, list[str]] = {}

    for product in products:
        product_df = df[df["Product"] == product].sort_values("Date").reset_index(drop=True)
        supervised = build_product_features(product_df, origin_date=origin_date, dropna=True)

        train_df = supervised[supervised["Date"] < test_start].copy()
        test_df = supervised[supervised["Date"] >= test_start].copy()

        if train_df.empty or test_df.empty:
            raise ValueError(
                f"Insufficient training or testing samples for '{product}' "
                f"(train={len(train_df)}, test={len(test_df)})."
            )

        # History strictly before test_start for zero-leakage multi-step evaluation.
        train_raw = product_df[product_df["Date"] < test_start].sort_values("Date")
        train_history = train_raw["Units_Sold"].astype(float).tolist()
        if len(train_history) < MIN_HISTORY_DAYS:
            raise ValueError(
                f"Product '{product}' needs at least {MIN_HISTORY_DAYS} training days before test_start."
            )

        test_dates = test_df["Date"].tolist()
        y_test = test_df["Units_Sold"].astype(float).to_numpy()
        test_start_str = test_df["Date"].min().date().isoformat()
        test_end_str = test_df["Date"].max().date().isoformat()

        # 1. Evaluate naive baselines without future test actuals.
        baseline_preds = _compute_baseline_predictions(train_history, len(test_dates))
        for baseline_name, b_pred in baseline_preds.items():
            b_metrics = compute_regression_metrics(y_test, b_pred)
            metrics_rows.append(
                {
                    "Product": product,
                    "Algorithm": baseline_name,
                    "Is_Baseline": True,
                    **b_metrics,
                    "CV_MAE": np.nan,
                    "CV_RMSE": np.nan,
                    "Train_Rows": int(len(train_df)),
                    "Test_Rows": int(len(test_df)),
                    "Test_Start": test_start_str,
                    "Test_End": test_end_str,
                }
            )
            for dt_val, actual_v, pred_v in zip(test_dates, y_test, b_pred):
                test_prediction_rows.append(
                    {
                        "Date": pd.Timestamp(dt_val),
                        "Product": product,
                        "Algorithm": baseline_name,
                        "Is_Baseline": True,
                        "Actual_Units_Sold": float(actual_v),
                        "Predicted_Units_Sold": float(pred_v),
                    }
                )

        # 2. Train and evaluate each ML model chronologically.
        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["Units_Sold"].astype(float)
        X_full = supervised[FEATURE_COLUMNS]
        y_full = supervised["Units_Sold"].astype(float)

        all_models_full[product] = {}
        for algo_name, factory in factories.items():
            if progress_callback is not None:
                progress_callback(
                    completed_steps / total_steps,
                    f"Training {algo_name} for {product}...",
                )

            cv_mae, cv_rmse = _evaluate_timeseries_cv(factory, X_train, y_train, n_splits=cv_splits)

            split_model = factory()
            split_model.fit(X_train, y_train)
            rec_preds = recursive_predict_horizon(
                model=split_model,
                initial_history=train_history,
                forecast_dates=test_dates,
                origin_date=origin_date,
            )

            eval_metrics = compute_regression_metrics(y_test, rec_preds)
            metrics_rows.append(
                {
                    "Product": product,
                    "Algorithm": algo_name,
                    "Is_Baseline": False,
                    **eval_metrics,
                    "CV_MAE": cv_mae,
                    "CV_RMSE": cv_rmse,
                    "Train_Rows": int(len(train_df)),
                    "Test_Rows": int(len(test_df)),
                    "Test_Start": test_start_str,
                    "Test_End": test_end_str,
                }
            )
            for dt_val, actual_v, pred_v in zip(test_dates, y_test, rec_preds):
                test_prediction_rows.append(
                    {
                        "Date": pd.Timestamp(dt_val),
                        "Product": product,
                        "Algorithm": algo_name,
                        "Is_Baseline": False,
                        "Actual_Units_Sold": float(actual_v),
                        "Predicted_Units_Sold": float(pred_v),
                    }
                )

            # Refit on full available history for future forecasting beyond final_date.
            full_model = factory()
            full_model.fit(X_full, y_full)
            all_models_full[product][algo_name] = full_model

            completed_steps += 1

        # Store full product history (last 180 days minimum, or entire series) for recursive forecast.
        product_histories[product] = product_df["Units_Sold"].astype(float).tolist()
        product_recent_dates[product] = [
            d.date().isoformat() for d in product_df["Date"].tail(90)
        ]
        completed_steps += 1
        if progress_callback is not None:
            progress_callback(
                min(0.98, completed_steps / total_steps),
                f"Completed evaluation and full-history fit for {product}.",
            )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df = select_best_models(metrics_df, ml_only=True)

    for _, row in metrics_df[metrics_df["Is_Best"]].iterrows():
        prod = row["Product"]
        algo = row["Algorithm"]
        best_algorithm_by_product[prod] = algo
        best_models[prod] = all_models_full[prod][algo]

    test_predictions_df = pd.DataFrame(test_prediction_rows)

    bundle: dict[str, Any] = {
        "best_models": best_models,
        "best_algorithm_by_product": best_algorithm_by_product,
        "all_models": all_models_full,
        "metrics_df": metrics_df,
        "test_predictions_df": test_predictions_df,
        "product_histories": product_histories,
        "product_recent_dates": product_recent_dates,
        "feature_columns": FEATURE_COLUMNS,
        "config": {
            "origin_date": origin_date.date().isoformat(),
            "last_observed_date": final_date.date().isoformat(),
            "test_days": effective_test_days,
            "cv_splits": cv_splits,
            "products": products,
            "algorithms": list(factories.keys()),
            "xgboost_included": XGBOOST_AVAILABLE,
            "total_records": int(len(df)),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "is_synthetic_data": True,
        },
    }

    save_model_bundle(bundle, bundle_path=bundle_path)
    save_metrics_report(metrics_df, output_path=metrics_path)

    if progress_callback is not None:
        progress_callback(1.0, "All models trained, evaluated, and persisted.")

    return bundle


def save_model_bundle(
    bundle: dict[str, Any],
    bundle_path: str | Path = DEFAULT_BUNDLE_PATH,
) -> Path:
    """Save trained models, metrics, config, and historical context via Joblib."""
    path = Path(bundle_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_model_bundle(
    bundle_path: str | Path = DEFAULT_BUNDLE_PATH,
) -> dict[str, Any] | None:
    """Load a previously saved Joblib model bundle if available."""
    path = Path(bundle_path)
    if not path.exists():
        return None
    return joblib.load(path)
