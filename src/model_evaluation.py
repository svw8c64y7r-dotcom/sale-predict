"""Model evaluation metrics, comparison tables, and beginner-friendly explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


METRIC_EXPLANATIONS: dict[str, dict[str, str]] = {
    "MAE": {
        "full_name": "Mean Absolute Error",
        "meaning": "Average number of units by which the forecast misses actual daily sales.",
        "interpretation": "Lower is better. For example, MAE = 12 means predictions are off by about 12 units per day on average.",
    },
    "MSE": {
        "full_name": "Mean Squared Error",
        "meaning": "Average of the squared daily prediction errors.",
        "interpretation": "Lower is better. Penalizes large spikes or misses much more heavily than small ones.",
    },
    "RMSE": {
        "full_name": "Root Mean Squared Error",
        "meaning": "Square root of MSE, bringing the error back into original sales units.",
        "interpretation": "Lower is better. Used as our primary selection criterion because it punishes large inventory misses.",
    },
    "R2": {
        "full_name": "R² Score (Coefficient of Determination)",
        "meaning": "Proportion of day-to-day sales variation explained by the model compared to predicting the test mean.",
        "interpretation": "Closer to 1.0 is better. Near 0 means performance is similar to the historical average; negative means worse than the mean.",
    },
}


def compute_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R² score on non-negative sales arrays."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(actual, predicted))
    mse = float(mean_squared_error(actual, predicted))
    rmse = float(np.sqrt(mse))
    if len(actual) > 1 and float(np.var(actual)) > 0.0:
        r2 = float(r2_score(actual, predicted))
    else:
        r2 = 0.0

    return {
        "MAE": round(mae, 3),
        "MSE": round(mse, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
    }


def select_best_models(
    metrics_df: pd.DataFrame,
    ml_only: bool = True,
) -> pd.DataFrame:
    """Identify the best-performing algorithm per product by lowest test RMSE."""
    if metrics_df.empty:
        return metrics_df.copy()

    df = metrics_df.copy()
    df["Is_Best"] = False

    candidates = df[~df["Is_Baseline"]] if ml_only and "Is_Baseline" in df.columns else df
    if candidates.empty:
        candidates = df

    best_indices: list[Any] = []
    for _, group in candidates.groupby("Product", sort=False):
        ranked = group.sort_values(
            by=["RMSE", "MAE", "R2"],
            ascending=[True, True, False],
        )
        best_indices.append(ranked.index[0])

    df.loc[best_indices, "Is_Best"] = True
    return df


def build_best_model_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Extract a clean one-row-per-product summary of the winning models."""
    if metrics_df.empty:
        return metrics_df.copy()
    best_df = metrics_df[metrics_df["Is_Best"]].copy()
    cols = [
        c
        for c in [
            "Product",
            "Algorithm",
            "MAE",
            "MSE",
            "RMSE",
            "R2",
            "CV_RMSE",
            "Train_Rows",
            "Test_Rows",
            "Test_Start",
            "Test_End",
        ]
        if c in best_df.columns
    ]
    return best_df[cols].sort_values("Product").reset_index(drop=True)


def save_metrics_report(
    metrics_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Persist the full model comparison table as a CSV report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(path, index=False)
    return path
