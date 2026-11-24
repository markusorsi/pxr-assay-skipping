"""Metrics for regression experiments."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

REQUIRED_COLUMNS = {"fold", "y_true", "y_pred"}


def score(group: pd.DataFrame) -> dict[str, float | int]:
    """Calculate regression metrics for one prediction table."""
    y_true = group["y_true"].to_numpy(dtype=float)
    y_pred = group["y_pred"].to_numpy(dtype=float)

    return {
        "n": len(group),
        "mae": mean_absolute_error(y_true, y_pred),
        "median_ae": median_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def evaluate_regression(predictions: pd.DataFrame) -> pd.DataFrame:
    """Evaluate continuous predictions by fold and across all out-of-fold predictions."""
    missing = REQUIRED_COLUMNS - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Predictions are empty")
    if not np.isfinite(predictions[["y_true", "y_pred"]]).all(axis=None):
        raise ValueError("Regression targets and predictions must be finite")

    rows = [
        {"fold": fold, **score(fold_predictions)}
        for fold, fold_predictions in predictions.groupby("fold", sort=True)
    ]
    rows.append({"fold": "overall", **score(predictions)})
    return pd.DataFrame(rows)
