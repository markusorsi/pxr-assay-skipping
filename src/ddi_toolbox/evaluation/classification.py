"""Metrics for binary classification experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

REQUIRED_COLUMNS = {"fold", "y_true", "y_pred"}


def score(group: pd.DataFrame, threshold: float) -> dict[str, float | int]:
    """Calculate binary classification metrics for one prediction table."""
    y_true = group["y_true"].to_numpy(dtype=int)
    y_pred = group["y_pred"].to_numpy(dtype=float)
    y_label = (y_pred >= threshold).astype(int)

    return {
        "n": len(group),
        "mcc": matthews_corrcoef(y_true, y_label),
        "auroc": roc_auc_score(y_true, y_pred),
        "auprc": average_precision_score(y_true, y_pred),
        "precision": precision_score(y_true, y_label, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_label, zero_division=0),
        "specificity": recall_score(y_true, y_label, pos_label=0, zero_division=0),
    }


def evaluate_classification(predictions: pd.DataFrame, *, threshold: float = 0.5) -> pd.DataFrame:
    """Evaluate positive-class probabilities by fold and across all out-of-fold predictions."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Classification threshold must be between 0 and 1")
    missing = REQUIRED_COLUMNS - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Predictions are empty")
    if not predictions["y_true"].isin([0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1")
    if not np.isfinite(predictions["y_pred"]).all():
        raise ValueError("y_pred contains non-finite values")
    if not predictions["y_pred"].between(0.0, 1.0).all():
        raise ValueError("Classification y_pred values must be probabilities between 0 and 1")

    rows = [
        {"fold": fold, **score(fold_predictions, threshold)}
        for fold, fold_predictions in predictions.groupby("fold", sort=True)
    ]
    # The overall row pools every out-of-fold prediction and recomputes the metrics on
    # them, so it is not the mean of the per-fold rows above.
    rows.append({"fold": "overall", **score(predictions, threshold)})
    return pd.DataFrame(rows)
