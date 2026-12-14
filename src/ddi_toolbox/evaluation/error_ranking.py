"""Metrics for classification uncertainty rankings."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

REQUIRED_COLUMNS = {
    "calibration_fold",
    "fold",
    "uncertainty",
    "uncertainty_method",
    "y_pred",
    "y_true",
}


def probability_uncertainty(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return maximum uncertainty at a positive-class probability of 0.5."""
    return 1.0 - np.abs(2.0 * probabilities - 1.0)


def nearest_distance(
    reference: NDArray[np.floating] | NDArray[np.integer],
    queries: NDArray[np.floating] | NDArray[np.integer],
) -> NDArray[np.float64]:
    """Return Euclidean distance to the nearest reference vector."""
    # Expand ||q - r||^2 = ||q||^2 + ||r||^2 - 2 q.r to avoid materializing every difference.
    reference_norm = np.sum(reference**2, axis=1)
    query_norm = np.sum(queries**2, axis=1, keepdims=True)
    squared_distances = query_norm + reference_norm - 2.0 * queries @ reference.T
    distances = np.sqrt(np.maximum(squared_distances.min(axis=1), 0.0)).astype(float)
    return cast(NDArray[np.float64], distances)


def tanimoto_distance(
    reference: NDArray[np.integer],
    queries: NDArray[np.integer],
) -> NDArray[np.float64]:
    """Return Tanimoto distance to the nearest reference fingerprint."""
    intersections = queries @ reference.T
    unions = queries.sum(axis=1, keepdims=True) + reference.sum(axis=1) - intersections
    similarities = np.divide(
        intersections,
        unions,
        out=np.zeros_like(intersections, dtype=float),
        where=unions != 0,
    )
    distances = (1.0 - similarities.max(axis=1)).astype(float)
    return cast(NDArray[np.float64], distances)


def risk_at_coverage(
    errors: NDArray[np.float64],
    uncertainty: NDArray[np.float64],
    coverage: float,
) -> float:
    """Calculate mean error among the least uncertain predictions."""
    n_retained = max(1, int(np.ceil(coverage * len(errors))))
    order = np.argsort(uncertainty, kind="stable")
    return float(errors[order[:n_retained]].mean())


def score(group: pd.DataFrame, threshold: float) -> dict[str, float | int]:
    """Calculate error-ranking metrics for one prediction table."""
    y_true = group["y_true"].to_numpy(dtype=int)
    y_pred = group["y_pred"].to_numpy(dtype=float)
    uncertainty = group["uncertainty"].to_numpy(dtype=float)
    errors = np.abs(y_true - y_pred)
    mistakes = (y_true != (y_pred >= threshold)).astype(int)
    # Risk-coverage curve: sort by increasing uncertainty, then take the running mean
    # error over the k least uncertain predictions for every k. Its mean is the AURC.
    ordered_errors = errors[np.argsort(uncertainty, kind="stable")]
    risks = np.cumsum(ordered_errors) / np.arange(1, len(errors) + 1)

    # Ranking mistakes needs both correct and incorrect predictions present in the fold.
    if np.unique(mistakes).size == 2:
        error_auroc = roc_auc_score(mistakes, uncertainty)
        error_auprc = average_precision_score(mistakes, uncertainty)
    else:
        error_auroc = np.nan
        error_auprc = np.nan

    return {
        "n": len(group),
        "mean_absolute_error": errors.mean(),
        "spearman": pd.Series(errors).corr(pd.Series(uncertainty), method="spearman"),
        "aurc": risks.mean(),
        "risk_50": risk_at_coverage(errors, uncertainty, 0.5),
        "risk_80": risk_at_coverage(errors, uncertainty, 0.8),
        "risk_100": errors.mean(),
        "error_auroc": error_auroc,
        "error_auprc": error_auprc,
    }


def evaluate_error_ranking(
    predictions: pd.DataFrame,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Evaluate uncertainty rankings for each calibration and test fold pair."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Classification threshold must be between 0 and 1")
    missing = REQUIRED_COLUMNS - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Predictions are empty")
    if not predictions["y_true"].isin([0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1")
    if not np.isfinite(predictions[["y_pred", "uncertainty"]]).all(axis=None):
        raise ValueError("Predictions and uncertainty values must be finite")
    if not predictions["y_pred"].between(0.0, 1.0).all():
        raise ValueError("Classification y_pred values must be probabilities between 0 and 1")
    if (predictions["calibration_fold"] == predictions["fold"]).any():
        raise ValueError("Calibration and test folds must differ")

    rows = [
        {
            "uncertainty_method": uncertainty_method,
            "calibration_fold": calibration_fold,
            "fold": fold,
            **score(group, threshold),
        }
        for (uncertainty_method, calibration_fold, fold), group in predictions.groupby(
            ["uncertainty_method", "calibration_fold", "fold"], sort=True
        )
    ]
    metrics = pd.DataFrame(rows)
    # The overall row averages the per-fold metrics rather than pooling predictions.
    overall = [
        {
            "uncertainty_method": uncertainty_method,
            "calibration_fold": "overall",
            "fold": "overall",
            "n": method_metrics["n"].sum(),
            **{
                column: method_metrics[column].mean()
                for column in metrics.columns
                if column not in {"uncertainty_method", "calibration_fold", "fold", "n"}
            },
        }
        for uncertainty_method, method_metrics in metrics.groupby("uncertainty_method", sort=True)
    ]
    return pd.concat([metrics, pd.DataFrame(overall)], ignore_index=True)
