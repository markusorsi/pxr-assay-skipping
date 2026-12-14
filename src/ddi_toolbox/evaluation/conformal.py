"""Split-conformal prediction sets for binary classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

REQUIRED_COLUMNS = {
    "alpha",
    "calibration_fold",
    "conformal_method",
    "contains_0",
    "contains_1",
    "fold",
    "y_true",
}
CONFORMAL_METHODS = ("lac", "mondrian-lac")


def conformal_quantile(scores: NDArray[np.float64], alpha: float) -> float:
    """Calculate the finite-sample split-conformal quantile."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not len(scores):
        raise ValueError("Calibration scores are empty")
    # The n+1 correction is what makes coverage hold in finite samples. A rank beyond
    # the calibration set means no finite threshold reaches the requested coverage.
    rank = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    if rank > len(scores):
        return np.inf
    return float(np.partition(scores, rank - 1)[rank - 1])


def prediction_sets(
    calibration_probabilities: NDArray[np.float64],
    calibration_labels: NDArray[np.int_],
    test_probabilities: NDArray[np.float64],
    *,
    alpha: float,
    method: str,
) -> NDArray[np.bool_]:
    """Construct LAC or class-conditional Mondrian LAC prediction sets."""
    if method not in CONFORMAL_METHODS:
        raise ValueError(f"Unknown conformal method: {method}")
    if not np.isin(calibration_labels, [0, 1]).all():
        raise ValueError("Calibration labels must contain only 0 and 1")
    if len(calibration_probabilities) != len(calibration_labels):
        raise ValueError("Calibration probabilities and labels must have the same length")
    for probabilities in (calibration_probabilities, test_probabilities):
        if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
            raise ValueError("Probabilities must be finite one-dimensional arrays")
        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Probabilities must be between 0 and 1")

    # Columns are the inactive and active probabilities, so a label indexes its own column.
    calibration_matrix = np.column_stack(
        [1.0 - calibration_probabilities, calibration_probabilities]
    )
    test_matrix = np.column_stack([1.0 - test_probabilities, test_probabilities])
    # LAC non-conformity score: one minus the probability given to the measured label.
    scores = 1.0 - calibration_matrix[np.arange(len(calibration_labels)), calibration_labels]

    # LAC shares one threshold across both labels; Mondrian calibrates each class separately.
    if method == "lac":
        thresholds = np.repeat(conformal_quantile(scores, alpha), 2)
    else:
        thresholds = np.array(
            [conformal_quantile(scores[calibration_labels == label], alpha) for label in (0, 1)]
        )
    # Keep every label whose non-conformity score falls within its threshold.
    return 1.0 - test_matrix <= thresholds


def score(group: pd.DataFrame) -> dict[str, float | int]:
    """Calculate conformal coverage and efficiency metrics."""
    labels = group["y_true"].to_numpy(dtype=int)
    sets = group[["contains_0", "contains_1"]].to_numpy(dtype=bool)
    covered = sets[np.arange(len(group)), labels]
    sizes = sets.sum(axis=1)

    class_coverage = {
        f"coverage_{label}": float(covered[labels == label].mean())
        if (labels == label).any()
        else np.nan
        for label in (0, 1)
    }
    return {
        "n": len(group),
        "coverage": float(covered.mean()),
        **class_coverage,
        "mean_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "both_rate": float((sizes == 2).mean()),
        "empty_rate": float((sizes == 0).mean()),
    }


def evaluate_conformal(predictions: pd.DataFrame) -> pd.DataFrame:
    """Evaluate conformal prediction sets for every fold and overall."""
    missing = REQUIRED_COLUMNS - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Predictions are empty")
    if not predictions["y_true"].isin([0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1")
    if (predictions["calibration_fold"] == predictions["fold"]).any():
        raise ValueError("Calibration and test folds must differ")
    if not predictions[["contains_0", "contains_1"]].isin([True, False]).all(axis=None):
        raise ValueError("Prediction-set membership must be boolean")
    if not predictions["alpha"].between(0, 1, inclusive="neither").all():
        raise ValueError("alpha must be between 0 and 1")

    groups = ["conformal_method", "alpha", "calibration_fold", "fold"]
    rows = [
        {**dict(zip(groups, keys, strict=True)), **score(group)}
        for keys, group in predictions.groupby(groups, sort=True)
    ]
    # The overall row pools every prediction rather than averaging the per-fold rows.
    overall = [
        {
            "conformal_method": method,
            "alpha": alpha,
            "calibration_fold": "overall",
            "fold": "overall",
            **score(group),
        }
        for (method, alpha), group in predictions.groupby(["conformal_method", "alpha"], sort=True)
    ]
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(overall)], ignore_index=True)
