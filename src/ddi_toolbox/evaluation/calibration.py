"""Probability calibration methods and metrics for binary classification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import numpy as np
import pandas as pd
from betacal import BetaCalibration
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
)
from venn_abers import VennAbers

REQUIRED_COLUMNS = {
    "calibration_fold",
    "calibration_method",
    "fold",
    "y_pred",
    "y_true",
}
EPSILON = 1e-7
CALIBRATION_METHODS = (
    "uncalibrated",
    "platt",
    "isotonic",
    "beta",
    "temperature",
    "venn-abers",
)


def clipped_logit(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert probabilities to finite logits."""
    return cast(NDArray[np.float64], logit(np.clip(probabilities, EPSILON, 1.0 - EPSILON)))


def calibrate_probabilities(
    calibration_probabilities: NDArray[np.float64],
    calibration_labels: NDArray[np.int_],
    test_probabilities: NDArray[np.float64],
    *,
    methods: tuple[str, ...] = CALIBRATION_METHODS,
) -> Mapping[str, NDArray[np.float64]]:
    """Fit standard calibrators and transform test probabilities."""
    unknown = set(methods) - set(CALIBRATION_METHODS)
    if unknown:
        raise ValueError(f"Unknown calibration methods: {', '.join(sorted(unknown))}")

    # Platt and temperature scaling act on the logit scale; isotonic, beta and Venn-Abers
    # consume probabilities directly.
    calibration_logits = clipped_logit(calibration_probabilities)
    test_logits = clipped_logit(test_probabilities)
    calibrated = {}

    if "uncalibrated" in methods:
        calibrated["uncalibrated"] = test_probabilities

    if "platt" in methods:
        platt = LogisticRegression(C=np.inf)
        platt.fit(calibration_logits[:, None], calibration_labels)
        calibrated["platt"] = platt.predict_proba(test_logits[:, None])[:, 1]

    if "isotonic" in methods:
        isotonic = IsotonicRegression(out_of_bounds="clip")
        isotonic.fit(calibration_probabilities, calibration_labels)
        calibrated["isotonic"] = isotonic.predict(test_probabilities)

    if "beta" in methods:
        beta = BetaCalibration(parameters="abm")
        beta.fit(calibration_probabilities, calibration_labels)
        calibrated["beta"] = beta.predict(test_probabilities)

    if "temperature" in methods:
        # Optimize the log temperature so the scale stays positive without a constraint.
        temperature = minimize_scalar(
            lambda log_temperature: log_loss(
                calibration_labels,
                expit(calibration_logits / np.exp(log_temperature)),
            ),
            bounds=(-5.0, 5.0),
            method="bounded",
        )
        calibrated["temperature"] = expit(test_logits / np.exp(temperature.x))

    if "venn-abers" in methods:
        calibration_matrix = np.column_stack(
            [1.0 - calibration_probabilities, calibration_probabilities]
        )
        test_matrix = np.column_stack([1.0 - test_probabilities, test_probabilities])
        venn_abers = VennAbers().fit(calibration_matrix, calibration_labels)
        venn_abers_probabilities, _ = venn_abers.predict_proba(test_matrix)
        calibrated["venn-abers"] = venn_abers_probabilities[:, 1]

    return calibrated


def calibration_error(
    labels: NDArray[np.int_],
    probabilities: NDArray[np.float64],
    n_bins: int,
) -> tuple[float, float]:
    """Calculate equal-frequency expected and maximum calibration error."""
    # Equal-frequency bins: split the probability-sorted index into equal-sized groups,
    # so every bin carries comparable weight. Figure 4 uses equal-width bins instead.
    order = np.argsort(probabilities, kind="stable")
    bins = np.array_split(order, min(n_bins, len(order)))
    errors = np.array(
        [abs(labels[indices].mean() - probabilities[indices].mean()) for indices in bins]
    )
    weights = np.array([len(indices) for indices in bins]) / len(labels)
    return float(np.sum(weights * errors)), float(errors.max())


def calibration_line(
    labels: NDArray[np.int_], probabilities: NDArray[np.float64]
) -> tuple[float, float]:
    """Estimate calibration intercept and slope on the logit scale."""
    if np.unique(labels).size < 2:
        return np.nan, np.nan
    model = LogisticRegression(C=np.inf)
    model.fit(clipped_logit(probabilities)[:, None], labels)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def score(group: pd.DataFrame, n_bins: int) -> dict[str, float | int]:
    """Calculate calibration metrics for one prediction table."""
    labels = group["y_true"].to_numpy(dtype=int)
    probabilities = group["y_pred"].to_numpy(dtype=float)
    expected_calibration_error, maximum_calibration_error = calibration_error(
        labels, probabilities, n_bins
    )
    calibration_intercept, calibration_slope = calibration_line(labels, probabilities)

    return {
        "n": len(group),
        "brier": brier_score_loss(labels, probabilities),
        "log_loss": log_loss(labels, probabilities),
        "ece": expected_calibration_error,
        "mce": maximum_calibration_error,
        "calibration_intercept": calibration_intercept,
        "calibration_slope": calibration_slope,
    }


def evaluate_calibration(
    predictions: pd.DataFrame,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Evaluate calibration methods for each calibration and test fold pair."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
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
        raise ValueError("y_pred values must be probabilities between 0 and 1")
    if (predictions["calibration_fold"] == predictions["fold"]).any():
        raise ValueError("Calibration and test folds must differ")

    rows = [
        {
            "calibration_method": method,
            "calibration_fold": calibration_fold,
            "fold": fold,
            **score(group, n_bins),
        }
        for (method, calibration_fold, fold), group in predictions.groupby(
            ["calibration_method", "calibration_fold", "fold"], sort=True
        )
    ]
    metrics = pd.DataFrame(rows)
    # The overall row averages the per-fold metrics; it is not recomputed on pooled
    # predictions, so it stays comparable across folds of unequal difficulty.
    overall = [
        {
            "calibration_method": method,
            "calibration_fold": "overall",
            "fold": "overall",
            "n": method_metrics["n"].sum(),
            **{
                column: method_metrics[column].mean()
                for column in metrics.columns
                if column not in {"calibration_method", "calibration_fold", "fold", "n"}
            },
        }
        for method, method_metrics in metrics.groupby("calibration_method", sort=True)
    ]
    return pd.concat([metrics, pd.DataFrame(overall)], ignore_index=True)


def reliability_table(predictions: pd.DataFrame, *, n_bins: int = 10) -> pd.DataFrame:
    """Summarize observed frequency by equal-frequency probability bin."""
    rows = []
    for method, group in predictions.groupby("calibration_method", sort=True):
        order = np.argsort(group["y_pred"].to_numpy(), kind="stable")
        for bin_index, indices in enumerate(np.array_split(order, min(n_bins, len(group)))):
            selected = group.iloc[indices]
            rows.append(
                {
                    "calibration_method": method,
                    "bin": bin_index,
                    "n": len(selected),
                    "mean_probability": selected["y_pred"].mean(),
                    "fraction_positive": selected["y_true"].mean(),
                }
            )
    return pd.DataFrame(rows)
