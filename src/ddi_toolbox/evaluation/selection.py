"""Evaluate assay-skipping policies that assign skipped compounds inactive."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def select_skipping_threshold(
    probabilities: np.ndarray, labels: np.ndarray, max_active_miss_rate: float = 0.1
) -> float:
    """Maximize calibration-set skipping subject to an empirical active-miss limit.

    Skipping uses p < threshold, so tied probabilities always stay together.
    Select the largest feasible boundary among observed probabilities, zero and one.
    This empirical constraint is not a guarantee on subsequent compounds.
    """
    p, y = np.asarray(probabilities, dtype=float), np.asarray(labels)
    if p.ndim != 1 or y.shape != p.shape or not len(p):
        raise ValueError("Expected aligned, nonempty probability and label vectors")
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected finite probabilities between zero and one")
    if not np.isin(y, [0, 1]).all() or not y.sum():
        raise ValueError("Expected binary calibration labels with at least one active")
    if not 0 <= max_active_miss_rate < 1:
        raise ValueError("Active-miss tolerance must be in [0, 1)")
    # Candidate boundaries are the observed probabilities plus both open ends. For each
    # one, searchsorted counts the actives strictly below it, which are the ones skipped.
    candidates = np.unique(np.r_[0.0, p, 1.0])
    active_probabilities = np.sort(p[y == 1])
    missed = np.searchsorted(active_probabilities, candidates, side="left")
    feasible = missed / len(active_probabilities) <= max_active_miss_rate
    return float(candidates[feasible][-1])


def selection_decisions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed policies without consulting the measured labels."""
    probabilities = predictions["y_pred"]
    if not probabilities.between(0, 1).all():
        raise ValueError("Predictions must be probabilities between zero and one")
    policies = {
        "p<0.05": probabilities < 0.05,
        "p<0.10": probabilities < 0.1,
        "p<0.20": probabilities < 0.2,
    }
    membership = {"contains_0", "contains_1"} & set(predictions.columns)
    if membership:
        if len(membership) != 2:
            raise ValueError("Expected both conformal membership columns")
        if not predictions[["contains_0", "contains_1"]].isin([True, False]).all(axis=None):
            raise ValueError("Conformal membership must be boolean")
        policies["inactive-singleton"] = predictions["contains_0"] & ~predictions["contains_1"]
    return pd.concat(
        [
            predictions.assign(policy=name, decision=np.where(skip, "skip", "test"))
            for name, skip in policies.items()
        ],
        ignore_index=True,
    )


def evaluate_selection(decisions: pd.DataFrame) -> pd.DataFrame:
    """Report throughput, negative precision, and actives missed by each policy."""
    if decisions.empty or not decisions["y_true"].isin([0, 1]).all():
        raise ValueError("Expected nonempty decisions with binary measured labels")
    if not decisions["decision"].isin(["skip", "test"]).all():
        raise ValueError("Decisions must be skip or test")
    rows = []
    for policy, group in decisions.groupby("policy", sort=False):
        if group["smiles"].duplicated().any():
            raise ValueError("Expected one decision per molecule and policy")
        skipped = group.loc[group["decision"] == "skip", "y_true"].to_numpy(int)
        # Only skipped compounds enter the matrix, and skipping asserts inactivity, so the
        # predicted vector is all zeros: fp and tp are structurally zero and only tn and fn
        # carry information. Tested compounds are deliberately outside this accounting.
        matrix = (
            confusion_matrix(skipped, np.zeros(len(skipped), dtype=int), labels=[0, 1])
            if len(skipped)
            else np.zeros((2, 2), dtype=int)
        )
        tn, fp, fn, tp = matrix.ravel()
        n_actives = int(group["y_true"].sum())
        rows.append(
            {
                "policy": policy,
                "n": len(group),
                "n_actives": n_actives,
                "n_skipped": len(skipped),
                "skip_rate": len(skipped) / len(group),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "npv": float(tn / len(skipped)) if len(skipped) else np.nan,
                "false_omission_rate": float(fn / len(skipped)) if len(skipped) else np.nan,
                "active_miss_rate": float(fn / n_actives) if n_actives else np.nan,
            }
        )
    return pd.DataFrame(rows)
