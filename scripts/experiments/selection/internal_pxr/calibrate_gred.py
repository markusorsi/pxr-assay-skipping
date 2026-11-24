"""Compare internal and local calibration on five frozen gRED PXR folds.

Reuse saved predictions; no encoder or endpoint model is fitted here.
"""

import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scripts.data.create_folds import SIMILARITY_CUTOFF, assign_folds, butina_clusters

from ddi_toolbox.evaluation.calibration import calibrate_probabilities
from ddi_toolbox.evaluation.calibration import score as calibration_score
from ddi_toolbox.evaluation.conformal import CONFORMAL_METHODS, prediction_sets
from ddi_toolbox.evaluation.conformal import score as conformal_score
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.evaluation.selection import evaluate_selection, selection_decisions

ROOT = Path("results/selection")
EXTERNAL = ROOT / "gred-pxr"
OUTPUT = EXTERNAL / "tabicl-logd-calibration"
CALIBRATION_FOLDS = (5, 6)
ALPHAS = (0.1, 0.05)


def external_split(data: pd.DataFrame) -> pd.DataFrame:
    """Keep Butina clusters intact and balance fold sizes and active counts."""
    smiles = sorted(data["smiles"])
    dimensions = {
        "pxr": set(smiles),
        "pxr-positive": set(data.loc[data["y_true"] == 1, "smiles"]),
    }
    folds = assign_folds(smiles, butina_clusters(smiles), dimensions)
    split = data[["compound_id", "smiles", "y_true"]].copy()
    split["fold"] = split["smiles"].map(folds).astype(int)
    split["role"] = np.where(split["fold"].isin(CALIBRATION_FOLDS), "calibration", "test")
    return split


def main() -> None:
    """Fit separate Platt and conformal calibrators, then score a shared test set."""
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    full_path = EXTERNAL / "tabicl-logd-2026-full/heldout_predictions.csv"
    conformal_path = EXTERNAL / "tabicl-logd-2026/heldout_predictions.csv"
    internal_path = ROOT / "internal-pxr/tabicl-logd-2026/calibration_predictions.csv"
    full = pd.read_csv(full_path)
    conformal = pd.read_csv(conformal_path)[["smiles", "y_true", "y_pred"]].drop_duplicates()
    data = full.merge(conformal, on="smiles", suffixes=("", "_conformal"), validate="one_to_one")
    if len(data) != len(full) or len(data) != len(conformal):
        raise ValueError("The two predictors must cover identical gRED parents")
    np.testing.assert_array_equal(data["y_true"], data["y_true_conformal"])
    split = external_split(data)
    calibration = split["role"].eq("calibration")
    test = ~calibration
    predictions, metrics, diagnostics = [], [], []
    heldout = data.loc[test, ["compound_id", "smiles", "y_true", "y_pred"]].copy()
    probabilities = calibrate_probabilities(
        data.loc[calibration, "y_pred"].to_numpy(float),
        data.loc[calibration, "y_true"].to_numpy(int),
        heldout["y_pred"].to_numpy(float),
        methods=("uncalibrated", "platt"),
    )
    for method, values in probabilities.items():
        setup = "raw" if method == "uncalibrated" else "platt"
        table = heldout.assign(y_pred=values)
        decisions = selection_decisions(table)
        predictions.append(decisions.assign(setup=setup))
        metrics.append(evaluate_selection(decisions).assign(setup=setup))
        diagnostics.append({"setup": setup, **calibration_score(table, n_bins=10)})

    internal = pd.read_csv(internal_path)
    calibration_sets = {
        "conformal-internal": (
            internal["y_pred"].to_numpy(float),
            internal["pxr_label"].to_numpy(int),
        ),
        "conformal-gred": (
            data.loc[calibration, "y_pred_conformal"].to_numpy(float),
            data.loc[calibration, "y_true"].to_numpy(int),
        ),
    }
    heldout["y_pred"] = data.loc[test, "y_pred_conformal"]
    for setup, (values, labels) in calibration_sets.items():
        for method, alpha in product(CONFORMAL_METHODS, ALPHAS):
            sets = prediction_sets(
                values, labels, heldout["y_pred"].to_numpy(float), alpha=alpha, method=method
            )
            table = heldout.assign(contains_0=sets[:, 0], contains_1=sets[:, 1])
            policy = f"{method}-{round(100 * (1 - alpha))}"
            decisions = table.assign(
                policy=policy,
                decision=np.where(sets[:, 0] & ~sets[:, 1], "skip", "test"),
            )
            predictions.append(decisions.assign(setup=setup))
            metrics.append(evaluate_selection(decisions).assign(setup=setup))
            diagnostics.append({"setup": setup, "policy": policy, **conformal_score(table)})

    summary = pd.concat(metrics, ignore_index=True)
    configuration = {
        "dataset": "gred-pxr",
        "reference_holdout_year": 2026,
        "evaluation_folds": [0, 1, 2, 3, 4],
        "calibration_folds": CALIBRATION_FOLDS,
        "butina_similarity_cutoff": SIMILARITY_CUTOFF,
        "fold_balancing": "compound count and active count; one deterministic split",
        "n_calibration": int(calibration.sum()),
        "n_calibration_actives": int(data.loc[calibration, "y_true"].sum()),
        "n_test": int(test.sum()),
        "n_test_actives": int(data.loc[test, "y_true"].sum()),
        "endpoint_model_fits": 0,
        "probability_predictor": "tabicl-logd-2026-full",
        "conformal_predictor": "tabicl-logd-2026",
        "platt": "unregularized logistic regression on clipped logits",
        "conformal": "raw probabilities; independent of Platt fitting",
        "calibration_cost": "All local calibration compounds must be measured",
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (full_path, conformal_path, internal_path, Path(__file__))
        },
    }
    save_results(OUTPUT, pd.concat(predictions, ignore_index=True), summary, configuration)
    split.to_csv(OUTPUT / "split.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / "diagnostics.csv", index=False)
    print(split.groupby(["role", "fold"])["y_true"].agg(["size", "sum"]).to_string())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
