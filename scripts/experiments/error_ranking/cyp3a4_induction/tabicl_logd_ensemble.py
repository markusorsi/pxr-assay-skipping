"""Evaluate ensemble-variance for TabICL with logD embeddings on CYP induction."""

from pathlib import Path

import numpy as np
import pandas as pd

from ddi_toolbox.encoding.chemprop_v2_logd import chemprop_v2_logd
from ddi_toolbox.evaluation.error_ranking import (
    evaluate_error_ranking,
)
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, tabicl_classifier

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/error-ranking/cyp3a4-induction/tabicl-logd-ensemble-variance")

DEVICE = "cuda"
FINGERPRINT_SIZE = 2048
N_MODELS = 5
ERROR_MODEL_ESTIMATORS = 500
SEED = 42
THRESHOLD = 0.5

CONFIGURATION = {
    "dataset": "cyp3a4-induction",
    "target": "cyp_label",
    "model": "tabicl",
    "encoding": "chemprop-v2-logd",
    "model_version": CLASSIFIER_VERSION,
    "uncertainty_method": "ensemble-variance",
    "calibration": "next-fold",
    "device": DEVICE,
    "seed": SEED,
    "threshold": THRESHOLD,
}

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = chemprop_v2_logd(data["smiles"])
    folds = sorted(data["fold"].unique())
    predictions = []

    for index, test_fold in enumerate(folds):
        calibration_fold = folds[(index + 1) % len(folds)]
        train = ~data["fold"].isin([calibration_fold, test_fold])
        calibration = data["fold"] == calibration_fold
        test = data["fold"] == test_fold

        calibration_probabilities = []
        test_probabilities = []
        for ensemble_seed in range(SEED, SEED + N_MODELS):
            model = tabicl_classifier(device=DEVICE, random_state=ensemble_seed)
            model.fit(features[train], data.loc[train, "cyp_label"])
            calibration_probabilities.append(model.predict_proba(features[calibration])[:, 1])
            test_probabilities.append(model.predict_proba(features[test])[:, 1])

        calibration_members = np.stack(calibration_probabilities)
        test_members = np.stack(test_probabilities)
        calibration_predictions = calibration_members.mean(axis=0)
        probabilities = test_members.mean(axis=0)
        calibration_variance = calibration_members.var(axis=0)
        test_variance = test_members.var(axis=0)
        uncertainty = test_variance

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["calibration_fold"] = calibration_fold
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = probabilities
        fold_predictions["uncertainty"] = uncertainty
        fold_predictions["uncertainty_method"] = "ensemble-variance"
        fold_predictions["configuration"] = "tabicl-logd-ensemble-variance"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_error_ranking(prediction_table, threshold=THRESHOLD)
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.to_string(index=False))
