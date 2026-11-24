"""Evaluate tanimoto-distance for TabICL with logD embeddings on CYP induction."""

from pathlib import Path

import pandas as pd

from ddi_toolbox.encoding.chemprop_v2_logd import chemprop_v2_logd
from ddi_toolbox.encoding.ecfp4 import ecfp4
from ddi_toolbox.evaluation.error_ranking import (
    evaluate_error_ranking,
    tanimoto_distance,
)
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, tabicl_classifier

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/error-ranking/cyp3a4-induction/tabicl-logd-tanimoto-distance")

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
    "uncertainty_method": "tanimoto-distance",
    "calibration": "next-fold",
    "device": DEVICE,
    "seed": SEED,
    "threshold": THRESHOLD,
}

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = chemprop_v2_logd(data["smiles"])
    fingerprints = ecfp4(data["smiles"], size=FINGERPRINT_SIZE)
    folds = sorted(data["fold"].unique())
    predictions = []

    for index, test_fold in enumerate(folds):
        calibration_fold = folds[(index + 1) % len(folds)]
        train = ~data["fold"].isin([calibration_fold, test_fold])
        calibration = data["fold"] == calibration_fold
        test = data["fold"] == test_fold

        model = tabicl_classifier(device=DEVICE, random_state=SEED)
        model.fit(features[train], data.loc[train, "cyp_label"])
        probabilities = model.predict_proba(features[test])[:, 1]
        uncertainty = tanimoto_distance(fingerprints[train], fingerprints[test])

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["calibration_fold"] = calibration_fold
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = probabilities
        fold_predictions["uncertainty"] = uncertainty
        fold_predictions["uncertainty_method"] = "tanimoto-distance"
        fold_predictions["configuration"] = "tabicl-logd-tanimoto-distance"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_error_ranking(prediction_table, threshold=THRESHOLD)
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.to_string(index=False))
