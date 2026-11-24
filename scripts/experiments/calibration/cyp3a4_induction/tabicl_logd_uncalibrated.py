"""Evaluate uncalibrated calibration for this benchmark configuration."""

from pathlib import Path

import pandas as pd

from ddi_toolbox.encoding.chemprop_v2_logd import chemprop_v2_logd
from ddi_toolbox.evaluation.calibration import (
    calibrate_probabilities,
    evaluate_calibration,
    reliability_table,
)
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, tabicl_classifier

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/calibration/cyp3a4-induction/tabicl-logd-uncalibrated")

DEVICE = "cuda"
CALIBRATION_METHOD = "uncalibrated"
N_BINS = 10
SEED = 42

CONFIGURATION = {
    "dataset": "cyp3a4-induction",
    "target": "cyp_label",
    "model": "tabicl",
    "encoding": "chemprop-v2-logd",
    "model_version": CLASSIFIER_VERSION,
    "calibration": "next-fold",
    "calibration_method": CALIBRATION_METHOD,
    "n_bins": N_BINS,
    "device": DEVICE,
    "seed": SEED,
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

        model = tabicl_classifier(device=DEVICE, random_state=SEED)
        model.fit(features[train], data.loc[train, "cyp_label"])
        calibration_probabilities = model.predict_proba(features[calibration])[:, 1]
        test_probabilities = model.predict_proba(features[test])[:, 1]
        calibrated = calibrate_probabilities(
            calibration_probabilities,
            data.loc[calibration, "cyp_label"].to_numpy(dtype=int),
            test_probabilities,
            methods=(CALIBRATION_METHOD,),
        )
        probabilities = calibrated[CALIBRATION_METHOD]

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["calibration_fold"] = calibration_fold
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred_uncalibrated"] = test_probabilities
        fold_predictions["y_pred"] = probabilities
        fold_predictions["calibration_method"] = CALIBRATION_METHOD
        fold_predictions["configuration"] = "tabicl-logd-uncalibrated"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_calibration(prediction_table, n_bins=N_BINS)
    CONFIGURATION["n_features"] = features.shape[1]
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    reliability_table(prediction_table, n_bins=N_BINS).to_csv(
        OUTPUT_DIR / "reliability.csv", index=False
    )
    print(metrics.loc[metrics["fold"] == "overall"].to_string(index=False))
