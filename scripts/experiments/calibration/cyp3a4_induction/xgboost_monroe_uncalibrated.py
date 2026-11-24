"""Evaluate uncalibrated calibration for this benchmark configuration."""

from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from ddi_toolbox.encoding.monroe import monroe
from ddi_toolbox.evaluation.calibration import (
    calibrate_probabilities,
    evaluate_calibration,
    reliability_table,
)
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/calibration/cyp3a4-induction/xgboost-monroe-uncalibrated")

N_ESTIMATORS = 500
LEARNING_RATE = 0.05
MAX_DEPTH = 6
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
CALIBRATION_METHOD = "uncalibrated"
N_BINS = 10
SEED = 42

CONFIGURATION = {
    "dataset": "cyp3a4-induction",
    "target": "cyp_label",
    "model": "xgboost",
    "encoding": "monroe",
    "n_estimators": N_ESTIMATORS,
    "learning_rate": LEARNING_RATE,
    "max_depth": MAX_DEPTH,
    "subsample": SUBSAMPLE,
    "colsample_bytree": COLSAMPLE_BYTREE,
    "calibration": "next-fold",
    "calibration_method": CALIBRATION_METHOD,
    "n_bins": N_BINS,
    "seed": SEED,
}

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = monroe(data["smiles"])
    folds = sorted(data["fold"].unique())
    predictions = []

    for index, test_fold in enumerate(folds):
        calibration_fold = folds[(index + 1) % len(folds)]
        train = ~data["fold"].isin([calibration_fold, test_fold])
        calibration = data["fold"] == calibration_fold
        test = data["fold"] == test_fold

        model = XGBClassifier(
            n_estimators=N_ESTIMATORS,
            learning_rate=LEARNING_RATE,
            max_depth=MAX_DEPTH,
            subsample=SUBSAMPLE,
            colsample_bytree=COLSAMPLE_BYTREE,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        )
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
        fold_predictions["configuration"] = "xgboost-monroe-uncalibrated"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_calibration(prediction_table, n_bins=N_BINS)
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    reliability_table(prediction_table, n_bins=N_BINS).to_csv(
        OUTPUT_DIR / "reliability.csv", index=False
    )
    print(metrics.loc[metrics["fold"] == "overall"].to_string(index=False))
