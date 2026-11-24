"""Evaluate MONDRIAN-LAC conformal sets for this benchmark configuration."""

from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from ddi_toolbox.encoding.monroe import monroe
from ddi_toolbox.evaluation.conformal import evaluate_conformal, prediction_sets
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/conformal/cyp3a4-induction/xgboost-monroe-mondrian-lac")

N_ESTIMATORS = 500
LEARNING_RATE = 0.05
MAX_DEPTH = 6
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
CONFORMAL_METHOD = "mondrian-lac"
ALPHAS = (0.20, 0.10, 0.05)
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
    "conformal_method": CONFORMAL_METHOD,
    "alphas": ALPHAS,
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
        calibration_labels = data.loc[calibration, "cyp_label"].to_numpy(dtype=int)

        for alpha in ALPHAS:
            sets = prediction_sets(
                calibration_probabilities,
                calibration_labels,
                test_probabilities,
                alpha=alpha,
                method=CONFORMAL_METHOD,
            )
            fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
            fold_predictions["calibration_fold"] = calibration_fold
            fold_predictions["y_true"] = data.loc[test, "cyp_label"]
            fold_predictions["y_pred"] = test_probabilities
            fold_predictions["contains_0"] = sets[:, 0]
            fold_predictions["contains_1"] = sets[:, 1]
            fold_predictions["alpha"] = alpha
            fold_predictions["conformal_method"] = CONFORMAL_METHOD
            fold_predictions["configuration"] = "xgboost-monroe-mondrian-lac"
            fold_predictions["seed"] = SEED
            predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_conformal(prediction_table)
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.loc[metrics["fold"] == "overall"].to_string(index=False))
