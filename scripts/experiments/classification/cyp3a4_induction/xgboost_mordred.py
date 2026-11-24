"""Evaluate XGBoost with mordred on CYP3A4 induction."""

from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from ddi_toolbox.encoding.mordred import mordred
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/cyp3a4-induction/xgboost-mordred")

N_ESTIMATORS = 500
LEARNING_RATE = 0.05
MAX_DEPTH = 6
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
SEED = 42
THRESHOLD = 0.5

CONFIGURATION = {
    "dataset": "cyp3a4-induction",
    "target": "cyp_label",
    "model": "xgboost",
    "encoding": "mordred",
    "encoding_parameters": {
        "ignore_3d": True,
        "remove_invalid": True,
        "remove_zero_variance": True,
    },
    "n_estimators": N_ESTIMATORS,
    "learning_rate": LEARNING_RATE,
    "max_depth": MAX_DEPTH,
    "subsample": SUBSAMPLE,
    "colsample_bytree": COLSAMPLE_BYTREE,
    "seed": SEED,
    "threshold": THRESHOLD,
}

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = mordred(data["smiles"]).to_numpy(dtype=float)
    predictions = []

    for fold in sorted(data["fold"].unique()):
        train = data["fold"] != fold
        test = data["fold"] == fold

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

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = model.predict_proba(features[test])[:, 1]
        fold_predictions["configuration"] = "xgboost-mordred"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_classification(prediction_table, threshold=THRESHOLD)
    CONFIGURATION["n_features"] = features.shape[1]
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.to_string(index=False))
