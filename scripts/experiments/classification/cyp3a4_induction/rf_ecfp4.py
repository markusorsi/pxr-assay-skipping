"""Evaluate random forest with ecfp4 on CYP3A4 induction."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ddi_toolbox.encoding.ecfp4 import ecfp4
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/cyp3a4-induction/rf-ecfp4")

FINGERPRINT_SIZE = 2048
N_ESTIMATORS = 500
SEED = 42
THRESHOLD = 0.5

CONFIGURATION = {
    "dataset": "cyp3a4-induction",
    "target": "cyp_label",
    "model": "rf",
    "encoding": "ecfp4",
    "encoding_parameters": {"radius": 2, "size": FINGERPRINT_SIZE},
    "n_estimators": N_ESTIMATORS,
    "class_weight": "balanced",
    "seed": SEED,
    "threshold": THRESHOLD,
}

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = ecfp4(data["smiles"], size=FINGERPRINT_SIZE)
    predictions = []

    for fold in sorted(data["fold"].unique()):
        train = data["fold"] != fold
        test = data["fold"] == fold

        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(features[train], data.loc[train, "cyp_label"])

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = model.predict_proba(features[test])[:, 1]
        fold_predictions["configuration"] = "rf-ecfp4"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_classification(prediction_table, threshold=THRESHOLD)
    CONFIGURATION["n_features"] = features.shape[1]
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.to_string(index=False))
