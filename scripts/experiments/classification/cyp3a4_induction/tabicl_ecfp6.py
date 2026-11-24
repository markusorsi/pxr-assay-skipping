"""Evaluate TabICL with ecfp6 on CYP3A4 induction."""

from pathlib import Path

import pandas as pd

from ddi_toolbox.encoding.ecfp6 import ecfp6
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, tabicl_classifier

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/cyp3a4-induction/tabicl-ecfp6")

FINGERPRINT_SIZE = 2048
DEVICE = "cuda"
SEED = 42
THRESHOLD = 0.5

CONFIGURATION = {
    "dataset": "cyp3a4-induction",
    "target": "cyp_label",
    "model": "tabicl",
    "encoding": "ecfp6",
    "encoding_parameters": {"radius": 3, "size": FINGERPRINT_SIZE},
    "model_version": CLASSIFIER_VERSION,
    "device": DEVICE,
    "seed": SEED,
    "threshold": THRESHOLD,
}

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = ecfp6(data["smiles"], size=FINGERPRINT_SIZE)
    predictions = []

    for fold in sorted(data["fold"].unique()):
        train = data["fold"] != fold
        test = data["fold"] == fold

        model = tabicl_classifier(device=DEVICE, random_state=SEED)
        model.fit(features[train], data.loc[train, "cyp_label"])

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = model.predict_proba(features[test])[:, 1]
        fold_predictions["configuration"] = "tabicl-ecfp6"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_classification(prediction_table, threshold=THRESHOLD)
    CONFIGURATION["n_features"] = features.shape[1]
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.to_string(index=False))
