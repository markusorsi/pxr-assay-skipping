"""Evaluate TabICL with frozen KERMT v2 embeddings on CYP3A4 induction."""

from pathlib import Path

import pandas as pd

from ddi_toolbox.encoding.kermt import BUNDLE_REVISION, SOURCE_REVISION, kermt
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, tabicl_classifier

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/cyp3a4-induction/tabicl-kermt-v2")

DEVICE = "cuda"
BATCH_SIZE = 32
SEED = 42
THRESHOLD = 0.5

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = kermt(data["smiles"], device=DEVICE, batch_size=BATCH_SIZE)
    predictions = []

    for fold in sorted(data["fold"].unique()):
        train = data["fold"] != fold
        test = data["fold"] == fold
        model = tabicl_classifier(device=DEVICE, random_state=SEED)
        model.fit(features[train], data.loc[train, "cyp_label"])

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = model.predict_proba(features[test])[:, 1]
        fold_predictions["configuration"] = "tabicl-kermt-v2"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_classification(prediction_table, threshold=THRESHOLD)
    configuration = {
        "dataset": "cyp3a4-induction",
        "target": "cyp_label",
        "model": "tabicl",
        "model_version": CLASSIFIER_VERSION,
        "encoding": "kermt-v2",
        "embedding": "projected-latent-mean",
        "encoder_frozen": True,
        "n_features": features.shape[1],
        "bundle_revision": BUNDLE_REVISION,
        "source_revision": SOURCE_REVISION,
        "featurization": "rdkit",
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.to_string(index=False))
