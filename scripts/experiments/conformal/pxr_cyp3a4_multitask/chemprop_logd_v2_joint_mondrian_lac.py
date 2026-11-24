"""Evaluate mondrian-lac sets on de novo joint-model endpoint marginals."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ddi_toolbox.evaluation.conformal import evaluate_conformal, prediction_sets
from ddi_toolbox.evaluation.results import save_results

NAME = "chemprop-logd-v2-joint"
INPUT_DIR = Path("results/_predictions") / NAME
ENDPOINTS = {"internal-pxr": "pxr", "cyp3a4-induction": "cyp3a4_induction"}
SEED = 42
METHOD = "mondrian-lac"
ALPHAS = (0.20, 0.10, 0.05)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    input_dir = INPUT_DIR.with_name(NAME + "-smoke") if args.smoke else INPUT_DIR
    folds = range(1) if args.smoke else range(7)
    tables = []
    for fold in folds:
        path = input_dir / f"fold-{fold}.csv"
        table = pd.read_csv(path)
        if (
            not table["test_fold"].eq(fold).all()
            or not table["calibration_fold"].eq((fold + 1) % 7).all()
        ):
            raise ValueError(f"Inconsistent fold metadata: {path}")
        tables.append(table)
    data = pd.concat(tables, ignore_index=True)
    source = json.loads((input_dir / "fold-0.json").read_text())
    if source["smoke"] != args.smoke:
        raise ValueError("Smoke and full predictions must not be mixed")
    source = {
        key: value for key, value in source.items() if key not in {"test_fold", "calibration_fold"}
    }
    for endpoint, task in ENDPOINTS.items():
        task_data = data.loc[data["task"] == task]
        predictions = []
        for fold in folds:
            rotation = task_data.loc[task_data["test_fold"] == fold]
            calibration = rotation.loc[rotation["role"] == "calibration"]
            test = rotation.loc[rotation["role"] == "test"]
            probabilities = test["y_pred"].to_numpy(float)
            for alpha in ALPHAS:
                sets = prediction_sets(
                    calibration["y_pred"].to_numpy(float),
                    calibration["y_true"].to_numpy(int),
                    probabilities,
                    alpha=alpha,
                    method=METHOD,
                )
                table = test[
                    ["compound_id", "smiles", "fold", "calibration_fold", "y_true", "seed"]
                ].copy()
                table["y_pred"] = probabilities
                table["contains_0"] = sets[:, 0]
                table["contains_1"] = sets[:, 1]
                table["alpha"] = alpha
                table["conformal_method"] = METHOD
                table["configuration"] = f"{NAME}-{METHOD}"
                predictions.append(table)
        prediction_table = pd.concat(predictions, ignore_index=True)
        configuration = {
            **source,
            "dataset": endpoint,
            "task": task,
            "seed": SEED,
            "conformal_method": METHOD,
            "alphas": ALPHAS,
            "n_models": 1,
            "prediction_source": str(input_dir),
        }
        output = Path("results/conformal") / endpoint / f"{NAME}-{METHOD}"
        if args.smoke:
            output = output.with_name(output.name + "-smoke")
        metrics = evaluate_conformal(prediction_table)
        save_results(output, prediction_table, metrics, configuration)
        print(metrics.loc[metrics["fold"] == "overall"].to_string(index=False))
