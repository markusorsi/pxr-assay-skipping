"""Evaluate an error model for random forest with ecfp4 on CYP induction."""

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ddi_toolbox.encoding.ecfp4 import ecfp4
from ddi_toolbox.evaluation.error_ranking import evaluate_error_ranking
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/error-ranking/cyp3a4-induction/rf-ecfp4-error-model")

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
    "uncertainty_method": "error-model",
    "error_model": "rf",
    "error_model_inputs": [
        "prediction",
        "probability",
        "tanimoto-distance",
        "ensemble-variance",
    ],
    "error_model_target": "absolute-probabilistic-error",
    "error_model_n_estimators": N_ESTIMATORS,
    "calibration": "next-fold",
    "seed": SEED,
    "threshold": THRESHOLD,
}


def probability_uncertainty(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return maximum uncertainty at a positive-class probability of 0.5."""
    return 1.0 - np.abs(2.0 * probabilities - 1.0)


def ensemble_variance(
    model: RandomForestClassifier,
    features: NDArray[np.int_],
) -> NDArray[np.float64]:
    """Calculate variance across the forest's individual tree probabilities."""
    probabilities = np.stack(
        [estimator.predict_proba(features)[:, 1] for estimator in model.estimators_]
    )
    return cast(NDArray[np.float64], probabilities.var(axis=0))


def tanimoto_distance(
    reference: NDArray[np.int_],
    queries: NDArray[np.int_],
) -> NDArray[np.float64]:
    """Return each query's Tanimoto distance to its nearest reference fingerprint."""
    intersections = queries @ reference.T
    unions = queries.sum(axis=1, keepdims=True) + reference.sum(axis=1) - intersections
    similarities = np.divide(
        intersections,
        unions,
        out=np.zeros_like(intersections, dtype=float),
        where=unions != 0,
    )
    return cast(NDArray[np.float64], 1.0 - similarities.max(axis=1))


if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = ecfp4(data["smiles"], size=FINGERPRINT_SIZE)
    folds = sorted(data["fold"].unique())
    predictions = []

    for index, test_fold in enumerate(folds):
        calibration_fold = folds[(index + 1) % len(folds)]
        train = ~data["fold"].isin([calibration_fold, test_fold])
        calibration = data["fold"] == calibration_fold
        test = data["fold"] == test_fold

        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(features[train], data.loc[train, "cyp_label"])

        calibration_probabilities = model.predict_proba(features[calibration])[:, 1]
        test_probabilities = model.predict_proba(features[test])[:, 1]
        calibration_probability = probability_uncertainty(calibration_probabilities)
        test_probability = probability_uncertainty(test_probabilities)
        calibration_distance = tanimoto_distance(features[train], features[calibration])
        test_distance = tanimoto_distance(features[train], features[test])
        calibration_variance = ensemble_variance(model, features[calibration])
        test_variance = ensemble_variance(model, features[test])

        error_model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            random_state=SEED,
            n_jobs=-1,
        )
        error_model.fit(
            np.column_stack(
                [
                    calibration_probabilities,
                    calibration_probability,
                    calibration_distance,
                    calibration_variance,
                ]
            ),
            np.abs(data.loc[calibration, "cyp_label"] - calibration_probabilities),
        )
        predicted_errors = error_model.predict(
            np.column_stack([test_probabilities, test_probability, test_distance, test_variance])
        )

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["calibration_fold"] = calibration_fold
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = test_probabilities
        fold_predictions["uncertainty"] = predicted_errors
        fold_predictions["uncertainty_method"] = "error-model"
        fold_predictions["configuration"] = "rf-ecfp4-error-model"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_error_ranking(prediction_table, threshold=THRESHOLD)
    save_results(OUTPUT_DIR, prediction_table, metrics, CONFIGURATION)
    print(metrics.to_string(index=False))
