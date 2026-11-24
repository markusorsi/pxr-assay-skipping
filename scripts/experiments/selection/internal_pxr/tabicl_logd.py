"""Evaluate fixed-split conformal PXR skipping on temporal or matched gRED holdouts."""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scripts.data.create_folds import SIMILARITY_CUTOFF, assign_folds, butina_clusters

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH, chemprop_v2_logd
from ddi_toolbox.evaluation.conformal import CONFORMAL_METHODS, prediction_sets
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.evaluation.selection import evaluate_selection
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, MODEL_DIR, tabicl_classifier

DATA_PATH = Path("data/ml_ready/internal-pxr.csv")
DATES_PATH = Path("data/processed/metadata/internal-pxr-dates.csv")
EXTERNAL_PATH = Path("data/ml_ready/external/gred-pxr.csv")
ALPHAS = (0.1, 0.05)
TRAIN_FOLDS = (0, 1, 2, 3, 4)
CALIBRATION_FOLDS = (5, 6)
SEED = 42


def load_external_reference(reference: Path) -> pd.DataFrame:
    """Reuse a saved internal split, then append label-unseen gRED compounds."""
    configuration = json.loads((reference / "configuration.json").read_text())
    for path in (DATA_PATH, CHECKPOINT_PATH, MODEL_DIR / CLASSIFIER_VERSION):
        if hashlib.sha256(path.read_bytes()).hexdigest() != configuration["sha256"][str(path)]:
            raise ValueError(f"Reference input changed: {path}")
    internal = pd.read_csv(DATA_PATH)
    split = pd.read_csv(reference / "split.csv")
    # Compare dates directly so saved runs remain usable after export normalization.
    dates = pd.read_csv(DATES_PATH).set_index("compound_id")["registration_date"]
    current = pd.to_datetime(split["compound_id"].map(dates))
    saved = pd.to_datetime(split["registration_date"])
    if current.isna().any() or not current.equals(saved):
        raise ValueError("Reference registration dates changed")
    data = split.merge(internal[["smiles", "pxr_label"]], on="smiles", validate="one_to_one")
    if len(data) != len(internal):
        raise ValueError("Reference split must contain every internal compound")
    external = pd.read_csv(EXTERNAL_PATH)
    if not external["smiles"].is_unique or not external["pxr_label"].isin([0, 1]).all():
        raise ValueError("Expected unique gRED parents with binary PXR labels")
    overlap = external["smiles"].isin(internal["smiles"])
    print(f"Excluded {overlap.sum()} gRED parents present in internal PXR", flush=True)
    external = external.loc[~overlap].assign(role="external", fold=-2)
    if external.empty:
        raise ValueError("No independent gRED PXR compounds remain")
    return pd.concat([data, external], ignore_index=True)


def check_reference_predictions(
    smiles: pd.Series, probabilities: np.ndarray, saved: pd.DataFrame
) -> None:
    """Stop if the refitted predictor does not reproduce its temporal reference."""
    expected = saved.drop_duplicates("smiles").set_index("smiles").loc[smiles, "y_pred"]
    np.testing.assert_allclose(probabilities, expected, rtol=1e-5, atol=1e-7)


def load_data(holdout_year: int) -> pd.DataFrame:
    """Attach registration dates, constructing folds from pre-holdout data only."""
    data = pd.read_csv(DATA_PATH).drop(columns="fold")
    dates = pd.read_csv(DATES_PATH, usecols=["compound_id", "registration_date"])
    dates["registration_date"] = pd.to_datetime(dates["registration_date"], format="%Y-%m-%d")
    data = data.merge(dates, on="compound_id", how="left", validate="one_to_one")
    if data["registration_date"].isna().any() or not data["smiles"].is_unique:
        raise ValueError("Expected unique parent molecules with registration dates")
    data["registration_year"] = data["registration_date"].dt.year
    development = data.loc[data["registration_year"] < holdout_year]
    smiles = sorted(development["smiles"])
    dimensions = {
        "pxr": set(smiles),
        "pxr-positive": set(development.loc[development["pxr_label"] == 1, "smiles"]),
    }
    assignments = assign_folds(smiles, butina_clusters(smiles), dimensions)
    data["fold"] = data["smiles"].map(assignments).fillna(-1).astype(int)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-year", type=int, choices=(2025, 2026), default=2026)
    parser.add_argument("--test-set", choices=("temporal", "gred"), default="temporal")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.test_set == "gred" and args.holdout_year != 2026:
        parser.error("gRED uses the pre-2026 reference fit")
    period = "2025-2026" if args.holdout_year == 2025 else "2026"
    reference = Path(f"results/selection/internal-pxr/tabicl-logd-{period}")
    dataset = "gred-pxr" if args.test_set == "gred" else "internal-pxr"
    output_dir = Path(f"results/selection/{dataset}/tabicl-logd-{period}")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    torch.set_num_threads(args.threads)
    data = (
        load_external_reference(reference)
        if args.test_set == "gred"
        else load_data(args.holdout_year)
    )
    test = (
        data["role"].eq("external")
        if args.test_set == "gred"
        else data["registration_year"] >= args.holdout_year
    )
    if args.test_set == "temporal" and not ((data["fold"] >= 0) | test).all():
        raise ValueError("Unexpected registration years or folds")
    train = data["fold"].isin(TRAIN_FOLDS)
    calibration = data["fold"].isin(CALIBRATION_FOLDS)
    assert not (train & calibration).any() and not ((train | calibration) & test).any()
    print(f"Train={train.sum()}, calibration={calibration.sum()}, test={test.sum()}", flush=True)
    features = chemprop_v2_logd(data["smiles"])
    model = tabicl_classifier(device=args.device, random_state=SEED)
    model.set_params(allow_auto_download=False)
    model.fit(features[train], data.loc[train, "pxr_label"])
    calibration_probabilities = model.predict_proba(features[calibration])[:, 1]
    if args.test_set == "gred":
        saved = pd.read_csv(reference / "calibration_predictions.csv")
        check_reference_predictions(
            data.loc[calibration, "smiles"], calibration_probabilities, saved
        )
        saved = saved.set_index("smiles").loc[data.loc[calibration, "smiles"]]
        np.testing.assert_array_equal(saved["pxr_label"], data.loc[calibration, "pxr_label"])
        calibration_probabilities = saved["y_pred"].to_numpy()
    probabilities = model.predict_proba(features[test])[:, 1]
    calibration_labels = data.loc[calibration, "pxr_label"].to_numpy(int)
    predictions, metric_tables = [], []
    for method, alpha in product(CONFORMAL_METHODS, ALPHAS):
        sets = prediction_sets(
            calibration_probabilities,
            calibration_labels,
            probabilities,
            alpha=alpha,
            method=method,
        )
        heldout = data.loc[
            test, ["compound_id", "smiles", "registration_date", "registration_year"]
        ].copy()
        heldout["y_pred"] = probabilities
        heldout["contains_0"], heldout["contains_1"] = sets[:, 0], sets[:, 1]
        heldout["conformal_method"], heldout["alpha"] = method, alpha
        heldout["configuration"], heldout["seed"] = f"tabicl-logd-{period}", SEED
        skip = heldout["contains_0"] & ~heldout["contains_1"]
        decisions = heldout.assign(
            policy="inactive-singleton", decision=skip.map({True: "skip", False: "test"})
        )
        # Reveal measurements only after every skipping decision is fixed.
        decisions = decisions.merge(
            data.loc[test, ["smiles", "pxr_label"]].rename(columns={"pxr_label": "y_true"}),
            on="smiles",
            validate="one_to_one",
        )
        metric_tables.append(
            evaluate_selection(decisions).assign(conformal_method=method, alpha=alpha)
        )
        predictions.append(decisions)
    decisions = pd.concat(predictions, ignore_index=True)
    metrics = pd.concat(metric_tables, ignore_index=True)
    configuration = {
        "dataset": dataset,
        "target": "pxr_label",
        "model": "tabicl",
        "encoding": "chemprop-v2-logd",
        "model_version": CLASSIFIER_VERSION,
        "holdout": "compound registration year, not assay measurement year",
        "holdout_year": args.holdout_year,
        "model_fits": 1,
        "train_folds": TRAIN_FOLDS,
        "calibration_folds": CALIBRATION_FOLDS,
        "evaluation": f"entire {args.test_set} holdout; fixed split, no rotations",
        "reference_setup": str(reference) if args.test_set == "gred" else None,
        "fold_construction": f"pre-{args.holdout_year} PXR only; existing global folds discarded",
        "butina_similarity_cutoff": SIMILARITY_CUTOFF,
        "n_test": int(test.sum()),
        "n_train": int(train.sum()),
        "n_calibration": int(calibration.sum()),
        "n_test_actives": int(data.loc[test, "pxr_label"].sum()),
        "probability_calibration": "none",
        "conformal_methods": CONFORMAL_METHODS,
        "alphas": ALPHAS,
        "encoder": "frozen logD encoder; internal endpoint parents excluded, gRED not excluded",
        "device": args.device,
        "threads": args.threads,
        "seed": SEED,
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                DATA_PATH,
                DATES_PATH,
                CHECKPOINT_PATH,
                MODEL_DIR / CLASSIFIER_VERSION,
                Path(__file__),
                *(
                    (
                        EXTERNAL_PATH,
                        reference / "split.csv",
                        reference / "calibration_predictions.csv",
                    )
                    if args.test_set == "gred"
                    else ()
                ),
            )
        },
    }
    save_results(output_dir, decisions, metrics, configuration)
    decisions.drop(columns=["policy", "decision"]).drop_duplicates().to_csv(
        output_dir / "heldout_predictions.csv", index=False
    )
    data.loc[calibration, ["compound_id", "smiles", "fold", "pxr_label"]].assign(
        y_pred=calibration_probabilities
    ).to_csv(output_dir / "calibration_predictions.csv", index=False)
    split = data[["compound_id", "smiles", "registration_date", "registration_year", "fold"]].copy()
    split["role"] = "reference-test" if args.test_set == "gred" else "test"
    split.loc[test, "role"] = "test"
    split.loc[train, "role"] = "train"
    split.loc[calibration, "role"] = "calibration"
    split.to_csv(output_dir / "split.csv", index=False)
    print(metrics.to_string(index=False), flush=True)
