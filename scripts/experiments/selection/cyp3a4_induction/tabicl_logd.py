"""Evaluate CYP3A4 liability flags on temporal and Genentech holdouts."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH, chemprop_v2_logd
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, MODEL_DIR, tabicl_classifier

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
DATES_PATH = Path("data/processed/metadata/cyp3a4-induction-dates.csv")
EXTERNAL_PATH = Path("data/ml_ready/external/gred-cyp3a4-induction.csv")
OUTPUT = Path("results/selection")
THRESHOLDS = (0.50, 0.70, 0.90)
SEED = 42


def evaluate_flags(predictions: pd.DataFrame) -> pd.DataFrame:
    """Score positive flags against labels on the entire test set."""
    if predictions.empty or not predictions["y_true"].isin([0, 1]).all():
        raise ValueError("Expected nonempty binary test labels")
    if not predictions["y_pred"].between(0, 1).all() or not predictions["smiles"].is_unique:
        raise ValueError("Expected one finite probability per parent molecule")
    rows = []
    for threshold in THRESHOLDS:
        flags = predictions["y_pred"] >= threshold
        tn, fp, fn, tp = confusion_matrix(predictions["y_true"], flags, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": threshold,
                "n": len(predictions),
                "n_actives": int(tp + fn),
                "n_flagged": int(tp + fp),
                "flag_rate": float(flags.mean()),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": float(tp / (tp + fp)) if tp + fp else np.nan,
                "recall_sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
                "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    data = pd.read_csv(DATA_PATH).drop(columns="fold")
    dates = pd.read_csv(DATES_PATH, usecols=["compound_id", "registration_date"])
    dates = dates.loc[dates["compound_id"].isin(data["compound_id"])]
    dates["registration_date"] = pd.to_datetime(dates["registration_date"], format="%Y-%m-%d")
    data = data.merge(dates, on="compound_id", how="left", validate="one_to_one")
    if data["registration_date"].isna().any():
        raise ValueError("Registration dates must cover every internal CYP3A4 compound")
    external = pd.read_csv(EXTERNAL_PATH)
    if not data["smiles"].is_unique or not external["smiles"].is_unique:
        raise ValueError("Expected unique parent molecules in both datasets")
    external_n = len(external)
    historical_smiles = data.loc[data["registration_date"].dt.year < 2026, "smiles"]
    external = external.loc[~external["smiles"].isin(historical_smiles)].copy()
    if external.empty:
        raise ValueError("No Genentech compounds remain after excluding training overlaps")

    outputs = [
        OUTPUT / dataset / f"tabicl-logd-{period}-full"
        for dataset, period in (
            ("cyp3a4-induction", "2026"),
            ("cyp3a4-induction", "2025-2026"),
            ("gred-cyp3a4-induction", "2026"),
        )
    ]
    if any(path.exists() for path in outputs):
        raise FileExistsError("A CYP3A4 flagging output already exists")
    for year in (2026, 2025):
        train = data["registration_date"].dt.year < year
        if not train.any() or train.all() or data.loc[train, "cyp_label"].nunique() != 2:
            raise ValueError(f"Invalid pre-{year} training or temporal test population")
        print(
            f"{year}: train={train.sum()}, test={(~train).sum()}, "
            f"test actives={data.loc[~train, 'cyp_label'].sum()}",
            flush=True,
        )

    torch.set_num_threads(args.threads)
    features = chemprop_v2_logd(data["smiles"], device=args.device)
    external_features = chemprop_v2_logd(external["smiles"], device=args.device)
    hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            DATA_PATH,
            EXTERNAL_PATH,
            DATES_PATH,
            CHECKPOINT_PATH,
            MODEL_DIR / CLASSIFIER_VERSION,
            Path(__file__),
        )
    }
    for year in (2026, 2025):
        train = data["registration_date"].dt.year < year
        period = "2026" if year == 2026 else "2025-2026"
        name = f"tabicl-logd-{period}-full"
        model = tabicl_classifier(device=args.device, random_state=SEED)
        model.set_params(allow_auto_download=False)
        model.fit(features[train], data.loc[train, "cyp_label"])
        populations = {"cyp3a4-induction": (data.loc[~train], features[~train])}
        if year == 2026:
            populations["gred-cyp3a4-induction"] = (external, external_features)
        for dataset, (test, test_features) in populations.items():
            predictions = test[["compound_id", "smiles", "cyp_label"]].rename(
                columns={"cyp_label": "y_true"}
            )
            predictions["y_pred"] = model.predict_proba(test_features)[:, 1]
            predictions["configuration"], predictions["seed"] = name, SEED
            metrics = evaluate_flags(predictions)
            configuration = {
                "dataset": dataset,
                "model": "tabicl",
                "encoding": "chemprop-v2-logd",
                "model_version": CLASSIFIER_VERSION,
                "holdout_year": year,
                "holdout": "registration year, not assay measurement year",
                "training": "all pre-holdout CYP3A4 compounds",
                "n_train": int(train.sum()),
                "n_test": len(test),
                "n_test_actives": int(test["cyp_label"].sum()),
                "external_training_overlaps_removed": external_n - len(external),
                "thresholds": THRESHOLDS,
                "probability_calibration": "none",
                "conformal": "none",
                "external_predictor": "same fitted model as the internal 2026 holdout",
                "encoder": (
                    "frozen logD encoder; internal endpoint parents excluded, gRED not excluded"
                ),
                "seed": SEED,
                "device": args.device,
                "threads": args.threads,
                "sha256": hashes,
            }
            output = OUTPUT / dataset / name
            save_results(output, predictions, metrics, configuration)
            split = data[["compound_id", "smiles", "registration_date"]].copy()
            split["role"] = np.where(train, "train", "temporal-test")
            if dataset == "gred-cyp3a4-induction":
                split = pd.concat(
                    [split, external[["compound_id", "smiles"]].assign(role="external-test")],
                    ignore_index=True,
                )
            split.to_csv(output / "split.csv", index=False)
            print(f"\n{dataset} / {period}\n{metrics.to_string(index=False)}", flush=True)
