"""Evaluate full-history PXR probability skipping on temporal or matched gRED holdouts."""

import argparse
import hashlib
import os
from pathlib import Path

import pandas as pd
import torch
from scripts.experiments.selection.internal_pxr.tabicl_logd import (
    EXTERNAL_PATH,
    check_reference_predictions,
    load_external_reference,
)

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH, chemprop_v2_logd
from ddi_toolbox.evaluation.results import save_results
from ddi_toolbox.evaluation.selection import evaluate_selection, selection_decisions
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, MODEL_DIR, tabicl_classifier

DATA_PATH = Path("data/ml_ready/internal-pxr.csv")
DATES_PATH = Path("data/processed/metadata/internal-pxr-dates.csv")
SEED = 42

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
    year = args.holdout_year
    period = "2025-2026" if year == 2025 else "2026"
    configuration_name = f"tabicl-logd-{period}-full"
    reference = Path("results/selection/internal-pxr") / configuration_name
    dataset = "gred-pxr" if args.test_set == "gred" else "internal-pxr"
    output_dir = Path("results/selection") / dataset / configuration_name
    if output_dir.exists():
        raise FileExistsError(output_dir)
    torch.set_num_threads(args.threads)

    data = pd.read_csv(DATA_PATH).drop(columns="fold")
    dates = pd.read_csv(DATES_PATH, usecols=["compound_id", "registration_date"])
    dates["registration_date"] = pd.to_datetime(dates["registration_date"], format="%Y-%m-%d")
    data = data.merge(dates, on="compound_id", how="left", validate="one_to_one")
    if data["registration_date"].isna().any() or not data["smiles"].is_unique:
        raise ValueError("Expected unique parent molecules with registration dates")
    train = data["registration_date"].dt.year < year
    test = ~train
    if args.test_set == "gred":
        data = load_external_reference(reference)
        train, test = data["role"].eq("train"), data["role"].eq("external")
    print(
        f"Train={train.sum()}, test={test.sum()}, test actives={data.loc[test, 'pxr_label'].sum()}",
        flush=True,
    )
    features = chemprop_v2_logd(data["smiles"])
    model = tabicl_classifier(device=args.device, random_state=SEED)
    model.set_params(allow_auto_download=False)
    model.fit(features[train], data.loc[train, "pxr_label"])
    if args.test_set == "gred":
        original_test = data["role"].eq("test")
        check_reference_predictions(
            data.loc[original_test, "smiles"],
            model.predict_proba(features[original_test])[:, 1],
            pd.read_csv(reference / "heldout_predictions.csv"),
        )
    heldout = data.loc[test, ["compound_id", "smiles", "registration_date"]].copy()
    heldout["y_pred"] = model.predict_proba(features[test])[:, 1]
    heldout["configuration"], heldout["seed"] = configuration_name, SEED
    decisions = selection_decisions(heldout)
    decisions = decisions.merge(
        data.loc[test, ["smiles", "pxr_label"]].rename(columns={"pxr_label": "y_true"}),
        on="smiles",
        validate="many_to_one",
    )
    metrics = evaluate_selection(decisions)
    configuration = {
        "dataset": dataset,
        "test_set": args.test_set,
        "reference_setup": str(reference) if args.test_set == "gred" else None,
        "model": "tabicl",
        "encoding": "chemprop-v2-logd",
        "model_version": CLASSIFIER_VERSION,
        "holdout_year": year,
        "holdout": "registration year, not assay measurement year",
        "training": "all pre-holdout compounds; no calibration subset",
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "n_test_actives": int(data.loc[test, "pxr_label"].sum()),
        "model_fits": 1,
        "probability_calibration": "none",
        "conformal": "none",
        "seed": SEED,
        "device": args.device,
        "threads": args.threads,
        "encoder": "frozen logD encoder; internal endpoint parents excluded, gRED not excluded",
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                DATA_PATH,
                DATES_PATH,
                CHECKPOINT_PATH,
                MODEL_DIR / CLASSIFIER_VERSION,
                Path(__file__),
                *(
                    (EXTERNAL_PATH, reference / "split.csv", reference / "heldout_predictions.csv")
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
    split = data[["compound_id", "smiles", "registration_date"]].copy()
    split["role"] = "reference-test"
    split.loc[train, "role"] = "train"
    split.loc[test, "role"] = "test"
    split.to_csv(output_dir / "split.csv", index=False)
    print(metrics.to_string(index=False), flush=True)
