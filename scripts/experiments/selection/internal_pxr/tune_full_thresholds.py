"""Tune PXR skipping thresholds by historical cross-validation for the full-history fits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH, chemprop_v2_logd
from ddi_toolbox.evaluation.selection import evaluate_selection, select_skipping_threshold
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, MODEL_DIR, tabicl_classifier

ROOT = Path("results/selection")
OUTPUT = ROOT / "internal-pxr/tabicl-logd-full-threshold-selection"
DATA = Path("data/ml_ready/internal-pxr.csv")
SEED = 42
MAX_ACTIVE_MISS_RATE = 0.1


def main() -> None:
    """Freeze each historical threshold before applying it to saved full-model predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if OUTPUT.exists() and (not args.resume or (OUTPUT / "configuration.json").exists()):
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(args.threads)
    inputs = {}
    progress = OUTPUT / "progress.json"
    if args.resume:
        previous = json.loads(progress.read_text())
        assert previous["device"] == args.device and previous["threads"] == args.threads
        for path, digest in previous["sha256"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path

    def record(path: Path) -> Path:
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    data = pd.read_csv(record(DATA))[["smiles", "pxr_label"]]
    assert data.smiles.is_unique
    for path in (CHECKPOINT_PATH, MODEL_DIR / CLASSIFIER_VERSION):
        record(path)
    record(Path(__file__))
    OUTPUT.mkdir(parents=True, exist_ok=args.resume)
    settings, histories = {}, []
    for period, cutoff in (("2026", 2026), ("2025-2026", 2025)):
        reference = ROOT / "internal-pxr" / f"tabicl-logd-{period}-full"
        config = json.loads(record(reference / "configuration.json").read_text())
        for path in (DATA, CHECKPOINT_PATH, MODEL_DIR / CLASSIFIER_VERSION):
            assert config["sha256"][str(path)] == inputs[str(path)], path
        full_split = pd.read_csv(record(reference / "split.csv"))
        split = pd.read_csv(record(ROOT / "internal-pxr" / f"tabicl-logd-{period}/split.csv"))
        historical = split.loc[split.fold >= 0].merge(data, on="smiles", validate="one_to_one")
        assert set(historical.smiles) == set(full_split.loc[full_split.role == "train", "smiles"])
        assert len(historical) == config["n_train"]
        assert (pd.to_datetime(historical.registration_date).dt.year < cutoff).all()
        assert sorted(historical.fold.unique()) == list(range(7))
        features = chemprop_v2_logd(historical.smiles)
        historical["y_pred"] = np.nan
        checkpoint = OUTPUT / f"historical_predictions_{period}.csv"
        if args.resume and checkpoint.exists():
            saved = pd.read_csv(checkpoint)
            pd.testing.assert_frame_equal(
                saved[["smiles", "fold"]], historical[["smiles", "fold"]]
            )
            historical["y_pred"] = saved.y_pred
        progress.write_text(json.dumps({
            "device": args.device, "threads": args.threads, "sha256": inputs,
        }, indent=2) + "\n")
        # Refit on the six remaining folds so every historical probability is
        # out-of-fold; the threshold must never be chosen on in-sample predictions.
        for fold in range(7):
            heldout = historical.fold.eq(fold).to_numpy()
            # Resumed runs skip folds already present in the checkpoint.
            if historical.loc[heldout, "y_pred"].notna().all():
                continue
            model = tabicl_classifier(device=args.device, random_state=SEED)
            model.set_params(allow_auto_download=False)
            model.fit(features[~heldout], historical.loc[~heldout, "pxr_label"])
            historical.loc[heldout, "y_pred"] = model.predict_proba(features[heldout])[:, 1]
            historical.rename(columns={"pxr_label": "y_true"}).to_csv(checkpoint, index=False)
            print(f"Pre-{cutoff}: fold {fold + 1}/7 complete", flush=True)
        assert historical.y_pred.notna().all()
        historical = historical.rename(columns={"pxr_label": "y_true"})
        threshold = select_skipping_threshold(
            historical.y_pred.to_numpy(), historical.y_true.to_numpy(), MAX_ACTIVE_MISS_RATE
        )
        histories.append(historical.assign(period=period))
        historical.to_csv(OUTPUT / f"historical_predictions_{period}.csv", index=False)
        settings[period] = {
            "threshold": threshold, "n_history": len(historical),
            "n_history_actives": int(historical.y_true.sum()), "reference": str(reference),
        }
        print(f"Pre-{cutoff}: selected threshold {threshold:.9f}", flush=True)

    # Both thresholds are fixed before loading any temporal or external test outcomes.
    external_split = pd.read_csv(record(ROOT / "gred-pxr/tabicl-logd-calibration/split.csv"))
    external_ids = set(external_split.loc[external_split.role == "test", "smiles"])
    cohorts = []
    for period, config in settings.items():
        temporal = pd.read_csv(record(Path(config["reference"]) / "heldout_predictions.csv"))
        history = histories[list(settings).index(period)]
        assert not set(history.smiles) & set(temporal.smiles)
        cohorts.extend([
            (period, "Historical cross-validation", history),
            (period, f"Roche {period}", temporal),
        ])
    external_reference = ROOT / "gred-pxr/tabicl-logd-2026-full"
    external_config = json.loads(record(external_reference / "configuration.json").read_text())
    full_reference = Path(settings["2026"]["reference"])
    full_config = json.loads((full_reference / "configuration.json").read_text())
    for key in ("n_train", "seed", "model_version"):
        assert external_config[key] == full_config[key], key
    for path, digest in full_config["sha256"].items():
        if not path.endswith(".py"):
            assert external_config["sha256"][path] == digest, path
    external = pd.read_csv(record(external_reference / "heldout_predictions.csv"))
    external = external.loc[external.smiles.isin(external_ids)]
    assert set(external.smiles) == external_ids and len(external) == 812
    assert not set(external.smiles) & set(data.smiles)
    cohorts.append(("2026", "Genentech", external))
    predictions, metrics = [], []
    for period, cohort, frame in cohorts:
        assert frame.smiles.is_unique
        policies = {"p<0.05": 0.05, "p<0.10": 0.1, "p<0.20": 0.2,
                    "tuned": settings[period]["threshold"]}
        for policy, threshold in policies.items():
            decisions = frame[["smiles", "y_pred", "y_true"]].assign(
                policy=policy, decision=np.where(frame.y_pred < threshold, "skip", "test")
            )
            metadata = {"period": period, "cohort": cohort, "threshold": threshold}
            predictions.append(decisions.assign(**metadata))
            metrics.append(evaluate_selection(decisions).assign(**metadata))
    summary = pd.concat(metrics, ignore_index=True)
    summary.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT / "predictions.csv", index=False)
    for path in (Path(__file__), Path("src/ddi_toolbox/evaluation/selection.py")):
        record(path)
    (OUTPUT / "configuration.json").write_text(json.dumps({
        "histories": settings, "max_active_miss_rate": MAX_ACTIVE_MISS_RATE,
        "selection": "pooled out-of-fold probabilities from seven historical chemical folds",
        "objective": "maximize historical skipping while missing at most 10% of historical actives",
        "deployment": "apply threshold unchanged to the existing fit on all historical compounds",
        "external": "same pre-2026 threshold; no Genentech labels used for selection",
        "inequality": "p < threshold", "probability_calibration": "none",
        "model_fits": 14, "seed": SEED, "device": args.device, "threads": args.threads,
        "constraint": "empirical selection target, not a guarantee on subsequent compounds",
        "analysis_status": "additional retrospective analysis after the fixed-rule results",
        "sha256": inputs,
    }, indent=2) + "\n")
    progress.unlink()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
