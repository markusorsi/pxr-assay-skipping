"""Select a PXR threshold on saved historical calibration predictions, then evaluate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ddi_toolbox.evaluation.selection import evaluate_selection, select_skipping_threshold

ROOT = Path("results/selection")
REFERENCE = ROOT / "internal-pxr/tabicl-logd-2026"
EXTERNAL = ROOT / "gred-pxr/tabicl-logd-2026"
EXTERNAL_SPLIT = ROOT / "gred-pxr/tabicl-logd-calibration/split.csv"
OUTPUT = ROOT / "internal-pxr/tabicl-logd-threshold-selection"
MAX_ACTIVE_MISS_RATE = 0.1


def main() -> None:
    """Reuse the 881-compound fit; never use evaluation outcomes to select the rule."""
    inputs = {}

    def read(path: Path) -> pd.DataFrame:
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)

    def configuration(path: Path) -> dict:
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    settings = configuration(REFERENCE / "configuration.json")
    external_settings = configuration(EXTERNAL / "configuration.json")
    for key in ("n_train", "seed", "model_version", "train_folds", "calibration_folds"):
        assert settings[key] == external_settings[key], key
    for path, digest in settings["sha256"].items():
        if not path.endswith(".py"):
            assert external_settings["sha256"][path] == digest, path
    calibration = read(REFERENCE / "calibration_predictions.csv").rename(
        columns={"pxr_label": "y_true"}
    )
    assert calibration["smiles"].is_unique
    split = read(REFERENCE / "split.csv")
    assert split["smiles"].is_unique
    train = set(split.loc[split["role"] == "train", "smiles"])
    cal = set(split.loc[split["role"] == "calibration", "smiles"])
    assert set(calibration["smiles"]) == cal and not train & cal
    assert len(train) == settings["n_train"] == 881
    assert len(cal) == settings["n_calibration"] == 353

    # Choose and freeze the threshold before loading temporal or external outcomes.
    threshold = select_skipping_threshold(
        calibration["y_pred"].to_numpy(), calibration["y_true"].to_numpy(),
        MAX_ACTIVE_MISS_RATE,
    )
    policies = {"p<0.05": 0.05, "p<0.10": 0.10, "p<0.20": 0.20,
                "calibration-selected": threshold}
    temporal = read(REFERENCE / "heldout_predictions.csv")
    external = read(EXTERNAL / "heldout_predictions.csv")
    external_split = read(EXTERNAL_SPLIT)
    external_cal = read(EXTERNAL / "calibration_predictions.csv").set_index("smiles")
    np.testing.assert_allclose(
        external_cal.loc[calibration["smiles"], "y_pred"], calibration["y_pred"],
        rtol=0, atol=1e-12,
    )
    external_test = set(external_split.loc[external_split["role"] == "test", "smiles"])
    external = external.loc[external["smiles"].isin(external_test)]
    predictions, metrics = [], []
    for cohort, frame, n in [
        ("Historical calibration", calibration, 353),
        ("Roche 2026", temporal, 586),
        ("Genentech", external, 812),
    ]:
        frame = frame[["smiles", "y_pred", "y_true"]].drop_duplicates()
        assert len(frame) == n and frame["smiles"].is_unique
        if cohort != "Historical calibration":
            assert not set(frame["smiles"]) & (train | cal)
        for policy, cutoff in policies.items():
            decisions = frame.assign(
                policy=policy, decision=np.where(frame["y_pred"] < cutoff, "skip", "test")
            )
            metrics.append(evaluate_selection(decisions).assign(cohort=cohort, threshold=cutoff))
            predictions.append(decisions.assign(cohort=cohort, threshold=cutoff))
    summary = pd.concat(metrics, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT / "predictions.csv", index=False)
    inputs[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    implementation = Path("src/ddi_toolbox/evaluation/selection.py")
    inputs[str(implementation)] = hashlib.sha256(implementation.read_bytes()).hexdigest()
    (OUTPUT / "configuration.json").write_text(json.dumps({
        "reference": str(REFERENCE), "n_train": 881, "n_calibration": 353,
        "max_calibration_active_miss_rate": MAX_ACTIVE_MISS_RATE,
        "threshold": threshold, "inequality": "p < threshold",
        "selection": "largest feasible observed calibration probability boundary (plus 0 and 1)",
        "objective": "maximize empirical calibration skipping under the active-miss constraint",
        "constraint": "illustrative empirical tolerance, not a future-error guarantee",
        "new_model_fits": 0, "probability_calibration": "none",
        "external_population": "same 812 evaluation compounds; no local labels used for selection",
        "analysis_status": (
            "additional retrospective analysis after the original fixed-rule results"
        ),
        "sha256": inputs,
    }, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
