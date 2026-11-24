"""Compare historical MCC and PXR skipping utility across five models and two holdouts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as cp_data
from chemprop import featurizers, models, nn
from scripts.data.create_folds import assign_folds, butina_clusters
from scripts.experiments.classification.pxr_cyp3a4_multitask.chemprop_logd_v2_joint import (
    JointStateFFN,
    JointStateLoss,
)
from scripts.experiments.error_ranking.internal_pxr.chemprop_logd_v2_monroe_probability import (
    build_model,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef
from xgboost import XGBClassifier

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH, chemprop_v2_logd
from ddi_toolbox.encoding.ecfp4 import ecfp4
from ddi_toolbox.encoding.monroe import monroe
from ddi_toolbox.evaluation.selection import evaluate_selection, select_skipping_threshold
from ddi_toolbox.modeling.tabicl import CLASSIFIER_VERSION, MODEL_DIR, tabicl_classifier

OUTPUT = Path("results/selection/internal-pxr/model-comparison")
NAMES = ("rf-ecfp4", "xgboost-monroe", "tabicl-logd", "chemprop-logd-monroe", "chemprop-joint")
SEED = 42


def load_endpoint(name: str, label: str) -> pd.DataFrame:
    """Attach the same registration dates used in the manuscript temporal evaluations."""
    frame = pd.read_csv(f"data/ml_ready/{name}.csv").drop(columns="fold")
    dates = pd.read_csv(
        f"data/processed/metadata/{name}-dates.csv",
        usecols=["compound_id", "registration_date"],
    ).rename(columns={"registration_date": "date"})
    dates = dates.loc[dates.compound_id.isin(frame.compound_id)]
    frame = frame.merge(dates, on="compound_id", validate="one_to_one")
    assert frame.smiles.is_unique and frame.date.notna().all()
    frame["year"] = pd.to_datetime(frame.date, format="%Y-%m-%d").dt.year
    return frame[["smiles", label, "year"]]


def graph_predict(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    descriptors: dict[str, np.ndarray],
    epochs: int,
) -> np.ndarray:
    """Fit a fresh pretrained graph model, excluding held-out structures from both tasks."""
    assert not set(train.smiles) & set(test.smiles)
    lightning.seed_everything(SEED, workers=True)
    joint = name == "chemprop-joint"
    targets = ["pxr", "cyp"] if joint else ["pxr"]
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(), featurizers.MultiHotBondFeaturizer()
    )
    datasets = []
    for frame in (train, test):
        datasets.append(
            cp_data.MoleculeDataset(
                [
                    cp_data.MoleculeDatapoint.from_smi(
                        row.smiles,
                        [getattr(row, key) for key in targets],
                        x_d=None if joint else descriptors[row.smiles],
                    )
                    for row in frame.itertuples()
                ],
                featurizer=featurizer,
            )
        )
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if joint:
        counts = train[targets].notna().sum().to_numpy(float)
        passing = nn.BondMessagePassing(**state["hyper_parameters"])
        passing.load_state_dict(state["state_dict"])
        predictor = JointStateFFN(
            n_tasks=4,
            input_dim=passing.output_dim,
            hidden_dim=300,
            criterion=JointStateLoss(task_weights=counts.sum() / (2 * counts)),
        )
        model = models.MPNN(passing, nn.MeanAggregation(), predictor, metrics=[])
    else:
        scaler = datasets[0].normalize_inputs("X_d")
        model = build_model(state, datasets[0].d_xd, scaler)
    trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        deterministic=True,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        max_epochs=epochs,
    )
    trainer.fit(model, cp_data.build_dataloader(datasets[0], batch_size=64, seed=SEED))
    batches = trainer.predict(
        model, cp_data.build_dataloader(datasets[1], batch_size=64, shuffle=False)
    )
    values = np.concatenate([batch.numpy(force=True) for batch in batches])
    return values[:, 2] + values[:, 3] if joint else values.ravel()


def main() -> None:
    """Save resumable fits, then select models using historical outcomes only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = OUTPUT.with_name(OUTPUT.name + "-smoke") if args.smoke else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    pxr = load_endpoint("internal-pxr", "pxr_label").rename(columns={"pxr_label": "pxr"})
    cyp = load_endpoint("cyp3a4-induction", "cyp_label").rename(columns={"cyp_label": "cyp"})
    paths = [
        Path(__file__),
        CHECKPOINT_PATH,
        MODEL_DIR / CLASSIFIER_VERSION,
        Path("scripts/data/create_folds.py"),
        Path("src/ddi_toolbox/evaluation/selection.py"),
        Path("scripts/experiments/classification/pxr_cyp3a4_multitask/chemprop_logd_v2_joint.py"),
        Path(
            "scripts/experiments/error_ranking/internal_pxr/chemprop_logd_v2_monroe_probability.py"
        ),
        *Path("models/public/monroe").glob("*"),
        Path("data/ml_ready/internal-pxr.csv"),
        Path("data/ml_ready/cyp3a4-induction.csv"),
        Path("data/processed/metadata/internal-pxr-dates.csv"),
        Path("data/processed/metadata/cyp3a4-induction-dates.csv"),
    ]
    config = {
        "seed": SEED,
        "threads": args.threads,
        "xgboost_threads": 1,
        "epochs": 1 if args.smoke else 50,
        "folds": "seven shared historical union Butina folds; balance both endpoints/classes",
        "selection": "maximum pooled historical skipping subject to <=10% actives missed",
        "mcc": "mean historical fold MCC at p>=0.5",
        "smoke": args.smoke,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()
        },
    }
    config_path = output / "configuration.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, (
            "Configuration changed; use a fresh output"
        )
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    # Features are deterministic and frozen; cache only with the ordered structure identities.
    feature_path = output / "features.npz"
    smiles = pxr.smiles.tolist()
    if feature_path.exists():
        cached = np.load(feature_path)
        assert cached["smiles"].tolist() == smiles
        features = {key: cached[key] for key in ("ecfp4", "monroe", "logd")}
    else:
        features = {
            "ecfp4": ecfp4(smiles),
            "monroe": monroe(smiles, device="cpu"),
            "logd": chemprop_v2_logd(smiles, device="cpu"),
        }
        np.savez_compressed(feature_path, smiles=smiles, **features)
    descriptors = dict(zip(smiles, features["monroe"], strict=True))
    indices = {s: i for i, s in enumerate(smiles)}
    summaries = []
    for cutoff in (2026, 2025):
        period = str(cutoff) if cutoff == 2026 else "2025-2026"
        history = pxr.loc[pxr.year < cutoff].copy()
        test = pxr.loc[pxr.year >= cutoff].copy()
        expected = (1234, 586, 76) if cutoff == 2026 else (684, 1136, 262)
        assert (len(history), len(test), int(test.pxr.sum())) == expected
        auxiliary = cyp.loc[(cyp.year < cutoff) & ~cyp.smiles.isin(test.smiles)]
        union = history.merge(
            auxiliary[["smiles", "cyp"]], on="smiles", how="outer", validate="one_to_one"
        )
        structures = sorted(union.smiles)
        dimensions = {key: set(union.loc[union[key].notna(), "smiles"]) for key in ("pxr", "cyp")}
        dimensions.update(
            {
                key + "-positive": set(union.loc[union[key].eq(1), "smiles"])
                for key in ("pxr", "cyp")
            }
        )
        assignments = assign_folds(structures, butina_clusters(structures), dimensions)
        union["fold"] = union.smiles.map(assignments)
        history["fold"] = history.smiles.map(assignments)
        history["cyp"] = np.nan
        test["fold"] = -1
        test["cyp"] = np.nan
        union.to_csv(output / f"historical_split_{period}.csv", index=False)
        assert not set(union.smiles) & set(test.smiles)
        for name in args.models:
            destination = output / name / period
            destination.mkdir(parents=True, exist_ok=True)
            predictions = []
            for fold in (*range(7), -1):
                path = destination / f"fold_{fold}.csv"
                train = union if fold == -1 else union.loc[union.fold != fold]
                heldout = test if fold == -1 else history.loc[history.fold == fold]
                if name != "chemprop-joint":
                    train = train.loc[train.pxr.notna()]
                if args.smoke:
                    train = train.groupby("pxr", dropna=False).head(12)
                    heldout = heldout.groupby("pxr").head(3)
                assert not set(train.smiles) & set(heldout.smiles)
                if path.exists():
                    saved = pd.read_csv(path, float_precision="round_trip")
                    assert saved.smiles.tolist() == heldout.smiles.tolist()
                    np.testing.assert_array_equal(saved.y_true, heldout.pxr)
                else:
                    if name.startswith("chemprop"):
                        probabilities = graph_predict(
                            name, train, heldout, descriptors, config["epochs"]
                        )
                    else:
                        if name == "rf-ecfp4":
                            key = "ecfp4"
                            model = RandomForestClassifier(
                                n_estimators=500,
                                class_weight="balanced",
                                random_state=SEED,
                                n_jobs=args.threads,
                            )
                        elif name == "xgboost-monroe":
                            key = "monroe"
                            model = XGBClassifier(
                                n_estimators=500,
                                learning_rate=0.05,
                                max_depth=6,
                                subsample=0.8,
                                colsample_bytree=0.8,
                                eval_metric="logloss",
                                random_state=SEED,
                                n_jobs=1,
                            )
                        else:
                            key = "logd"
                            model = tabicl_classifier(device="cpu", random_state=SEED)
                            model.set_params(allow_auto_download=False)
                        model.fit(features[key][[indices[s] for s in train.smiles]], train.pxr)
                        probabilities = model.predict_proba(
                            features[key][[indices[s] for s in heldout.smiles]]
                        )[:, 1]
                    saved = heldout[["smiles", "fold"]].assign(
                        y_true=heldout.pxr, y_pred=np.asarray(probabilities, dtype=float)
                    )
                    assert saved.y_pred.between(0, 1).all()
                    saved.to_csv(path, index=False)
                # Score persisted values so strict threshold ties survive CSV serialization.
                saved = pd.read_csv(path, float_precision="round_trip")
                predictions.append(saved)
                print(f"{period} {name} fold {fold} complete", flush=True)
            historical = pd.concat(predictions[:7], ignore_index=True)
            deployment = predictions[-1]
            threshold = select_skipping_threshold(historical.y_pred, historical.y_true, 0.1)
            mccs = [matthews_corrcoef(p.y_true, p.y_pred >= 0.5) for p in predictions[:7]]
            for role, frame in [("historical", historical), ("holdout", deployment)]:
                for policy, boundary in [
                    ("p<0.05", 0.05),
                    ("p<0.10", 0.1),
                    ("p<0.20", 0.2),
                    ("tuned", threshold),
                ]:
                    decisions = frame.assign(
                        policy=policy, decision=np.where(frame.y_pred < boundary, "skip", "test")
                    )
                    summaries.append(
                        evaluate_selection(decisions).assign(
                            model=name,
                            period=period,
                            role=role,
                            threshold=boundary,
                            historical_mcc=np.mean(mccs),
                            historical_mcc_sd=np.std(mccs, ddof=1),
                        )
                    )
            pd.concat(summaries, ignore_index=True).to_csv(output / "metrics.csv", index=False)
    print("Completed model comparisons", flush=True)


if __name__ == "__main__":
    main()
