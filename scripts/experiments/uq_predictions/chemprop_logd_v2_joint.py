"""Generate compound-disjoint 5/1/1 joint Chemprop predictions for UQ benchmarks."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn
from numpy.typing import NDArray
from scripts.experiments.classification.pxr_cyp3a4_multitask.chemprop_logd_v2_joint import (
    BATCH_SIZE,
    CYP_PATH,
    EPOCHS,
    FFN_HIDDEN_DIM,
    PXR_PATH,
    SEED,
    TASKS,
    JointStateFFN,
    JointStateLoss,
    load_data,
)

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH
from ddi_toolbox.encoding.ecfp4 import ecfp4
from ddi_toolbox.evaluation.error_ranking import nearest_distance, tanimoto_distance

OUTPUT_DIR = Path("results/_predictions/chemprop-logd-v2-joint")
N_MODELS = 5


def predict(trainer: lightning.Trainer, model: models.MPNN, loader: Any) -> NDArray[np.float64]:
    """Return four-state probabilities, never conditioned on held-out labels."""
    batches = cast(list[torch.Tensor], trainer.predict(model, loader))
    values = np.concatenate([batch.numpy(force=True) for batch in batches])
    np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-6)
    return cast(NDArray[np.float64], values.astype(float))


def embeddings(model: models.MPNN, loader: Any) -> NDArray[np.float64]:
    """Extract fine-tuned graph embeddings in dataloader order."""
    values = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            graph, atom_descriptors, descriptors, *_ = batch
            graph.to(model.device)
            values.append(model.fingerprint(graph, atom_descriptors, descriptors).numpy(force=True))
    return cast(NDArray[np.float64], np.concatenate(values).astype(float))


def main() -> None:
    """Train one fold's five seeds and save calibration/test marginals and UQ features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(7), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    test_fold = args.fold
    calibration_fold = (test_fold + 1) % 7
    output_dir = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "-smoke") if args.smoke else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"fold-{test_fold}.csv"
    if output_path.exists():
        raise FileExistsError(output_path)
    data = load_data()
    if args.smoke:
        indices = []
        for task in TASKS:
            indices.extend(data.dropna(subset=[task]).groupby(["fold", task]).head(2).index)
        data = data.loc[sorted(set(indices))].reset_index(drop=True)
    selections = {
        "train": ~data["fold"].isin([test_fold, calibration_fold]),
        "calibration": data["fold"] == calibration_fold,
        "test": data["fold"] == test_fold,
    }
    assert not set(data.loc[selections["train"], "smiles"]) & set(
        data.loc[selections["calibration"] | selections["test"], "smiles"]
    )
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(), featurizers.MultiHotBondFeaturizer()
    )
    datasets = {
        role: chemprop_data.MoleculeDataset(
            [
                chemprop_data.MoleculeDatapoint.from_smi(smiles, targets)
                for smiles, targets in zip(
                    data.loc[selection, "smiles"],
                    data.loc[selection, TASKS].to_numpy(float),
                    strict=True,
                )
            ],
            featurizer=featurizer,
        )
        for role, selection in selections.items()
    }
    ordered_loaders = {
        role: chemprop_data.build_dataloader(dataset, batch_size=BATCH_SIZE, shuffle=False)
        for role, dataset in datasets.items()
    }
    task_counts = data.loc[selections["train"], TASKS].notna().sum().to_numpy(float)
    task_weights = task_counts.sum() / (len(TASKS) * task_counts)
    predictions: dict[str, list[NDArray[np.float64]]] = {role: [] for role in selections}
    latent: dict[str, list[NDArray[np.float64]]] = {role: [] for role in selections}
    n_models = 2 if args.smoke else N_MODELS
    for seed in range(SEED, SEED + n_models):
        lightning.seed_everything(seed, workers=True)
        message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
        message_passing.load_state_dict(state["state_dict"])
        predictor = JointStateFFN(
            n_tasks=4,
            input_dim=message_passing.output_dim,
            hidden_dim=FFN_HIDDEN_DIM,
            criterion=JointStateLoss(task_weights=task_weights),
        )
        model = models.MPNN(message_passing, nn.MeanAggregation(), predictor, metrics=[])
        trainer = lightning.Trainer(
            accelerator="cpu" if args.smoke else "gpu",
            devices=1,
            deterministic=True,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            max_epochs=1 if args.smoke else EPOCHS,
        )
        train_loader = chemprop_data.build_dataloader(
            datasets["train"],
            batch_size=BATCH_SIZE,
            seed=seed,
        )
        trainer.fit(model, train_loader)
        for role, loader in ordered_loaders.items():
            latent[role].append(embeddings(model, loader))
            if role != "train":
                predictions[role].append(predict(trainer, model, loader))
    structural = ecfp4(data["smiles"])
    rows = []
    for role in ("calibration", "test"):
        selection = selections[role]
        held_out = data.loc[selection].reset_index(drop=True)
        members = np.stack(predictions[role])
        marginal_members = (
            members[:, :, 2] + members[:, :, 3],
            members[:, :, 1] + members[:, :, 3],
        )
        distance = nearest_distance(latent["train"][0], latent[role][0])
        ensemble_distance = nearest_distance(
            np.mean(latent["train"], axis=0), np.mean(latent[role], axis=0)
        )
        tanimoto = tanimoto_distance(structural[selections["train"]], structural[selection])
        for task, values in zip(TASKS, marginal_members, strict=True):
            available = held_out[task].notna()
            table = held_out.loc[available, ["compound_id", "smiles", "fold"]].copy()
            table["task"] = task
            table["role"] = role
            table["test_fold"] = test_fold
            table["calibration_fold"] = calibration_fold
            table["y_true"] = held_out.loc[available, task].astype(int)
            table["y_pred"] = values[0, available]
            table["y_pred_ensemble"] = values.mean(axis=0)[available]
            table["ensemble_variance"] = values.var(axis=0)[available]
            table["latent_distance"] = distance[available]
            table["ensemble_latent_distance"] = ensemble_distance[available]
            table["tanimoto_distance"] = tanimoto[available]
            table["seed"] = SEED
            rows.append(table)
    result = pd.concat(rows, ignore_index=True)
    if not np.isfinite(result.select_dtypes(include="number")).all(axis=None):
        raise ValueError("Nonfinite prediction features")
    result.to_csv(output_path, index=False)
    configuration = {
        "model": "chemprop",
        "graph": "v2",
        "initialization": "multitask-logd",
        "heads": "joint-four-state",
        "setting": "de_novo",
        "population": "all_labeled",
        "calibration": "next-fold",
        "test_fold": test_fold,
        "calibration_fold": calibration_fold,
        "epochs": 1 if args.smoke else EPOCHS,
        "batch_size": BATCH_SIZE,
        "ffn_hidden_dim": FFN_HIDDEN_DIM,
        "seeds": list(range(SEED, SEED + n_models)),
        "source_revision": args.source_revision
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (PXR_PATH, CYP_PATH, CHECKPOINT_PATH)
        },
        "smoke": args.smoke,
    }
    output_path.with_suffix(".json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(f"Saved {output_path}: {len(result)} calibration/test endpoint predictions")


if __name__ == "__main__":
    main()
