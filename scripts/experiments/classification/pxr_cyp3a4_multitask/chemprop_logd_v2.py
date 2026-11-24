"""Evaluate a two-head logD-pretrained Chemprop model on PXR and CYP induction."""

from pathlib import Path
from typing import cast

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

PXR_PATH = Path("data/ml_ready/internal-pxr.csv")
CYP_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/pxr-cyp3a4-multitask/chemprop-logd-v2")
TASKS = ["pxr", "cyp3a4_induction"]
BATCH_SIZE = 64
EPOCHS = 50
FFN_HIDDEN_DIM = 300
SEED = 42
THRESHOLD = 0.5


def load_data() -> pd.DataFrame:
    """Create one sparse multitask table while preserving shared folds."""
    pxr = pd.read_csv(PXR_PATH).rename(columns={"pxr_label": TASKS[0]})
    cyp = pd.read_csv(CYP_PATH).rename(columns={"cyp_label": TASKS[1]})
    data = pxr[["compound_id", "smiles", "fold", TASKS[0]]].merge(
        cyp[["compound_id", "smiles", "fold", TASKS[1]]],
        on="smiles",
        how="outer",
        suffixes=("_pxr", "_cyp"),
        validate="one_to_one",
    )
    overlap = data["fold_pxr"].notna() & data["fold_cyp"].notna()
    if not (data.loc[overlap, "fold_pxr"] == data.loc[overlap, "fold_cyp"]).all():
        raise ValueError("Overlapping compounds must have the same fold")
    data["fold"] = data["fold_pxr"].fillna(data["fold_cyp"]).astype(int)
    data["compound_id"] = data["compound_id_pxr"].fillna(data["compound_id_cyp"])
    return data[["compound_id", "smiles", "fold", *TASKS]]


if __name__ == "__main__":
    data = load_data()
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(), featurizers.MultiHotBondFeaturizer()
    )
    predictions = []

    for fold in sorted(data["fold"].unique()):
        lightning.seed_everything(SEED, workers=True)
        train = data["fold"] != fold
        test = ~train
        train_data = chemprop_data.MoleculeDataset(
            [
                chemprop_data.MoleculeDatapoint.from_smi(smiles, targets)
                for smiles, targets in zip(
                    data.loc[train, "smiles"], data.loc[train, TASKS].to_numpy(float), strict=True
                )
            ],
            featurizer=featurizer,
        )
        test_data = chemprop_data.MoleculeDataset(
            [
                chemprop_data.MoleculeDatapoint.from_smi(smiles, targets)
                for smiles, targets in zip(
                    data.loc[test, "smiles"], data.loc[test, TASKS].to_numpy(float), strict=True
                )
            ],
            featurizer=featurizer,
        )
        task_counts = data.loc[train, TASKS].notna().sum().to_numpy(float)
        task_weights = task_counts.sum() / (len(TASKS) * task_counts)
        message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
        message_passing.load_state_dict(state["state_dict"])
        predictor = nn.BinaryClassificationFFN(
            n_tasks=2,
            input_dim=message_passing.output_dim,
            hidden_dim=FFN_HIDDEN_DIM,
            criterion=nn.metrics.BCELoss(task_weights=task_weights),
        )
        model = models.MPNN(message_passing, nn.MeanAggregation(), predictor, metrics=[])
        trainer = lightning.Trainer(
            accelerator="auto",
            devices=1,
            deterministic=True,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            max_epochs=EPOCHS,
        )
        trainer.fit(
            model, chemprop_data.build_dataloader(train_data, batch_size=BATCH_SIZE, seed=SEED)
        )
        batches = cast(
            list[torch.Tensor],
            trainer.predict(
                model,
                chemprop_data.build_dataloader(test_data, batch_size=BATCH_SIZE, shuffle=False),
            ),
        )
        probabilities = np.concatenate([batch.numpy(force=True) for batch in batches])
        held_out = data.loc[test].reset_index(drop=True)
        dual_labeled = held_out[TASKS].notna().all(axis=1)
        for task_index, task in enumerate(TASKS):
            available = held_out[task].notna()
            for population, selection in {
                "all_labeled": available,
                "dual_labeled": dual_labeled,
            }.items():
                table = held_out.loc[selection, ["compound_id", "smiles", "fold"]].copy()
                table["task"] = task
                table["setting"] = "de_novo"
                table["population"] = population
                table["y_true"] = held_out.loc[selection, task].astype(int)
                table["y_pred"] = probabilities[selection.to_numpy(), task_index]
                table["configuration"] = "chemprop-logd-v2"
                table["seed"] = SEED
                predictions.append(table)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = pd.concat(
        [
            evaluate_classification(group, threshold=THRESHOLD).assign(
                task=task, setting=setting, population=population
            )
            for (task, setting, population), group in prediction_table.groupby(
                ["task", "setting", "population"]
            )
        ],
        ignore_index=True,
    )
    configuration = {
        "dataset": "pxr-cyp3a4-multitask",
        "model": "chemprop",
        "graph": "v2",
        "initialization": "multitask-logd",
        "tasks": TASKS,
        "heads": "independent",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.loc[metrics["fold"].astype(str) == "overall"].to_string(index=False))
