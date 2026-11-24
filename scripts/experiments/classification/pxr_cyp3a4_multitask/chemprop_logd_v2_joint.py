"""Evaluate a four-state logD-pretrained Chemprop model on PXR and CYP induction."""

from pathlib import Path
from typing import cast

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn
from torch import Tensor

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

PXR_PATH = Path("data/ml_ready/internal-pxr.csv")
CYP_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/pxr-cyp3a4-multitask/chemprop-logd-v2-joint")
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


class JointStateLoss(nn.metrics.ChempropMetric):  # type: ignore[misc]
    """Marginal negative log-likelihood for two partially observed labels."""

    def _calc_unreduced_loss(
        self, preds: Tensor, targets: Tensor, mask: Tensor, *args: object
    ) -> Tensor:
        log_p = preds.log_softmax(dim=1)
        pxr = targets[:, 0].long()
        cyp = targets[:, 1].long()
        pxr_loss = -torch.logsumexp(
            torch.stack((log_p[:, 0], log_p[:, 1]), 1).where(
                (pxr == 0)[:, None], torch.stack((log_p[:, 2], log_p[:, 3]), 1)
            ),
            dim=1,
        )
        cyp_loss = -torch.logsumexp(
            torch.stack((log_p[:, 0], log_p[:, 2]), 1).where(
                (cyp == 0)[:, None], torch.stack((log_p[:, 1], log_p[:, 3]), 1)
            ),
            dim=1,
        )
        both = mask.all(dim=1)
        state = 2 * pxr + cyp
        joint_loss = -log_p.gather(1, state[:, None]).squeeze(1)
        return torch.stack(
            (torch.where(both, joint_loss, pxr_loss), torch.where(both, joint_loss, cyp_loss)), 1
        )


class JointStateFFN(nn.RegressionFFN):  # type: ignore[misc]
    """Four-state predictor returning normalized probabilities at inference."""

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.ffn(inputs).softmax(dim=1))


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
        datasets = []
        for selection in (train, test):
            datasets.append(
                chemprop_data.MoleculeDataset(
                    [
                        chemprop_data.MoleculeDatapoint.from_smi(s, y)
                        for s, y in zip(
                            data.loc[selection, "smiles"],
                            data.loc[selection, TASKS].to_numpy(float),
                            strict=True,
                        )
                    ],
                    featurizer=featurizer,
                )
            )
        task_counts = data.loc[train, TASKS].notna().sum().to_numpy(float)
        task_weights = task_counts.sum() / (len(TASKS) * task_counts)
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
            accelerator="auto",
            devices=1,
            deterministic=True,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            max_epochs=EPOCHS,
        )
        trainer.fit(
            model, chemprop_data.build_dataloader(datasets[0], batch_size=BATCH_SIZE, seed=SEED)
        )
        batches = cast(
            list[torch.Tensor],
            trainer.predict(
                model,
                chemprop_data.build_dataloader(datasets[1], batch_size=BATCH_SIZE, shuffle=False),
            ),
        )
        joint = np.concatenate([batch.numpy(force=True) for batch in batches])
        held_out = data.loc[test].reset_index(drop=True)
        dual_labeled = held_out[TASKS].notna().all(axis=1)
        marginals = {TASKS[0]: joint[:, 2] + joint[:, 3], TASKS[1]: joint[:, 1] + joint[:, 3]}
        for task in TASKS:
            available = held_out[task].notna()
            for population, selection in {
                "all_labeled": available,
                "dual_labeled": dual_labeled,
            }.items():
                table = held_out.loc[selection, ["compound_id", "smiles", "fold"]].copy()
                table["task"], table["setting"], table["population"] = (task, "de_novo", population)
                table["y_true"] = held_out.loc[selection, task].astype(int)
                table["y_pred"] = marginals[task][selection.to_numpy()]
                table["configuration"], table["seed"] = "chemprop-logd-v2-joint", SEED
                predictions.append(table)
        conditionals = {
            TASKS[1]: np.where(
                held_out[TASKS[0]] == 1,
                joint[:, 3] / (joint[:, 2] + joint[:, 3]),
                joint[:, 1] / (joint[:, 0] + joint[:, 1]),
            ),
            TASKS[0]: np.where(
                held_out[TASKS[1]] == 1,
                joint[:, 3] / (joint[:, 1] + joint[:, 3]),
                joint[:, 2] / (joint[:, 0] + joint[:, 2]),
            ),
        }
        for task, values in conditionals.items():
            table = held_out.loc[dual_labeled, ["compound_id", "smiles", "fold"]].copy()
            table["task"], table["setting"] = (
                task,
                f"conditional_on_{TASKS[1] if task == TASKS[0] else TASKS[0]}",
            )
            table["population"] = "dual_labeled"
            table["y_true"] = held_out.loc[dual_labeled, task].astype(int)
            table["y_pred"] = values[dual_labeled.to_numpy()]
            table["configuration"], table["seed"] = "chemprop-logd-v2-joint", SEED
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
        "heads": "joint-four-state",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.loc[metrics["fold"].astype(str) == "overall"].to_string(index=False))
