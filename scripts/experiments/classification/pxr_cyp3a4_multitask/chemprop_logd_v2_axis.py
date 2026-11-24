"""Evaluate a PXR-conditioned CYP induction model."""

from pathlib import Path
from typing import cast

import lightning
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn
from torch import Tensor

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

PXR_PATH = Path("data/ml_ready/internal-pxr.csv")
CYP_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/pxr-cyp3a4-multitask/chemprop-logd-v2-axis")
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


class AxisLoss(nn.metrics.ChempropMetric):  # type: ignore[misc]
    """Likelihood for PXR and CYP labels with partial observations."""

    def _calc_unreduced_loss(
        self, preds: Tensor, targets: Tensor, mask: Tensor, *args: object
    ) -> Tensor:
        pxr_logit, cyp_baseline_logit, axis_shift = preds.unbind(dim=1)
        cyp_active_logit = cyp_baseline_logit + axis_shift
        pxr_target = targets[:, 0].nan_to_num().float()
        cyp_target = targets[:, 1].nan_to_num().float()

        pxr_loss = functional.binary_cross_entropy_with_logits(
            pxr_logit, pxr_target, reduction="none"
        )
        cyp_conditional_logit = torch.where(
            pxr_target == 1, cyp_active_logit, cyp_baseline_logit
        )
        cyp_conditional_loss = functional.binary_cross_entropy_with_logits(
            cyp_conditional_logit, cyp_target, reduction="none"
        )
        log_cyp_active = torch.logsumexp(
            torch.stack(
                (
                    functional.logsigmoid(-pxr_logit)
                    + functional.logsigmoid(cyp_baseline_logit),
                    functional.logsigmoid(pxr_logit)
                    + functional.logsigmoid(cyp_active_logit),
                ),
                dim=1,
            ),
            dim=1,
        )
        log_cyp_inactive = torch.logsumexp(
            torch.stack(
                (
                    functional.logsigmoid(-pxr_logit)
                    + functional.logsigmoid(-cyp_baseline_logit),
                    functional.logsigmoid(pxr_logit)
                    + functional.logsigmoid(-cyp_active_logit),
                ),
                dim=1,
            ),
            dim=1,
        )
        cyp_marginal_loss = -torch.where(
            cyp_target == 1, log_cyp_active, log_cyp_inactive
        )
        cyp_loss = torch.where(mask[:, 0], cyp_conditional_loss, cyp_marginal_loss)
        return torch.stack((pxr_loss, cyp_loss), dim=1)


class AxisFFN(nn.RegressionFFN):  # type: ignore[misc]
    """Predict PXR, CYP baseline, and PXR-associated CYP shift logits."""

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.ffn(inputs))


def add_components(table: pd.DataFrame, components: np.ndarray) -> None:
    """Add the interpretable PXR-axis components to a prediction table."""
    pxr_probability, cyp_inactive, cyp_active = components.T
    table["pxr_probability"] = pxr_probability
    table["cyp_if_pxr_inactive"] = cyp_inactive
    table["cyp_if_pxr_active"] = cyp_active
    table["pxr_axis_shift"] = cyp_active - cyp_inactive
    table["pxr_axis_contribution"] = pxr_probability * (cyp_active - cyp_inactive)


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
                        chemprop_data.MoleculeDatapoint.from_smi(smiles, targets)
                        for smiles, targets in zip(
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
        predictor = AxisFFN(
            n_tasks=3,
            input_dim=message_passing.output_dim,
            hidden_dim=FFN_HIDDEN_DIM,
            criterion=AxisLoss(task_weights=task_weights),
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
        logits = np.concatenate([batch.numpy(force=True) for batch in batches])
        pxr_logit, cyp_baseline_logit, axis_shift = torch.from_numpy(logits).T
        pxr_probability = pxr_logit.sigmoid().numpy()
        cyp_inactive = cyp_baseline_logit.sigmoid().numpy()
        cyp_active = (cyp_baseline_logit + axis_shift).sigmoid().numpy()
        components = np.column_stack((pxr_probability, cyp_inactive, cyp_active))
        cyp_probability = (1 - pxr_probability) * cyp_inactive + pxr_probability * cyp_active
        held_out = data.loc[test].reset_index(drop=True)
        dual_labeled = held_out[TASKS].notna().all(axis=1)
        marginals = {TASKS[0]: pxr_probability, TASKS[1]: cyp_probability}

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
                table["configuration"], table["seed"] = "chemprop-logd-v2-axis", SEED
                add_components(table, components[selection.to_numpy()])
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
        "heads": "pxr-conditioned-cyp",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "ffn_hidden_dim": FFN_HIDDEN_DIM,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.loc[metrics["fold"].astype(str) == "overall"].to_string(index=False))
