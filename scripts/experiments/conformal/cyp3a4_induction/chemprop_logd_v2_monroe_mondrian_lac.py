"""Evaluate MONDRIAN-LAC conformal sets for this benchmark configuration."""

from pathlib import Path
from typing import Any, cast

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn
from numpy.typing import NDArray

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH
from ddi_toolbox.encoding.monroe import monroe
from ddi_toolbox.evaluation.conformal import evaluate_conformal, prediction_sets
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/conformal/cyp3a4-induction/chemprop-logd-v2-monroe-mondrian-lac")

BATCH_SIZE = 64
EPOCHS = 50
FFN_HIDDEN_DIM = 300
FFN_LAYERS = 1
DROPOUT = 0.0
BATCH_NORM = False
WARMUP_EPOCHS = 2
INITIAL_LR = 1e-4
MAX_LR = 1e-3
FINAL_LR = 1e-4
CONFORMAL_METHOD = "mondrian-lac"
ALPHAS = (0.20, 0.10, 0.05)
SEED = 42


def predict(trainer: lightning.Trainer, model: models.MPNN, loader: Any) -> NDArray[np.float64]:
    """Predict positive-class probabilities."""
    batches = cast(list[torch.Tensor], trainer.predict(model, loader))
    values = np.concatenate([batch.numpy(force=True) for batch in batches]).ravel()
    return cast(NDArray[np.float64], values)


if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    descriptors = monroe(data["smiles"], device="cuda")
    graph_featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(),
        featurizers.MultiHotBondFeaturizer(),
    )
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    folds = sorted(data["fold"].unique())
    predictions = []

    for index, test_fold in enumerate(folds):
        calibration_fold = folds[(index + 1) % len(folds)]
        train = ~data["fold"].isin([calibration_fold, test_fold])
        calibration = data["fold"] == calibration_fold
        test = data["fold"] == test_fold

        datasets = {
            name: chemprop_data.MoleculeDataset(
                [
                    chemprop_data.MoleculeDatapoint.from_smi(smiles, [target], x_d=embedding)
                    for smiles, target, embedding in zip(
                        data.loc[selection, "smiles"],
                        data.loc[selection, "cyp_label"],
                        descriptors[selection],
                        strict=True,
                    )
                ],
                featurizer=graph_featurizer,
            )
            for name, selection in {
                "train": train,
                "calibration": calibration,
                "test": test,
            }.items()
        }
        scaler = datasets["train"].normalize_inputs("X_d")
        loaders = {
            name: chemprop_data.build_dataloader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=name == "train",
                seed=SEED,
            )
            for name, dataset in datasets.items()
        }

        lightning.seed_everything(SEED, workers=True)
        message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
        message_passing.load_state_dict(state["state_dict"])
        predictor = nn.BinaryClassificationFFN(
            input_dim=message_passing.output_dim + datasets["train"].d_xd,
            hidden_dim=FFN_HIDDEN_DIM,
            n_layers=FFN_LAYERS,
            dropout=DROPOUT,
        )
        model = models.MPNN(
            message_passing,
            nn.MeanAggregation(),
            predictor,
            batch_norm=BATCH_NORM,
            warmup_epochs=WARMUP_EPOCHS,
            init_lr=INITIAL_LR,
            max_lr=MAX_LR,
            final_lr=FINAL_LR,
            X_d_transform=nn.ScaleTransform.from_standard_scaler(scaler),
        )
        trainer = lightning.Trainer(
            accelerator="auto",
            devices=1,
            deterministic=True,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            max_epochs=EPOCHS,
        )
        trainer.fit(model, loaders["train"])
        calibration_probabilities = predict(trainer, model, loaders["calibration"])
        test_probabilities = predict(trainer, model, loaders["test"])
        calibration_labels = data.loc[calibration, "cyp_label"].to_numpy(dtype=int)

        for alpha in ALPHAS:
            sets = prediction_sets(
                calibration_probabilities,
                calibration_labels,
                test_probabilities,
                alpha=alpha,
                method=CONFORMAL_METHOD,
            )
            fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
            fold_predictions["calibration_fold"] = calibration_fold
            fold_predictions["y_true"] = data.loc[test, "cyp_label"]
            fold_predictions["y_pred"] = test_probabilities
            fold_predictions["contains_0"] = sets[:, 0]
            fold_predictions["contains_1"] = sets[:, 1]
            fold_predictions["alpha"] = alpha
            fold_predictions["conformal_method"] = CONFORMAL_METHOD
            fold_predictions["configuration"] = "chemprop-logd-v2-monroe-mondrian-lac"
            fold_predictions["seed"] = SEED
            predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_conformal(prediction_table)
    configuration = {
        "dataset": "cyp3a4-induction",
        "target": "cyp_label",
        "model": "chemprop",
        "graph": "v2",
        "initialization": "multitask-logd",
        "features": "monroe",
        "calibration": "next-fold",
        "conformal_method": CONFORMAL_METHOD,
        "alphas": ALPHAS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seed": SEED,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.loc[metrics["fold"] == "overall"].to_string(index=False))
