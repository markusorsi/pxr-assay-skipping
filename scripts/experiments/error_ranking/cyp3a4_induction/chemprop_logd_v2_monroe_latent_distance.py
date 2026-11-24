"""Evaluate latent-distance for logD-pretrained Chemprop with Monroe on CYP induction."""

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
from ddi_toolbox.evaluation.error_ranking import (
    evaluate_error_ranking,
    nearest_distance,
)
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/error-ranking/cyp3a4-induction/chemprop-logd-v2-monroe-latent-distance")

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
FINGERPRINT_SIZE = 2048
N_MODELS = 5
ERROR_MODEL_ESTIMATORS = 500
SEED = 42
THRESHOLD = 0.5


def build_model(state: dict[str, Any], input_dim: int, scaler: Any) -> models.MPNN:
    """Build one Chemprop model with the benchmark configuration."""
    message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
    message_passing.load_state_dict(state["state_dict"])
    predictor = nn.BinaryClassificationFFN(
        input_dim=message_passing.output_dim + input_dim,
        hidden_dim=FFN_HIDDEN_DIM,
        n_layers=FFN_LAYERS,
        dropout=DROPOUT,
    )
    return models.MPNN(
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


def predict(trainer: lightning.Trainer, model: models.MPNN, loader: Any) -> NDArray[np.float64]:
    """Predict positive-class probabilities."""
    batches = cast(list[torch.Tensor], trainer.predict(model, loader))
    values = np.concatenate([batch.numpy(force=True) for batch in batches]).ravel()
    return cast(NDArray[np.float64], values)


def fingerprints(model: models.MPNN, loader: Any) -> NDArray[np.float64]:
    """Extract fine-tuned Chemprop fingerprints."""
    values = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            bmg, v_d, x_d, *_ = batch
            bmg.to(model.device)
            if v_d is not None:
                v_d = v_d.to(model.device)
            if x_d is not None:
                x_d = x_d.to(model.device)
            values.append(model.fingerprint(bmg, v_d, x_d).numpy(force=True))
    return cast(NDArray[np.float64], np.concatenate(values))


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

        datasets = {}
        for name, selection in {"train": train, "calibration": calibration, "test": test}.items():
            datasets[name] = chemprop_data.MoleculeDataset(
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
        ordered_train_loader = chemprop_data.build_dataloader(
            datasets["train"],
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        test_predictions = []
        train_embeddings = []
        test_embeddings = []

        for model_index in range(1):
            model_seed = SEED + model_index
            lightning.seed_everything(model_seed, workers=True)
            model = build_model(state, datasets["train"].d_xd, scaler)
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
            test_predictions.append(predict(trainer, model, loaders["test"]))
            train_embeddings.append(fingerprints(model, ordered_train_loader))
            test_embeddings.append(fingerprints(model, loaders["test"]))

        test_members = np.stack(test_predictions)
        probabilities = test_members.mean(axis=0)
        train_latent = np.mean(train_embeddings, axis=0)
        test_latent = np.mean(test_embeddings, axis=0)
        uncertainty = nearest_distance(train_latent, test_latent)

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["calibration_fold"] = calibration_fold
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = probabilities
        fold_predictions["uncertainty"] = uncertainty
        fold_predictions["uncertainty_method"] = "latent-distance"
        fold_predictions["configuration"] = "chemprop-logd-v2-monroe-latent-distance"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_error_ranking(prediction_table, threshold=THRESHOLD)
    configuration = {
        "dataset": "cyp3a4-induction",
        "target": "cyp_label",
        "model": "chemprop",
        "graph": "v2",
        "initialization": "multitask-logd",
        "features": "monroe",
        "uncertainty_method": "latent-distance",
        "calibration": "next-fold",
        "n_models": 1,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.to_string(index=False))
