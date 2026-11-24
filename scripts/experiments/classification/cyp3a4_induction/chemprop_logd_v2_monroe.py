"""Fine-tune the logD-pretrained Chemprop encoder with Monroe features on CYP induction."""

from pathlib import Path
from typing import cast

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn

from ddi_toolbox.encoding.chemprop_v2_logd import CHECKPOINT_PATH
from ddi_toolbox.encoding.monroe import monroe
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/cyp3a4-induction/chemprop-logd-v2-monroe")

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
SEED = 42
THRESHOLD = 0.5

if __name__ == "__main__":
    data = pd.read_csv(DATA_PATH)
    features = monroe(data["smiles"], device="cuda")
    graph_featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(),
        featurizers.MultiHotBondFeaturizer(),
    )
    state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    predictions = []

    for fold in sorted(data["fold"].unique()):
        lightning.seed_everything(SEED, workers=True)
        train = data["fold"] != fold
        test = data["fold"] == fold

        train_data = chemprop_data.MoleculeDataset(
            [
                chemprop_data.MoleculeDatapoint.from_smi(smiles, [target], x_d=embedding)
                for smiles, target, embedding in zip(
                    data.loc[train, "smiles"],
                    data.loc[train, "cyp_label"],
                    features[train],
                    strict=True,
                )
            ],
            featurizer=graph_featurizer,
        )
        test_data = chemprop_data.MoleculeDataset(
            [
                chemprop_data.MoleculeDatapoint.from_smi(smiles, [target], x_d=embedding)
                for smiles, target, embedding in zip(
                    data.loc[test, "smiles"],
                    data.loc[test, "cyp_label"],
                    features[test],
                    strict=True,
                )
            ],
            featurizer=graph_featurizer,
        )
        scaler = train_data.normalize_inputs("X_d")
        train_loader = chemprop_data.build_dataloader(
            train_data,
            batch_size=BATCH_SIZE,
            seed=SEED,
        )
        test_loader = chemprop_data.build_dataloader(
            test_data,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
        message_passing.load_state_dict(state["state_dict"])
        predictor = nn.BinaryClassificationFFN(
            input_dim=message_passing.output_dim + train_data.d_xd,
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
        trainer.fit(model, train_loader)
        prediction_batches = cast(list[torch.Tensor], trainer.predict(model, test_loader))
        probabilities = np.concatenate(
            [batch.numpy(force=True) for batch in prediction_batches]
        ).ravel()

        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = probabilities
        fold_predictions["configuration"] = "chemprop-logd-v2-monroe"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_classification(prediction_table, threshold=THRESHOLD)
    configuration = {
        "dataset": "cyp3a4-induction",
        "target": "cyp_label",
        "model": "chemprop",
        "graph": "v2",
        "initialization": "multitask-logd",
        "features": "monroe",
        "n_features": features.shape[1],
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "message_hidden_dim": state["hyper_parameters"]["d_h"],
        "message_depth": state["hyper_parameters"]["depth"],
        "aggregation": "mean",
        "ffn_hidden_dim": FFN_HIDDEN_DIM,
        "ffn_layers": FFN_LAYERS,
        "dropout": DROPOUT,
        "batch_norm": BATCH_NORM,
        "warmup_epochs": WARMUP_EPOCHS,
        "initial_lr": INITIAL_LR,
        "max_lr": MAX_LR,
        "final_lr": FINAL_LR,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.to_string(index=False))
