"""Pretrain a multitask Chemprop v2 encoder on pRED and gRED logD."""

import hashlib
import json
from pathlib import Path
from typing import cast

import lightning
import numpy as np
import pandas as pd
import torch
from chemprop import data as chemprop_data
from chemprop import featurizers, models, nn
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

PRED_PATH = Path("data/ml_ready/auxiliary/pred-logd.csv")
GRED_PATH = Path("data/ml_ready/auxiliary/gred-logd.csv")
OUTPUT_DIR = Path("models/internal/chemprop-v2-logd")

TASKS = ["pred_logd", "gred_logd"]
VALIDATION_SIZE = 0.1
BATCH_SIZE = 256
NUM_WORKERS = 8
EPOCHS = 50
PATIENCE = 10
MESSAGE_HIDDEN_DIM = 300
MESSAGE_DEPTH = 3
FFN_HIDDEN_DIM = 300
FFN_LAYERS = 1
DROPOUT = 0.0
BATCH_NORM = False
WARMUP_EPOCHS = 2
INITIAL_LR = 1e-4
MAX_LR = 1e-3
FINAL_LR = 1e-4
SEED = 42


def checksum(path: Path) -> str:
    """Calculate a file's SHA-256 checksum."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    lightning.seed_everything(SEED, workers=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED_PATH).rename(columns={"logd": TASKS[0]})
    gred = pd.read_csv(GRED_PATH).rename(columns={"logd": TASKS[1]})
    data = pred.merge(gred, on="smiles", how="outer", validate="one_to_one")

    datapoints = [
        chemprop_data.MoleculeDatapoint.from_smi(smiles, targets)
        for smiles, targets in zip(
            data["smiles"],
            data[TASKS].to_numpy(dtype=float),
            strict=True,
        )
    ]
    train_indices, validation_indices, _ = chemprop_data.make_split_indices(
        [datapoint.mol for datapoint in datapoints],
        split="scaffold_balanced",
        sizes=(1.0 - VALIDATION_SIZE, VALIDATION_SIZE, 0.0),
        seed=SEED,
    )
    train_indices = train_indices[0]
    validation_indices = validation_indices[0]
    train_points, validation_points, _ = chemprop_data.split_data_by_indices(
        datapoints,
        train_indices=[train_indices],
        val_indices=[validation_indices],
    )

    graph_featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(),
        featurizers.MultiHotBondFeaturizer(),
    )
    train_data = chemprop_data.MoleculeDataset(train_points[0], featurizer=graph_featurizer)
    validation_data = chemprop_data.MoleculeDataset(
        validation_points[0], featurizer=graph_featurizer
    )
    scaler = train_data.normalize_targets()
    validation_data.normalize_targets(scaler)

    train_loader = chemprop_data.build_dataloader(
        train_data,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        seed=SEED,
    )
    validation_loader = chemprop_data.build_dataloader(
        validation_data,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=False,
    )

    task_counts = data.iloc[train_indices][TASKS].notna().sum().to_numpy(dtype=float)
    task_weights = task_counts.sum() / (len(TASKS) * task_counts)
    message_passing = nn.BondMessagePassing(
        d_v=graph_featurizer.atom_fdim,
        d_e=graph_featurizer.bond_fdim,
        d_h=MESSAGE_HIDDEN_DIM,
        depth=MESSAGE_DEPTH,
        dropout=DROPOUT,
    )
    predictor = nn.RegressionFFN(
        n_tasks=len(TASKS),
        input_dim=message_passing.output_dim,
        hidden_dim=FFN_HIDDEN_DIM,
        n_layers=FFN_LAYERS,
        dropout=DROPOUT,
        criterion=nn.MSE(task_weights=task_weights),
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
    )

    checkpoint = ModelCheckpoint(
        dirpath=OUTPUT_DIR,
        filename="model",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        enable_version_counter=False,
    )
    trainer = lightning.Trainer(
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        deterministic=True,
        enable_progress_bar=False,
        logger=False,
        max_epochs=EPOCHS,
        callbacks=[
            checkpoint,
            EarlyStopping(monitor="val_loss", mode="min", patience=PATIENCE),
        ],
    )
    trainer.fit(model, train_loader, validation_loader)

    best_model = models.MPNN.load_from_checkpoint(checkpoint.best_model_path)
    prediction_batches = cast(
        list[torch.Tensor], trainer.predict(best_model, validation_loader)
    )
    predictions = scaler.inverse_transform(
        np.concatenate([batch.numpy(force=True) for batch in prediction_batches])
    )
    targets = data.iloc[validation_indices][TASKS].to_numpy(dtype=float)
    metric_rows = []
    for task_index, task in enumerate(TASKS):
        available = np.isfinite(targets[:, task_index])
        y_true = targets[available, task_index]
        y_pred = predictions[available, task_index]
        metric_rows.append(
            {
                "task": task,
                "n": len(y_true),
                "mae": mean_absolute_error(y_true, y_pred),
                "rmse": root_mean_squared_error(y_true, y_pred),
                "r2": r2_score(y_true, y_pred),
                "spearman": pd.Series(y_true).corr(pd.Series(y_pred), method="spearman"),
            }
        )
    validation_metrics = pd.DataFrame(metric_rows)
    validation_metrics.to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)

    torch.save(
        {
            "state_dict": best_model.message_passing.state_dict(),
            "hyper_parameters": {
                "d_v": graph_featurizer.atom_fdim,
                "d_e": graph_featurizer.bond_fdim,
                "d_h": MESSAGE_HIDDEN_DIM,
                "depth": MESSAGE_DEPTH,
                "dropout": DROPOUT,
            },
        },
        OUTPUT_DIR / "encoder.pt",
    )

    configuration = {
        "model": "chemprop-v2-logd",
        "tasks": TASKS,
        "pred_path": str(PRED_PATH),
        "pred_sha256": checksum(PRED_PATH),
        "gred_path": str(GRED_PATH),
        "gred_sha256": checksum(GRED_PATH),
        "n_compounds": len(data),
        "n_train": len(train_indices),
        "n_validation": len(validation_indices),
        "split": "scaffold_balanced",
        "validation_size": VALIDATION_SIZE,
        "target_mean": scaler.mean_.tolist(),
        "target_scale": scaler.scale_.tolist(),
        "task_weights": task_weights.tolist(),
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "message_hidden_dim": MESSAGE_HIDDEN_DIM,
        "message_depth": MESSAGE_DEPTH,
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
        "best_validation_loss": checkpoint.best_model_score.item(),
        "validation_metrics": validation_metrics.set_index("task").to_dict(orient="index"),
    }
    (OUTPUT_DIR / "configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Saved encoder to {OUTPUT_DIR / 'encoder.pt'}")
