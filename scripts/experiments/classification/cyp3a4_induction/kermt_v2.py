"""Fine-tune the public KERMT v2 encoder on CYP3A4 induction."""

import os
from argparse import Namespace
from pathlib import Path

import lightning
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ddi_toolbox.encoding.kermt import BUNDLE_REVISION, SOURCE_REVISION, load_encoder
from ddi_toolbox.evaluation.classification import evaluate_classification
from ddi_toolbox.evaluation.results import save_results

DATA_PATH = Path("data/ml_ready/cyp3a4-induction.csv")
OUTPUT_DIR = Path("results/classification/cyp3a4-induction/kermt-v2")

DEVICE = "cuda"
BATCH_SIZE = 32
EPOCHS = 50
FFN_HIDDEN_DIM = 700
FFN_LAYERS = 3
DROPOUT = 0.0
DISTANCE_COEFFICIENT = 0.15
WEIGHT_DECAY = 1e-7
WARMUP_EPOCHS = 2
INITIAL_LR = 1e-4
MAX_LR = 1e-4
FINAL_LR = 2e-5
SEED = 42
THRESHOLD = 0.5

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    data = pd.read_csv(DATA_PATH)
    encoder, _, pretrained_args = load_encoder(device=DEVICE)
    from kermt.data import MolCollator, MoleculeDatapoint, MoleculeDataset
    from kermt.model.models import KermtFinetuneTask
    from kermt.util.scheduler import NoamLR

    predictions = []
    for fold in sorted(data["fold"].unique()):
        lightning.seed_everything(SEED, workers=True)
        train = data["fold"] != fold
        test = data["fold"] == fold
        args = Namespace(**vars(pretrained_args))
        args.dataset_type = "classification"
        args.num_tasks = args.output_size = 1
        args.features_only = False
        args.features_size = args.features_dim = 0
        args.ffn_hidden_size = FFN_HIDDEN_DIM
        args.ffn_num_layers = FFN_LAYERS
        args.ffn_num_task_specific_layers = 0
        args.dropout = DROPOUT
        args.dist_coff = DISTANCE_COEFFICIENT
        args.bond_drop_rate = 0.0
        args.no_cache = False
        collator = MolCollator(shared_dict={}, args=args)

        train_data = MoleculeDataset(
            [
                MoleculeDatapoint([smiles, str(target)], args=args)
                for smiles, target in zip(
                    data.loc[train, "smiles"], data.loc[train, "cyp_label"], strict=True
                )
            ]
        )
        test_data = MoleculeDataset(
            [MoleculeDatapoint([smiles], args=args) for smiles in data.loc[test, "smiles"]]
        )
        train_loader = DataLoader(
            train_data,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collator,
            generator=torch.Generator().manual_seed(SEED),
        )
        test_loader = DataLoader(
            test_data, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator
        )
        model = KermtFinetuneTask(args).to(DEVICE)
        model.kermt.load_state_dict(encoder.state_dict(), strict=True)
        loss_function = model.get_loss_func(args)
        optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
        scheduler = NoamLR(
            optimizer,
            warmup_epochs=WARMUP_EPOCHS,
            total_epochs=EPOCHS,
            steps_per_epoch=len(train_loader),
            init_lr=INITIAL_LR,
            max_lr=MAX_LR,
            final_lr=FINAL_LR,
        )
        for epoch in range(EPOCHS):
            model.train()
            losses = []
            for _, graph, features, _, targets in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model(graph, features), targets.to(DEVICE)).mean()
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
            print(f"Fold {fold}, epoch {epoch + 1}: loss={np.mean(losses):.4f}", flush=True)

        model.eval()
        batches = []
        with torch.no_grad():
            for _, graph, features, _, _ in test_loader:
                batches.append(model(graph, features).cpu().numpy())
        probabilities = np.concatenate(batches).ravel()
        fold_predictions = data.loc[test, ["compound_id", "smiles", "fold"]].copy()
        fold_predictions["y_true"] = data.loc[test, "cyp_label"]
        fold_predictions["y_pred"] = probabilities
        fold_predictions["configuration"] = "kermt-v2"
        fold_predictions["seed"] = SEED
        predictions.append(fold_predictions)

    prediction_table = pd.concat(predictions, ignore_index=True)
    metrics = evaluate_classification(prediction_table, threshold=THRESHOLD)
    configuration = {
        "dataset": "cyp3a4-induction",
        "target": "cyp_label",
        "model": "kermt",
        "architecture": "graph-transformer",
        "initialization": "contrastive-v2",
        "bundle_revision": BUNDLE_REVISION,
        "source_revision": SOURCE_REVISION,
        "featurization": "rdkit",
        "encoder_frozen": False,
        "readout": "mean",
        "hidden_dim": pretrained_args.hidden_size,
        "depth": pretrained_args.depth,
        "ffn_hidden_dim": FFN_HIDDEN_DIM,
        "ffn_layers": FFN_LAYERS,
        "dropout": DROPOUT,
        "distance_coefficient": DISTANCE_COEFFICIENT,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "warmup_epochs": WARMUP_EPOCHS,
        "initial_lr": INITIAL_LR,
        "max_lr": MAX_LR,
        "final_lr": FINAL_LR,
        "device": DEVICE,
        "seed": SEED,
        "threshold": THRESHOLD,
    }
    save_results(OUTPUT_DIR, prediction_table, metrics, configuration)
    print(metrics.to_string(index=False))
