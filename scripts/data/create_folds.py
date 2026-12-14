"""Create shared seven-fold Butina splits for internal processed datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from ddi_toolbox.encoding._utils import molecules_from_smiles

PROCESSED = Path("data/processed")
OUTPUT = Path("data/ml_ready")

N_FOLDS = 7
FINGERPRINT_SIZE = 1024
SIMILARITY_CUTOFF = 0.65


def butina_clusters(smiles: list[str]) -> list[tuple[int, ...]]:
    """Cluster structures using ECFP4 Tanimoto distance."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_SIZE)
    fingerprints = [
        generator.GetFingerprint(molecule) for molecule in molecules_from_smiles(smiles)
    ]
    # Butina needs a full square distance matrix, built one lower-triangular row at a
    # time and mirrored, so each pair is compared once.
    distances = np.zeros((len(fingerprints), len(fingerprints)), dtype=np.float32)
    for index, fingerprint in enumerate(fingerprints):
        row = DataStructs.BulkTanimotoSimilarity(
            fingerprint,
            fingerprints[:index],
            returnDistance=True,
        )
        distances[index, :index] = row
        distances[:index, index] = row

    return list(
        Butina.ClusterData(  # type: ignore[no-untyped-call]
            distances,
            len(smiles),
            1.0 - SIMILARITY_CUTOFF,
            isDistData=True,
            reordering=True,
        )
    )


def fold_imbalance(
    candidate: int,
    additions: dict[str, int],
    targets: dict[str, float],
    fold_counts: list[dict[str, int]],
) -> float:
    """Return the dataset-relative imbalance after one cluster assignment."""
    score = 0.0
    for name, target in targets.items():
        for fold, counts in enumerate(fold_counts):
            count = counts[name] + (additions[name] if fold == candidate else 0)
            score += ((count - target) / target) ** 2
    return score


def assign_folds(
    smiles: list[str],
    clusters: list[tuple[int, ...]],
    dimensions: dict[str, set[str]],
) -> dict[str, int]:
    """Assign whole clusters while balancing every dataset proportionally."""
    cluster_counts = []
    for cluster in clusters:
        counts = {
            name: sum(smiles[index] in members for index in cluster)
            for name, members in dimensions.items()
        }
        cluster_counts.append(counts)
    targets = {name: len(members) / N_FOLDS for name, members in dimensions.items()}
    fold_counts = [{name: 0 for name in dimensions} for _ in range(N_FOLDS)]
    fold_sizes = [0] * N_FOLDS

    # Place the most disruptive clusters first: those carrying the largest share of any
    # single dimension, then the largest, with the index as a deterministic tiebreak.
    cluster_order = sorted(
        range(len(clusters)),
        key=lambda index: (
            max(cluster_counts[index][name] / len(members) for name, members in dimensions.items()),
            len(clusters[index]),
            -index,
        ),
        reverse=True,
    )

    # Greedy pass: send each whole cluster to the fold where it least worsens the
    # overall imbalance, breaking ties by smaller fold and then lower index.
    assignments = {}
    for cluster_index in cluster_order:
        counts = cluster_counts[cluster_index]
        fold = min(
            range(N_FOLDS),
            key=lambda index: (
                fold_imbalance(index, counts, targets, fold_counts),
                fold_sizes[index],
                index,
            ),
        )
        for name in dimensions:
            fold_counts[fold][name] += counts[name]
        fold_sizes[fold] += len(clusters[cluster_index])
        for structure_index in clusters[cluster_index]:
            assignments[smiles[structure_index]] = fold

    return assignments


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = {path.stem: pd.read_csv(path) for path in sorted(PROCESSED.glob("*.csv"))}
    if not datasets:
        raise ValueError("No processed datasets found")

    # Cluster the union of all endpoints so a structure measured in several datasets
    # lands in the same fold everywhere.
    union = sorted({smiles for data in datasets.values() for smiles in data["smiles"]})

    # Balance each dataset and each positive class separately, so no fold ends up short
    # of actives for any endpoint.
    balance_dimensions = {name: set(data["smiles"]) for name, data in datasets.items()}
    for name, data in datasets.items():
        for label_column in (column for column in data if column.endswith("_label")):
            positives = data.loc[data[label_column] == 1, "smiles"]
            balance_dimensions[f"{name}-{label_column}-positive"] = set(positives)

    clusters = butina_clusters(union)
    folds = assign_folds(union, clusters, balance_dimensions)

    for name, data in datasets.items():
        data["fold"] = data["smiles"].map(folds).astype(int)
        data.to_csv(OUTPUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{data.groupby('fold').size().to_string()}")

    print(f"\nClustered {len(union):,} structures into {len(clusters):,} clusters.")
