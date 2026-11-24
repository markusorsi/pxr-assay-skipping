"""Compare temporal and external PXR compounds with the pre-2026 training set."""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

from ddi_toolbox.encoding._utils import molecules_from_smiles

ROOT = Path(__file__).resolve().parents[2]
INTERNAL_SPLIT = ROOT / "results/selection/internal-pxr/tabicl-logd-2026-full/split.csv"
EXTERNAL_SPLIT = ROOT / "results/selection/gred-pxr/tabicl-logd-calibration/split.csv"
OUTPUT = ROOT / "results/chemical-space/pxr-pre2026/summary.csv"


def fingerprints(smiles: pd.Series) -> list[DataStructs.ExplicitBitVect]:
    """Return the ECFP4 fingerprints used for the Butina split."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    return [generator.GetFingerprint(molecule) for molecule in molecules_from_smiles(smiles)]


def nearest_similarity(
    query: list[DataStructs.ExplicitBitVect],
    reference: list[DataStructs.ExplicitBitVect],
) -> np.ndarray:
    """Return each query fingerprint's highest Tanimoto similarity to the reference."""
    return np.asarray([max(DataStructs.BulkTanimotoSimilarity(fp, reference)) for fp in query])


def summarize(name: str, smiles: pd.Series, reference: pd.Series) -> dict[str, float | int | str]:
    """Summarize nearest-neighbour similarity to the internal training set."""
    similarities = nearest_similarity(fingerprints(smiles), fingerprints(reference))
    return {
        "set": name,
        "n": len(smiles),
        "exact_overlap_n": int(smiles.isin(set(reference)).sum()),
        "mean": similarities.mean(),
        "q25": np.quantile(similarities, 0.25),
        "median": np.median(similarities),
        "q75": np.quantile(similarities, 0.75),
        "fraction_ge_0.50": np.mean(similarities >= 0.50),
        "fraction_ge_0.65": np.mean(similarities >= 0.65),
    }


if __name__ == "__main__":
    internal = pd.read_csv(INTERNAL_SPLIT)
    external = pd.read_csv(EXTERNAL_SPLIT)
    train = internal.loc[internal["role"] == "train", "smiles"]
    rows = [
        summarize(
            "Internal 2026 holdout", internal.loc[internal["role"] == "test", "smiles"], train
        ),
        summarize("Genentech full", external["smiles"], train),
        summarize(
            "Genentech evaluation",
            external.loc[external["role"] == "test", "smiles"],
            train,
        ),
        summarize(
            "Genentech calibration",
            external.loc[external["role"] == "calibration", "smiles"],
            train,
        ),
    ]
    summary = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT, index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
