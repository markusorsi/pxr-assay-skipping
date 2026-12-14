"""Remove benchmark compounds from auxiliary datasets."""

from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed")
AUXILIARY = PROCESSED / "auxiliary"
OUTPUT = Path("data/ml_ready/auxiliary")

if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Non-recursive on purpose: this covers the two internal endpoint tables at the top
    # level of data/processed, not the external collections in data/processed/external.
    # External structures therefore stay in the logD corpora the encoders pretrain on.
    benchmark_smiles = {
        smiles
        for path in PROCESSED.glob("*.csv")
        for smiles in pd.read_csv(path, usecols=["smiles"])["smiles"]
    }

    for path in sorted(AUXILIARY.glob("*.csv")):
        data = pd.read_csv(path)
        data = data.loc[~data["smiles"].isin(benchmark_smiles)].reset_index(drop=True)
        data.to_csv(OUTPUT / path.name, index=False)
        print(f"Selected {len(data):,} {path.stem} compounds.")
