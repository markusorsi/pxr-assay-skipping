"""Create external ML-ready datasets containing compound IDs, SMILES, and labels."""

from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed/external")
OUTPUT = Path("data/ml_ready/external")

if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(PROCESSED.glob("*.csv")):
        data = pd.read_csv(path)
        labels = [column for column in data if column.endswith("_label")]
        data = data.loc[:, ["compound_id", "smiles", *labels]]
        data.to_csv(OUTPUT / path.name, index=False)
        print(f"Selected {len(data):,} {path.stem} compounds.")
