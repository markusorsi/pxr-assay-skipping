"""Prepare external OpenADMET PXR labels using the agreed pEC50 >= 5 potency proxy."""

from pathlib import Path

import pandas as pd

from ddi_toolbox.data.smiles_standardization import process_smiles

RAW = Path("data/raw/external/openadmet")
OUTPUT_PATH = Path("data/processed/external/openadmet-pxr.csv")
RAW_PATHS = (
    RAW / "20260927-pxr-challenge_TRAIN.csv",
    RAW / "20260927-pxr-challenge_TEST_PHASE_1_UNBLINDED.csv",
    RAW / "20260927-pxr-challenge_TEST_PHASE_2_UNBLINDED.csv",
)
PEC50_THRESHOLD = 5.0

if __name__ == "__main__":
    data = pd.concat((pd.read_csv(path) for path in RAW_PATHS), ignore_index=True).rename(
        columns={"Molecule Name": "compound_id", "SMILES": "smiles", "pEC50": "pxr_pec50"}
    )
    data = data.loc[:, ["compound_id", "smiles", "pxr_pec50"]].dropna()
    data["smiles"] = data["smiles"].map(process_smiles)
    data = data.dropna(subset=["smiles"])
    data = data.groupby("smiles", as_index=False, sort=True).agg(
        compound_id=("compound_id", "first"), pxr_pec50=("pxr_pec50", "mean")
    )
    # Binarize the averaged potency at a locally chosen pEC50 cutoff. The challenge
    # ships no activity call, so this label is defined here and not an official one.
    data["pxr_label"] = (data["pxr_pec50"] >= PEC50_THRESHOLD).astype(int)
    data = data.loc[:, ["compound_id", "smiles", "pxr_pec50", "pxr_label"]]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Prepared {len(data):,} external OpenADMET PXR compounds.")
