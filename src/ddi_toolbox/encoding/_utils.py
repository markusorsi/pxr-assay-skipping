"""Shared encoding utilities."""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem


def molecules_from_smiles(smiles: Iterable[str]) -> list[Chem.Mol]:
    """Parse SMILES and reject invalid molecules."""
    molecules = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES: {value}")
        molecules.append(molecule)
    return molecules


def clean_descriptors(values: pd.DataFrame) -> pd.DataFrame:
    """Remove descriptors containing invalid values or no variance."""
    values = values.apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna(axis="columns")
    values = values.loc[:, values.abs().le(np.finfo(np.float32).max).all()]
    return values.loc[:, values.ne(values.iloc[0]).any()]
