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
    # The column mask is derived from every row supplied, train and test alike. It uses
    # no labels, but callers that need a strictly train-fitted mask must split first.
    values = values.apply(pd.to_numeric, errors="coerce")
    # Descriptors that failed to compute surface as non-numeric or infinite entries.
    values = values.replace([np.inf, -np.inf], np.nan).dropna(axis="columns")
    # Drop magnitudes that would overflow once estimators cast the matrix to float32.
    values = values.loc[:, values.abs().le(np.finfo(np.float32).max).all()]
    # Keep only columns where some row differs from the first, i.e. non-constant ones.
    return values.loc[:, values.ne(values.iloc[0]).any()]
