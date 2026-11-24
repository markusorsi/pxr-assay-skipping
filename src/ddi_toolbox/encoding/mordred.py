"""Mordred molecular descriptors."""

from collections.abc import Iterable

import pandas as pd
from mordred import Calculator, descriptors

from ddi_toolbox.encoding._utils import clean_descriptors, molecules_from_smiles


def mordred(smiles: Iterable[str]) -> pd.DataFrame:
    """Calculate all two-dimensional Mordred descriptors."""
    calculator = Calculator(descriptors, ignore_3D=True)
    values = calculator.pandas(molecules_from_smiles(smiles), nproc=1, quiet=True)
    return clean_descriptors(values)
