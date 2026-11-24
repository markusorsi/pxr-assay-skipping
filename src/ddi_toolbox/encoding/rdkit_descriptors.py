"""RDKit molecular descriptors."""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from rdkit.Chem import Descriptors

from ddi_toolbox.encoding._utils import clean_descriptors, molecules_from_smiles


def rdkit_descriptors(smiles: Iterable[str]) -> pd.DataFrame:
    """Calculate all descriptors registered by RDKit."""
    values = [
        Descriptors.CalcMolDescriptors(molecule, missingVal=np.nan)  # type: ignore[no-untyped-call]
        for molecule in molecules_from_smiles(smiles)
    ]
    return clean_descriptors(pd.DataFrame(values))
