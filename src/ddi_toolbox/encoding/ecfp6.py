"""ECFP6 molecular fingerprints."""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
from rdkit.Chem import rdFingerprintGenerator

from ddi_toolbox.encoding._utils import molecules_from_smiles


def ecfp6(smiles: Iterable[str], *, size: int = 2048) -> npt.NDArray[np.int_]:
    """Encode SMILES as ECFP6 bit vectors."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=size)
    fingerprints = [
        generator.GetFingerprintAsNumPy(molecule) for molecule in molecules_from_smiles(smiles)
    ]
    return np.stack(fingerprints)
