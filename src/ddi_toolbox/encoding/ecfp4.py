"""ECFP4 molecular fingerprints."""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
from rdkit.Chem import rdFingerprintGenerator

from ddi_toolbox.encoding._utils import molecules_from_smiles


def ecfp4(smiles: Iterable[str], *, size: int = 2048) -> npt.NDArray[np.int_]:
    """Encode SMILES as an ECFP4 bit matrix."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=size)
    fingerprints = [
        generator.GetFingerprint(molecule) for molecule in molecules_from_smiles(smiles)
    ]
    return np.stack([np.asarray(fingerprint) for fingerprint in fingerprints])
