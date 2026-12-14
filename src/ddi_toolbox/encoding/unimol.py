"""Uni-Mol2 molecular embeddings."""

import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.Chem.MolStandardize import rdMolStandardize
from unimol_tools import UniMolRepr

from ddi_toolbox.encoding._utils import molecules_from_smiles

CHECKPOINT_PATH = Path("models/public/unimol")


def _etkdg_conformers(smiles: Iterable[str], *, seed: int = 42) -> list[Chem.Mol]:
    """Generate one ETKDGv3 conformer per molecule."""
    values = list(smiles)
    molecules = []
    for value, molecule in zip(values, molecules_from_smiles(values), strict=True):
        molecule = rdMolStandardize.FragmentParent(molecule)
        Chem.SanitizeMol(molecule)
        molecule = Chem.AddHs(molecule)
        parameters = rdDistGeom.ETKDGv3()
        parameters.randomSeed = seed  # type: ignore[assignment]
        # Retry strained or heavily constrained structures from random coordinates
        # before giving up; the seed keeps both attempts reproducible.
        if rdDistGeom.EmbedMolecule(molecule, parameters) == -1:
            parameters.useRandomCoords = True  # type: ignore[assignment]
            parameters.enforceChirality = False  # type: ignore[assignment]
            if rdDistGeom.EmbedMolecule(molecule, parameters) == -1:
                raise ValueError(f"Could not generate a conformer for SMILES: {value}")
        if rdForceFieldHelpers.MMFFHasAllMoleculeParams(molecule):
            rdForceFieldHelpers.MMFFOptimizeMolecule(molecule)
        molecules.append(molecule)
    return molecules


def unimol(
    smiles: Iterable[str],
    *,
    checkpoint: Path = CHECKPOINT_PATH,
    device: str | None = None,
    batch_size: int = 32,
    seed: int = 42,
) -> npt.NDArray[np.float32]:
    """Encode ETKDG conformers as Uni-Mol2 84M embeddings."""
    values = list(smiles)
    molecules = _etkdg_conformers(values, seed=seed)

    # UniMolRepr resolves its weight directory from the environment at construction
    # time, so set the variable around that call only and restore the caller's value.
    previous_checkpoint = os.environ.get("UNIMOL_WEIGHT_DIR")
    os.environ["UNIMOL_WEIGHT_DIR"] = str(checkpoint.resolve())
    try:
        model = UniMolRepr(
            model_name="unimolv2",
            model_size="84m",
            remove_hs=True,
            batch_size=batch_size,
            use_cuda=device != "cpu",
        )
    finally:
        if previous_checkpoint is None:
            os.environ.pop("UNIMOL_WEIGHT_DIR")
        else:
            os.environ["UNIMOL_WEIGHT_DIR"] = previous_checkpoint

    embeddings = model.get_repr(pd.DataFrame({"ROMol": molecules}))
    return np.asarray(embeddings, dtype=np.float32)
