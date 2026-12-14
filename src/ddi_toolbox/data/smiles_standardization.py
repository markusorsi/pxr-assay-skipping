"""SMILES standardization."""

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def process_smiles(value: object) -> str | None:
    """Return the canonical isomeric SMILES of a valid fragment parent."""
    if not isinstance(value, str):
        return None

    molecule = Chem.MolFromSmiles(value)
    if molecule is None:
        return None

    # Keep the largest organic fragment, discarding salts and solvents.
    molecule = rdMolStandardize.FragmentParent(molecule)
    # Atomic number zero marks a dummy or R-group atom, so the structure is not a
    # fully specified compound and cannot be fingerprinted meaningfully.
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        return None

    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
