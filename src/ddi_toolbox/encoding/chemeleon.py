"""CheMeleon molecular embeddings."""

import hashlib
from collections.abc import Iterable
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import numpy.typing as npt
import torch
from chemprop import featurizers, nn
from chemprop.data import BatchMolGraph
from chemprop.models import MPNN
from chemprop.nn import RegressionFFN

from ddi_toolbox.encoding._utils import molecules_from_smiles

CHECKPOINT_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
CHECKPOINT_MD5 = "6a80b54fdb7de37ef0374d302f01e8ce"
CHECKPOINT_PATH = Path("models/public/chemeleon/chemeleon_mp.pt")


def download_checkpoint(path: Path) -> Path:
    """Download and verify the official CheMeleon checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    urlretrieve(CHECKPOINT_URL, temporary_path)

    checksum = hashlib.md5(temporary_path.read_bytes(), usedforsecurity=False).hexdigest()
    if checksum != CHECKPOINT_MD5:
        temporary_path.unlink()
        raise ValueError("CheMeleon checkpoint checksum does not match")

    temporary_path.replace(path)
    return path


def chemeleon(
    smiles: Iterable[str],
    *,
    checkpoint: Path | None = None,
    device: str | torch.device | None = None,
) -> npt.NDArray[np.float32]:
    """Encode SMILES as CheMeleon embeddings."""
    molecules = molecules_from_smiles(smiles)
    checkpoint = checkpoint or CHECKPOINT_PATH
    if not checkpoint.exists():
        download_checkpoint(checkpoint)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
    message_passing.load_state_dict(state["state_dict"])
    # Only the message-passing weights are pretrained. MPNN requires a prediction head,
    # but fingerprint() stops before it, so this untrained FFN is never evaluated.
    model = MPNN(
        message_passing=message_passing,
        agg=nn.MeanAggregation(),
        predictor=RegressionFFN(input_dim=message_passing.output_dim),
    )
    model.eval()
    if device is not None:
        model.to(device=device)

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    batch = BatchMolGraph([featurizer(molecule) for molecule in molecules])
    batch.to(device=model.device)
    with torch.no_grad():
        return np.asarray(model.fingerprint(batch).numpy(force=True))
