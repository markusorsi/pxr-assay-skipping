"""Multitask logD-pretrained Chemprop v2 embeddings."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from chemprop import featurizers, models, nn
from chemprop.data import BatchMolGraph

from ddi_toolbox.encoding._utils import molecules_from_smiles

CHECKPOINT_PATH = Path("models/internal/chemprop-v2-logd/encoder.pt")


def chemprop_v2_logd(
    smiles: Iterable[str],
    *,
    checkpoint: Path = CHECKPOINT_PATH,
    device: str | torch.device | None = None,
) -> npt.NDArray[np.float32]:
    """Encode SMILES with the multitask logD-pretrained Chemprop v2 encoder."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    message_passing = nn.BondMessagePassing(**state["hyper_parameters"])
    message_passing.load_state_dict(state["state_dict"])
    # Only the message-passing weights are pretrained. MPNN requires a prediction head,
    # but fingerprint() stops before it, so this untrained FFN is never evaluated.
    model = models.MPNN(
        message_passing,
        nn.MeanAggregation(),
        nn.RegressionFFN(input_dim=message_passing.output_dim),
    )
    model.eval()
    if device is not None:
        model.to(device=device)

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer(
        featurizers.MultiHotAtomFeaturizer.v2(),
        featurizers.MultiHotBondFeaturizer(),
    )
    batch = BatchMolGraph(
        [featurizer(molecule) for molecule in molecules_from_smiles(smiles)]
    )
    batch.to(device=model.device)
    with torch.no_grad():
        return np.asarray(model.fingerprint(batch).numpy(force=True), dtype=np.float32)
