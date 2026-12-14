"""Monroe molecular embeddings."""

import hashlib
from collections.abc import Iterable
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import numpy.typing as npt
import torch
from monroe.eval.embed import embed_smiles
from monroe.model.ckpt import _build_encoder, _load_config_and_weights

from ddi_toolbox.encoding._utils import molecules_from_smiles

REVISION = "57238edfffea03808abe761a00cd9a75fa41bb95"
CHECKPOINT_PATH = Path("models/public/monroe")
CHECKPOINT_FILES = {
    "config.json": (
        f"https://raw.githubusercontent.com/blazejba/Monroe/{REVISION}/checkpoint/config.json",
        "35417d83c1dac08fb1178cc65fe440b8ab785bd61ad67c0f83c7371b10aa4fe5",
    ),
    "weights.pt": (
        f"https://media.githubusercontent.com/media/blazejba/Monroe/{REVISION}/checkpoint/weights.pt",
        "df996e8e98b12a3cda5fe5acbef3e1e9a4ea31946d3736461cd07e53a5bf205a",
    ),
}


class MonroeCheckpoint(torch.nn.Module):
    """Wrapper matching the module hierarchy of the released checkpoint."""

    def __init__(self, configuration: dict[str, object]) -> None:
        super().__init__()
        self.encoder = _build_encoder(configuration)


def checksum(path: Path) -> str:
    """Calculate a file's SHA-256 checksum without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_checkpoint(path: Path) -> Path:
    """Download and verify the official Monroe checkpoint."""
    path.mkdir(parents=True, exist_ok=True)
    for name, (url, expected_checksum) in CHECKPOINT_FILES.items():
        destination = path / name
        if destination.exists():
            continue

        temporary_path = destination.with_suffix(".tmp")
        urlretrieve(url, temporary_path)
        if checksum(temporary_path) != expected_checksum:
            temporary_path.unlink()
            raise ValueError(f"Monroe {name} checksum does not match")
        temporary_path.replace(destination)

    return path


def monroe(
    smiles: Iterable[str],
    *,
    checkpoint: Path = CHECKPOINT_PATH,
    device: str | torch.device | None = None,
    batch_size: int = 32,
    n_workers: int = 1,
) -> npt.NDArray[np.float32]:
    """Encode SMILES as Monroe embeddings."""
    values = list(smiles)
    molecules_from_smiles(values)
    if any(not (checkpoint / name).exists() for name in CHECKPOINT_FILES):
        download_checkpoint(checkpoint)

    # Embeddings are bit-identical for a fixed device but differ slightly between CPU
    # and CUDA, so pass device explicitly when runs must match a previous one.
    load_device = device or "cpu"
    configuration, state = _load_config_and_weights(checkpoint, device=load_device)
    model = MonroeCheckpoint(configuration)
    # The checkpoint also carries pretraining decoder heads this encoder-only wrapper
    # does not define; strict=False skips them. No encoder weight is left uninitialized.
    model.load_state_dict(state, strict=False)
    encoder = model.encoder
    embeddings = embed_smiles(
        values,
        encoder,
        device=device,
        batch_size=batch_size,
        n_workers=n_workers,
    )
    missing = [value for value in values if value not in embeddings]
    if missing:
        raise ValueError(f"Monroe could not encode SMILES: {missing[0]}")
    return np.stack([embeddings[value] for value in values])
