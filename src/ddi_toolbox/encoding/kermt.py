"""Frozen contrastive KERMT v2 molecular embeddings."""

import sys
from argparse import Namespace
from collections.abc import Iterable
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
from huggingface_hub import snapshot_download

from ddi_toolbox.data.smiles_standardization import process_smiles

MODEL_DIR = Path("models/public/kermt")
CHECKPOINT_PATH = MODEL_DIR / "kermt_contrastive_v2.0.pt"
SOURCE_DIR = MODEL_DIR / "source"
SOURCE_REVISION = "e402473376ace30fa0092dad0578a88bf7f67287"
BUNDLE_REVISION = "7df5eb3179235fdea1e8124db73215da33d77dce"


def download_checkpoint(path: Path = CHECKPOINT_PATH) -> Path:
    """Download the pinned official checkpoint and its accompanying vocabularies."""
    snapshot_download(
        repo_id="nvidia/NV-KERMT-70M-v2",
        revision=BUNDLE_REVISION,
        local_dir=path.parent,
        allow_patterns=[
            CHECKPOINT_PATH.name,
            "pretrain_atom_vocab.json",
            "pretrain_bond_vocab.json",
            "pretrain_smiles_vocab.pkl",
            "LICENSE",
            "README.md",
        ],
    )
    downloaded = path.parent / CHECKPOINT_PATH.name
    if downloaded != path:
        downloaded.rename(path)
    return path


def load_encoder(
    checkpoint: Path = CHECKPOINT_PATH, *, device: str = "cpu"
) -> tuple[torch.nn.Module, torch.nn.Module, Namespace]:
    """Load the official encoder, checking that every encoder weight is present."""
    if device not in {"cpu", "cuda"}:
        raise ValueError("KERMT supports cpu or cuda devices")
    if not (SOURCE_DIR / "kermt").is_dir():
        raise FileNotFoundError("KERMT source is missing from models/public/kermt/source")
    source = str(SOURCE_DIR.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from task.extract_embeddings import load_encoder_from_checkpoint

    if not checkpoint.exists():
        download_checkpoint(checkpoint)
    encoder, readout, args = load_encoder_from_checkpoint(str(checkpoint), device=device)
    # The upstream loader permits partial loading; our fixed v2 benchmark requires all weights.
    with torch.serialization.safe_globals([Namespace]):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # The checkpoint stores the encoder nested under the training wrapper, so strip that
    # prefix and reload with strict=True to fail loudly on any missing weight.
    encoder.load_state_dict(
        {
            key.removeprefix("latent_dist.kermt."): value
            for key, value in state["state_dict"].items()
            if key.startswith("latent_dist.kermt.")
        },
        strict=True,
    )
    # Pin featurization to the plain deterministic path: no optional accelerated
    # featurizer, no extra descriptors, and no training-time bond dropout.
    args.use_cuikmolmaker_featurization = False
    args.features_generator = None
    args.bond_drop_rate = 0.0
    args.no_cache = False
    return encoder, readout, cast(Namespace, args)


def kermt(
    smiles: Iterable[str],
    *,
    checkpoint: Path = CHECKPOINT_PATH,
    device: str = "cpu",
    batch_size: int = 32,
) -> npt.NDArray[np.float32]:
    """Return deterministic 512-dimensional projected latent means in input order."""
    molecules = []
    for value in smiles:
        molecule = process_smiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES: {value}")
        molecules.append(molecule)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not molecules:
        return np.empty((0, 512), dtype=np.float32)
    encoder, readout, args = load_encoder(checkpoint, device=device)
    from task.extract_embeddings import (
        extract_embeddings_batch,
        load_projection_from_checkpoint,
    )

    projection = load_projection_from_checkpoint(str(checkpoint), args, device=device)
    batches = []
    for start in range(0, len(molecules), batch_size):
        embeddings, valid = extract_embeddings_batch(
            encoder,
            readout,
            molecules[start : start + batch_size],
            args,
            device=device,
            projection_extractor=projection,
        )
        if not all(valid):
            raise ValueError("KERMT could not encode every molecule")
        batches.append(embeddings["projected"])
    values = np.asarray(np.concatenate(batches), dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("KERMT embeddings contain invalid values")
    return values
