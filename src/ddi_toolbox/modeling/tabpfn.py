"""TabPFN-3.5 estimators."""

from pathlib import Path

from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

MODEL_VERSION = ModelVersion.V3_5
CHECKPOINT_PATH = Path("models/public/tabpfn/tabpfn-v3.5-20260909.safetensors")


def tabpfn_classifier(
    *,
    device: str = "auto",
    random_state: int = 42,
) -> TabPFNClassifier:
    """Create a TabPFN-3.5 classifier."""
    return TabPFNClassifier.create_default_for_version(
        MODEL_VERSION,
        device=device,
        model_path=CHECKPOINT_PATH,
        random_state=random_state,
    )


def tabpfn_regressor(
    *,
    device: str = "auto",
    random_state: int = 42,
) -> TabPFNRegressor:
    """Create a TabPFN-3.5 regressor."""
    return TabPFNRegressor.create_default_for_version(
        MODEL_VERSION,
        device=device,
        model_path=CHECKPOINT_PATH,
        random_state=random_state,
    )
