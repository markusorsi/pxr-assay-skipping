"""TabICLv2 estimators."""

from pathlib import Path

from tabicl import TabICLClassifier, TabICLRegressor

CLASSIFIER_VERSION = "tabicl-classifier-v2-20260212.ckpt"
REGRESSOR_VERSION = "tabicl-regressor-v2-20260212.ckpt"
MODEL_DIR = Path("models/public/tabicl")


def tabicl_classifier(
    *,
    device: str = "cuda",
    random_state: int = 42,
) -> TabICLClassifier:
    """Create a TabICLv2 classifier."""
    return TabICLClassifier(
        model_path=MODEL_DIR / CLASSIFIER_VERSION,
        checkpoint_version=CLASSIFIER_VERSION,
        device=device,
        random_state=random_state,
    )


def tabicl_regressor(
    *,
    device: str = "cuda",
    random_state: int = 42,
) -> TabICLRegressor:
    """Create a TabICLv2 regressor."""
    return TabICLRegressor(
        model_path=MODEL_DIR / REGRESSOR_VERSION,
        checkpoint_version=REGRESSOR_VERSION,
        device=device,
        random_state=random_state,
    )
