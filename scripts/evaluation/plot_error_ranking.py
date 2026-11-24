"""Compare benchmarked prediction-and-selection workflows.

Curves retain the least uncertain compounds within each test fold. Lines show
the equal-fold mean absolute probability error; bands show sample SD, not CI.
Random is the expected risk of random retention, not a sampled permutation.
Oracle ranks by actual error and is an unattainable reference, not a UQ method.
Ensemble variance and error model use ensemble-averaged probabilities. Other
methods use single-model probabilities. Random and oracle references use the
probability run; independently trained methods may differ in predictions.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ddi_toolbox.evaluation.error_ranking import risk_at_coverage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/error-ranking"
OUTPUT_DIR = RESULTS_DIR.parent / "figures/diagnostics/error-ranking"
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
COVERAGE = np.round(np.linspace(0.1, 1.0, 91), decimals=2)
METHODS = {
    "probability": ("Probability", "#0b41cd", "-", "single"),
    "logd-distance": ("Latent-space distance", "#7d0096", "--", "single"),
    "tanimoto-distance": ("Tanimoto distance", "#bc36f0", "-.", "single"),
    "ensemble-variance": ("Ensemble variance", "#1482fa", "--", "ensemble"),
    "error-model": ("Error model", "#007c6b", "-", "ensemble"),
}
KEYS = ["fold", "calibration_fold", "compound_id"]
CONFIGURATIONS = {
    "tabicl-logd": ("logd-distance", "tanimoto-distance", "ensemble-variance"),
    "rf-ecfp4": (None, "tanimoto", "ensemble"),
    "xgboost-monroe": ("monroe-distance", "tanimoto-distance", "ensemble-variance"),
    "chemprop-logd-v2-monroe": ("latent-distance", "tanimoto-distance", "ensemble-variance"),
    "chemprop-logd-v2-joint": ("latent-distance", "tanimoto-distance", "ensemble-variance"),
}


def fold_curves(predictions: pd.DataFrame, *, oracle: bool = False) -> NDArray[np.float64]:
    """Calculate risk on a common coverage grid for each test fold."""
    curves = []
    for _, group in predictions.groupby("fold", sort=True):
        errors = np.abs(group["y_true"].to_numpy() - group["y_pred"].to_numpy())
        uncertainty = errors if oracle else group["uncertainty"].to_numpy()
        curves.append([risk_at_coverage(errors, uncertainty, coverage) for coverage in COVERAGE])
    return np.asarray(curves, dtype=float)


def load_predictions(
    endpoint: str, configuration: str, method: str, reference: pd.DataFrame
) -> pd.DataFrame:
    """Require matched held-out compounds and labels across workflows."""
    path = RESULTS_DIR / endpoint / f"{configuration}-{method}/predictions.csv"
    predictions = pd.read_csv(path)
    if predictions.duplicated(KEYS).any() or sorted(predictions["fold"].unique()) != list(range(7)):
        raise ValueError(f"Expected one prediction per compound and seven folds: {path}")
    ordered = predictions.sort_values(KEYS)
    baseline = reference.sort_values(KEYS)
    pd.testing.assert_frame_equal(
        ordered[[*KEYS, "y_true"]].reset_index(drop=True),
        baseline[[*KEYS, "y_true"]].reset_index(drop=True),
        check_exact=True,
    )
    if not np.isfinite(predictions["uncertainty"]).all():
        raise ValueError(f"Nonfinite uncertainty: {path}")
    return predictions


def main() -> None:
    """Write one two-panel publication figure per configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, default="tabicl-logd")
    args = parser.parse_args()
    configuration = args.configuration
    latent_method, tanimoto_method, ensemble_method = CONFIGURATIONS[configuration]
    methods = {
        "probability": METHODS["probability"],
        ensemble_method: METHODS["ensemble-variance"],
    }
    if latent_method is not None:
        methods[latent_method] = METHODS["logd-distance"]
    methods[tanimoto_method] = METHODS["tanimoto-distance"]
    methods["error-model"] = METHODS["error-model"]
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_WIDTH, 132 / 25.4), sharey=True)
    for ax, (endpoint, title) in zip(axes, ENDPOINTS.items(), strict=True):
        references = {
            "single": pd.read_csv(
                RESULTS_DIR / endpoint / f"{configuration}-probability/predictions.csv"
            ),
            "ensemble": pd.read_csv(
                RESULTS_DIR / endpoint / f"{configuration}-{ensemble_method}/predictions.csv"
            ),
        }
        pd.testing.assert_frame_equal(
            references["single"][[*KEYS, "y_true"]].sort_values(KEYS).reset_index(drop=True),
            references["ensemble"][[*KEYS, "y_true"]].sort_values(KEYS).reset_index(drop=True),
        )
        for method, (label, color, linestyle, source) in methods.items():
            predictions = load_predictions(endpoint, configuration, method, references[source])
            curves = fold_curves(predictions)
            mean = curves.mean(axis=0)
            std = curves.std(axis=0, ddof=1)
            ax.plot(COVERAGE, mean, color=color, linestyle=linestyle, label=label)
            ax.fill_between(
                COVERAGE,
                np.maximum(0, mean - std),
                mean + std,
                color=color,
                alpha=0.04,
                linewidth=0,
            )
        reference = references["single"]
        random_risk = (
            reference.assign(error=(reference["y_true"] - reference["y_pred"]).abs())
            .groupby("fold")["error"]
            .mean()
            .mean()
        )
        ax.axhline(random_risk, color="#c2bab5", linestyle="--", label="Random")
        oracle = fold_curves(reference, oracle=True).mean(axis=0)
        ax.plot(COVERAGE, oracle, color="#706b69", linestyle=":", label="Oracle")
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlabel("Fraction retained")
        ax.set_xlim(0.1, 1)
        ax.set_ylim(0, 0.5)
        ax.set_xticks([0.1, 0.25, 0.5, 0.75, 1])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean probability error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=(len(labels) + 1) // 2, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.23, wspace=0.12)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{configuration}-risk-coverage"
    fig.savefig(output.with_suffix(".png"))
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved {output}; lines: fold mean, bands: sample SD across seven folds")


if __name__ == "__main__":
    main()
