"""Plot reliability curves from pooled out-of-fold test predictions.

Ten equal-width probability bins are shared by every method. Curve points show
mean probability versus observed activity rate; empty bins are omitted. Count
tables show each method's sample counts using the same bins. These
are descriptive pooled curves, not fold means or confidence intervals.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/calibration"
OUTPUT_DIR = RESULTS_DIR.parent / "figures/diagnostics/calibration"
CONFIGURATIONS = (
    "rf-ecfp4",
    "xgboost-monroe",
    "tabicl-logd",
    "chemprop-logd-v2-monroe",
    "chemprop-logd-v2-joint",
)
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
METHODS = {
    "uncalibrated": ("Uncalibrated", "#706b69"),
    "platt": ("Platt", "#0b41cd"),
    "isotonic": ("Isotonic", "#bc36f0"),
    "beta": ("Beta", "#022366"),
    "temperature": ("Temperature", "#1482fa"),
    "venn-abers": ("Venn-Abers", "#007c6b"),
}
BINS = np.linspace(0, 1, 11)
KEYS = ["fold", "calibration_fold", "compound_id"]


def load_predictions(endpoint: str, configuration: str, method: str) -> pd.DataFrame:
    """Require seven test folds and one finite probability per held-out compound."""
    path = RESULTS_DIR / endpoint / f"{configuration}-{method}/predictions.csv"
    predictions = pd.read_csv(path)
    if predictions.duplicated(KEYS).any() or sorted(predictions["fold"].unique()) != list(range(7)):
        raise ValueError(f"Expected unique compound predictions across seven test folds: {path}")
    if not predictions["calibration_fold"].eq((predictions["fold"] + 1) % 7).all():
        raise ValueError(f"Unexpected calibration folds: {path}")
    if not predictions["calibration_method"].eq(method).all():
        raise ValueError(f"Unexpected calibration method: {path}")
    if not predictions["y_true"].isin([0, 1]).all():
        raise ValueError(f"Expected binary labels: {path}")
    probabilities = predictions["y_pred"].to_numpy(float)
    if not np.isfinite(probabilities).all() or not predictions["y_pred"].between(0, 1).all():
        raise ValueError(f"Invalid probabilities: {path}")
    return predictions.sort_values(KEYS).reset_index(drop=True)


def main() -> None:
    """Save one two-panel reliability figure per model, with per-bin count tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, default="tabicl-logd")
    args = parser.parse_args()
    apply_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(DOUBLE_WIDTH, 180 / 25.4),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.12},
    )
    for column, (endpoint, title) in enumerate(ENDPOINTS.items()):
        ax, counts_ax = axes[:, column]
        baseline = load_predictions(endpoint, args.configuration, "uncalibrated")
        ax.plot([0, 1], [0, 1], color="#c2bab5", linestyle="--", linewidth=1, zorder=0)
        for row, (method, (label, color)) in enumerate(METHODS.items()):
            predictions = load_predictions(endpoint, args.configuration, method)
            pd.testing.assert_frame_equal(
                predictions[[*KEYS, "y_true"]], baseline[[*KEYS, "y_true"]], check_exact=True
            )
            observed, probability = calibration_curve(
                predictions["y_true"],
                predictions["y_pred"],
                n_bins=len(BINS) - 1,
                strategy="uniform",
            )
            ax.plot(
                probability,
                observed,
                color=color,
                marker="o",
                markersize=4,
                label=label,
            )
            counts, _ = np.histogram(predictions["y_pred"], bins=BINS)
            for center, count in zip((BINS[:-1] + BINS[1:]) / 2, counts, strict=True):
                counts_ax.text(center, row, str(count), color=color, ha="center", va="center")
        ax.set_title(title, loc="left", pad=10)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.tick_params(axis="x", bottom=False)
        ax.spines["bottom"].set_visible(False)
        counts_ax.set_xlim(0, 1)
        counts_ax.set_ylim(len(METHODS) - 0.5, -0.5)
        counts_ax.set_yticks(range(len(METHODS)), [label for label, _ in METHODS.values()])
        counts_ax.tick_params(axis="y", length=0)
        counts_ax.spines["left"].set_visible(False)
        counts_ax.spines["bottom"].set_color("#dbd6d1")
        counts_ax.vlines(BINS, -0.5, len(METHODS) - 0.5, color="#f5f5f2", linewidth=0.6)
        counts_ax.set_xticks(np.linspace(0, 1, 6))
        counts_ax.set_xlabel("Predicted probability")
    axes[0, 0].set_ylabel("Observed active fraction")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, columnspacing=1.2)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.15, wspace=0.18)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{args.configuration}-reliability.png"
    fig.savefig(output)
    plt.close(fig)
    print(f"Saved {output}; pooled OOF test predictions, ten equal-width bins")


if __name__ == "__main__":
    main()
