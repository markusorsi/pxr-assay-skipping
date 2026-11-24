"""Compare calibration methods using model-level means and between-model SD.

Each model contributes its equal-weight seven-fold mean. ECE uses the benchmark's
ten equal-frequency bins; Brier score also reflects discrimination. Highlighting
the lowest mean is descriptive, not evidence of statistical superiority.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/calibration"
CONFIGURATIONS = (
    "rf-ecfp4",
    "xgboost-monroe",
    "tabicl-logd",
    "chemprop-logd-v2-monroe",
    "chemprop-logd-v2-joint",
)
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
METHODS = {
    "uncalibrated": "Uncalibrated",
    "platt": "Platt",
    "isotonic": "Isotonic",
    "beta": "Beta",
    "temperature": "Temperature",
    "venn-abers": "Venn-Abers",
}
METRICS = {"ece": "ECE ↓", "brier": "Brier score ↓"}


def load_metrics(endpoint: str) -> pd.DataFrame:
    """Require every model-method pair to have seven distinct test-fold scores."""
    rows = []
    for configuration in CONFIGURATIONS:
        for method in METHODS:
            path = RESULTS_DIR / endpoint / f"{configuration}-{method}/metrics.csv"
            table = pd.read_csv(path)
            folds = pd.to_numeric(table["fold"], errors="coerce")
            table = table.loc[folds.notna()]
            if sorted(folds.dropna().tolist()) != list(range(7)):
                raise ValueError(f"Expected seven distinct test folds: {path}")
            if not table["calibration_method"].eq(method).all():
                raise ValueError(f"Unexpected calibration method: {path}")
            if not np.isfinite(table[list(METRICS)].to_numpy(float)).all():
                raise ValueError(f"Nonfinite calibration scores: {path}")
            rows.append(
                {"configuration": configuration, "method": method, **table[list(METRICS)].mean()}
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Save endpoint rows and metric columns in the shared mean-and-whisker style."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_WIDTH * 0.8, 125 / 25.4), sharex="col")
    for row, (endpoint, title) in enumerate(ENDPOINTS.items()):
        scores = load_metrics(endpoint)
        for column, (metric, label) in enumerate(METRICS.items()):
            ax = axes[row, column]
            summary = scores.groupby("method")[metric].agg(["mean", "std"]).loc[list(METHODS)]
            best = summary["mean"].idxmin()
            for index, (method, values) in enumerate(summary.iterrows()):
                ax.errorbar(
                    values["mean"],
                    index,
                    xerr=values["std"],
                    fmt="o",
                    color="#0b41cd" if method == best else "#c2bab5",
                    markersize=6,
                    elinewidth=1.3,
                    capsize=0,
                    zorder=3,
                )
            ax.set_title(title, loc="left", pad=12)
            ax.set_yticks(range(len(METHODS)), METHODS.values())
            ax.invert_yaxis()
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#dbd6d1")
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=3, color="#c2bab5")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            if row == len(ENDPOINTS) - 1:
                ax.set_xlabel(label)
            print(f"{endpoint}, {metric}: lowest mean {best} ({summary.loc[best, 'mean']:.4f})")
    for column in range(len(METRICS)):
        axes[0, column].set_xlim(0, 0.20)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.92, bottom=0.12, hspace=0.55, wspace=0.5)
    output = RESULTS_DIR.parent / "figures/diagnostics/calibration/calibration-summary.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(f"Saved {output}; mean ± between-model SD of seven-fold model averages")


if __name__ == "__main__":
    main()
