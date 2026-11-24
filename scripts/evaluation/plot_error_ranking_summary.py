"""Compare UQ methods using model-level mean AURC and between-model SD."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddi_toolbox.evaluation.plotting import SINGLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/error-ranking"
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
CONFIGURATIONS = (
    "rf-ecfp4",
    "xgboost-monroe",
    "tabicl-logd",
    "chemprop-logd-v2-monroe",
    "chemprop-logd-v2-joint",
)
METHODS = {
    "probability": "Probability",
    "ensemble-variance": "Ensemble variance",
    "error-model": "Error model",
    "latent-distance": "Latent-space distance",
    "tanimoto-distance": "Tanimoto distance",
    "random": "Random",
}
ALIASES = {
    "logd-distance": "latent-distance",
    "monroe-distance": "latent-distance",
    "tanimoto": "tanimoto-distance",
    "ensemble": "ensemble-variance",
}


def load_metrics(endpoint: str) -> pd.DataFrame:
    """Read fold-level AURC, excluding pooled overall metrics."""
    rows = []
    for configuration in CONFIGURATIONS:
        for path in sorted((RESULTS_DIR / endpoint).glob(f"{configuration}-*/metrics.csv")):
            method = path.parent.name.removeprefix(configuration + "-")
            method = ALIASES.get(method, method)
            if method not in METHODS:
                raise ValueError(f"Unknown uncertainty method: {path}")
            metrics = pd.read_csv(path)
            folds = pd.to_numeric(metrics["fold"], errors="coerce")
            metrics = metrics.loc[folds.notna()]
            if sorted(folds.dropna().tolist()) != list(range(7)):
                raise ValueError(f"Expected seven distinct test folds: {path}")
            values = metrics["aurc"].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite AURC: {path}")
            rows.append(
                {
                    "configuration": configuration,
                    "method": method,
                    "mean": values.mean(),
                }
            )
    table = pd.DataFrame(rows)
    if table.duplicated(["configuration", "method"]).any():
        raise ValueError(f"Duplicate model-method results: {endpoint}")
    return table


def main() -> None:
    """Save two endpoint panels showing model-level mean AURC and between-model SD."""
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_WIDTH, 125 / 25.4), sharex=True)
    upper_limit = 0.0
    for ax, (endpoint, title) in zip(axes, ENDPOINTS.items(), strict=True):
        metrics = load_metrics(endpoint)
        summary = metrics.groupby("method")["mean"].agg(["mean", "std"]).loc[list(METHODS)]
        best = summary["mean"].idxmin()
        for index, (method, row) in enumerate(summary.iterrows()):
            color = "#0b41cd" if method == best else "#c2bab5"
            ax.errorbar(
                row["mean"],
                index,
                xerr=row["std"],
                fmt="o",
                color=color,
                markersize=6,
                elinewidth=1.3,
                capsize=0,
                zorder=3,
            )
        ax.set_title(title, loc="left", pad=12)
        ax.set_yticks(range(len(summary)), [METHODS[method] for method in summary.index])
        upper_limit = max(upper_limit, float((summary["mean"] + summary["std"]).max()))
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_color("#dbd6d1")
        ax.tick_params(axis="x", length=3, color="#c2bab5")
    axes[0].set_xlim(0, upper_limit * 1.05)
    axes[1].set_xlabel("AURC ↓")
    fig.subplots_adjust(left=0.33, right=0.98, top=0.92, bottom=0.12, hspace=0.55)
    output = RESULTS_DIR.parent / "figures/diagnostics/error-ranking/aurc-summary.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(f"Saved {output}; summary: model mean ± between-model SD")


if __name__ == "__main__":
    main()
