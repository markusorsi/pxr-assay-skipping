"""Plot true and false CYP3A4 liability flags on temporal and external test sets."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

RESULTS = Path(__file__).parents[2] / "results/selection"
SETUPS = {
    ("cyp3a4-induction", "tabicl-logd-2026-full"): "2026",
    ("cyp3a4-induction", "tabicl-logd-2025-2026-full"): "2025-2026",
    ("gred-cyp3a4-induction", "tabicl-logd-2026-full"): "Genentech",
}
THRESHOLDS = (0.50, 0.70, 0.90)
TABLE_ROWS = {
    "precision": "Precision",
    "recall_sensitivity": "Recall",
    "specificity": "Specificity",
}


def main() -> None:
    """Save three matched panels with counts and whole-test-set denominators."""
    tables = []
    for dataset, configuration in SETUPS:
        path = RESULTS / dataset / configuration / "metrics.csv"
        table = pd.read_csv(path).sort_values("threshold")
        if tuple(table["threshold"]) != THRESHOLDS or not table["n"].eq(table["n"].iloc[0]).all():
            raise ValueError(f"Unexpected thresholds or population: {path}")
        if not (table["tp"] + table["fp"]).eq(table["n_flagged"]).all():
            raise ValueError(f"Flag counts do not match: {path}")
        tables.append(table)

    apply_style()
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(DOUBLE_WIDTH * 0.85, 120 / 25.4),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.32},
        sharey="row",
    )
    positions = np.arange(len(THRESHOLDS))
    upper_limit = max(0.1, np.ceil(max(table["flag_rate"].max() for table in tables) * 13) / 10)
    for column, (title, table) in enumerate(zip(SETUPS.values(), tables, strict=True)):
        ax, table_ax = axes[:, column]
        n = int(table["n"].iloc[0])
        positives = table["tp"].to_numpy() / n
        negatives = table["fp"].to_numpy() / n
        ax.bar(positions, positives, width=0.6, color="#0b41cd", label="True-positive flags")
        ax.bar(
            positions,
            negatives,
            bottom=positives,
            width=0.6,
            color="#c2bab5",
            label="False-positive flags",
        )
        for index, (tp, fp) in enumerate(zip(table["tp"], table["fp"], strict=True)):
            if tp + fp and min(positives[index], negatives[index]) < upper_limit * 0.06:
                ax.annotate(
                    f"{tp} TP\n{fp} FP",
                    (index, positives[index] + negatives[index]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
                continue
            if tp:
                ax.text(
                    index, positives[index] / 2, str(tp), ha="center", va="center", color="white"
                )
            if fp:
                ax.text(
                    index,
                    positives[index] + negatives[index] / 2,
                    str(fp),
                    ha="center",
                    va="center",
                )
            if not tp and not fp:
                ax.text(index, 0.01, "0", ha="center")
        ax.set_title(
            f"{title}\nn = {n}, actives = {int(table['n_actives'].iloc[0])}", loc="left", pad=14
        )
        ax.set_ylim(0, upper_limit)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(positions, [f"≥{value:.2f}" for value in THRESHOLDS])
        ax.set_xlabel("Predicted active probability")
        ax.spines[["top", "right"]].set_visible(False)
        table_ax.set_xlim(-0.5, 2.5)
        table_ax.set_ylim(2.5, -0.5)
        table_ax.set_xticks([])
        table_ax.set_yticks(range(3), TABLE_ROWS.values())
        table_ax.tick_params(axis="both", length=0)
        table_ax.spines[:].set_visible(False)
        for row, metric in enumerate(TABLE_ROWS):
            for index, value in enumerate(table[metric]):
                label = f"{value:.0%}" if np.isfinite(value) else "—"
                table_ax.text(index, row, label, ha="center", va="center")
        print(f"{title}: n={n}, actives={int(table['n_actives'].iloc[0])}")
    axes[0, 0].set_ylabel("Fraction of all test compounds flagged")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.020), ncol=2)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.86, bottom=0.13, wspace=0.3)
    for table_ax in axes[1]:
        position = table_ax.get_position()
        table_ax.set_position([position.x0, position.y0 - 0.035, position.width, position.height])
    output = RESULTS.parent / "figures/diagnostics/selection/cyp3a4-positive-flags"
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix))
    plt.close(fig)


if __name__ == "__main__":
    main()
