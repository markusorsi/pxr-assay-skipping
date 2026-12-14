"""Create SI artwork from saved results; never save into source result directories."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter

from ddi_toolbox.evaluation.plotting import apply_style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures/supplementary"
sys.path.insert(0, str(ROOT / "src"))

MODELS = ["rf-ecfp4", "xgboost-monroe", "chemprop-logd-v2-monroe", "chemprop-logd-v2-joint"]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/evaluation" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(fig, number):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"figure_s{number}.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(path.relative_to(ROOT))


def captured(name, model):
    mod = module(name)
    figures = []

    def retain(fig, *args, **kwargs):
        if fig not in figures:
            figures.append(fig)

    with (
        patch.object(Figure, "savefig", retain),
        patch.object(sys, "argv", [name, "--configuration", model]),
    ):
        mod.main()
    assert len(figures) == 1
    return figures[0]


def main():
    for i, model in enumerate(MODELS, 1):
        fig = captured("plot_error_ranking", model)
        fig.set_size_inches(180 / 25.4, 100 / 25.4)
        for t in fig.findobj(Text):
            t.set_fontsize(8)
        fig.subplots_adjust(left=0.10, right=0.985, bottom=0.27, top=0.89, wspace=0.12)
        for ax in fig.axes:
            ax.xaxis.label.set_fontsize(8.5)
            ax.yaxis.label.set_fontsize(8.5)
        for x, letter in [(0.01, "A"), (0.52, "B")]:
            fig.text(x, 0.98, letter, weight="bold", size=10, va="top")
        save(fig, i)
    for i, model in enumerate(MODELS, 5):
        fig = captured("plot_calibration", model)
        fig.set_size_inches(180 / 25.4, 137 / 25.4)
        for t in fig.findobj(Text):
            t.set_fontsize(7.5)
        fig.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.91, wspace=0.22, hspace=0.15)
        # Both panels share the same method categories, so drop the duplicate y labels.
        fig.axes[3].tick_params(axis="y", labelleft=False)
        for legend in fig.legends:
            legend.remove()
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
        for x, letter in [(0.01, "A"), (0.53, "B")]:
            fig.text(x, 0.98, letter, weight="bold", size=10, va="top")
        save(fig, i)
    cp = module("plot_conformal")
    for i, model in enumerate(MODELS, 9):
        apply_style()
        fig = plt.figure(figsize=(180 / 25.4, 148 / 25.4))
        for col, (endpoint, title) in enumerate(cp.ENDPOINTS.items()):
            ax = fig.add_axes([0.17 + col * 0.42, 0.51, 0.38, 0.39])
            counts, cells, labels = [], [], []
            for method in cp.METHODS:
                data = cp.load_predictions(endpoint, model, method)
                for alpha in cp.ALPHAS:
                    g = data[data.alpha == alpha]
                    neg = g.contains_0 & ~g.contains_1
                    pos = g.contains_1 & ~g.contains_0
                    y = g.y_true.eq(1)
                    tp = (pos & y).sum()
                    fn = (neg & y).sum()
                    counts.append(
                        [
                            neg.mean(),
                            pos.mean(),
                            (g.contains_0 & g.contains_1).mean(),
                            (~g.contains_0 & ~g.contains_1).mean(),
                        ]
                    )
                    cells.append(
                        [
                            f"{neg.sum()}",
                            f"{pos.sum()}",
                            f"{100 * (neg | pos).mean():.1f}",
                            f"{100 * (neg.sum() - fn) / neg.sum():.1f}" if neg.any() else "—",
                            f"{100 * tp / pos.sum():.1f}" if pos.any() else "—",
                            f"{100 * tp / y.sum():.1f}",
                            f"{100 * fn / y.sum():.1f}",
                        ]
                    )
                    labels.append(f"{1 - alpha:.0%}")
            bottom = np.zeros(6)
            for j, (label, color) in enumerate(
                [
                    ("Inactive singleton", "#0b41cd"),
                    ("Active singleton", "#00a17d"),
                    ("Ambiguous", "#c2bab5"),
                    ("Empty", "#706b69"),
                ]
            ):
                values = np.array(counts)[:, j]
                ax.bar(range(6), values, bottom=bottom, color=color, label=label, width=0.72)
                bottom += values
            assert np.allclose(bottom, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks(range(6), labels, fontsize=7.5)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.tick_params(axis="y", labelsize=8, labelleft=col == 0)
            if col == 0:
                ax.set_ylabel("All compounds", fontsize=8.5)
            ax.set_title(title, fontsize=9, pad=10)
            for x, label in [(1, "LAC"), (4, "Mondrian")]:
                ax.text(
                    x, -0.13, label, ha="center", fontsize=7.5, transform=ax.get_xaxis_transform()
                )
            tax = fig.add_axes([0.17 + col * 0.42, 0.15, 0.38, 0.26])
            tax.axis("off")
            names = [
                "Inactive n",
                "Active n",
                "Singleton %",
                "NPV %",
                "Precision %",
                "Actives identified %¹",
                "Actives inactive %¹",
            ]
            table = tax.table(
                cellText=np.array(cells).T,
                rowLabels=names if col == 0 else None,
                cellLoc="center",
                bbox=[0, 0, 1, 1],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            for cell in table.get_celld().values():
                cell.set_edgecolor("#dddddd")
                cell.set_linewidth(0.35)
        fig.text(0.01, 0.98, "A", weight="bold", size=10, va="top")
        fig.text(0.57, 0.98, "B", weight="bold", size=10, va="top")
        fig.text(
            0.5,
            0.105,
            "¹ Denominator: all measured actives (PXR: 454; CYP3A4: 197).",
            ha="center",
            size=7,
        )
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
        save(fig, i)

    for name in ["plot_model_utility.py", "plot_similarity_utility.py"]:
        subprocess.run([sys.executable, str(Path(__file__).with_name(name))], check=True)


if __name__ == "__main__":
    main()
