"""Figure 4: class-specific assignments from unchanged OOF predictions."""

import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import ROOT, label, position, save, vector
from matplotlib.ticker import PercentFormatter

from ddi_toolbox.evaluation.plotting import apply_style


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "source_conformal", ROOT / "scripts/evaluation/plot_conformal.py"
    )
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    apply_style()
    fig = plt.figure(figsize=(180 / 25.4, 157 / 25.4))
    outcomes = [
        ("Inactive singleton", "#0b41cd"),
        ("Active singleton", "#00a17d"),
        ("Ambiguous", "#c2bab5"),
        ("Empty", "#706b69"),
    ]
    names = [
        "Inactive n",
        "Active n",
        "Singleton %",
        "NPV %",
        "Precision %",
        "Actives identified %",
        "Actives inactive %",
        "Coverage %",
    ]
    for column, (endpoint, title) in enumerate(source.ENDPOINTS.items()):
        ax = fig.add_axes([0, 0, 1, 1])
        position(ax, 17 if column == 0 else 108, 79, 70, 63)
        counts, cells, columns = [], [], []
        reference = None
        for method in source.METHODS:
            data = source.load_predictions(endpoint, "tabicl-logd", method)
            keys = data[[*source.KEYS, "alpha", "y_true"]]
            if reference is not None:
                pd.testing.assert_frame_equal(keys, reference)
            reference = keys
            for alpha in source.ALPHAS:
                g = data.loc[data.alpha == alpha]
                inactive = g.contains_0 & ~g.contains_1
                active = g.contains_1 & ~g.contains_0
                ambiguous = g.contains_0 & g.contains_1
                empty = ~g.contains_0 & ~g.contains_1
                true_active = g.y_true.eq(1)
                tp, fn = (active & true_active).sum(), (inactive & true_active).sum()
                n0, n1, total_active = inactive.sum(), active.sum(), true_active.sum()
                counts.append(np.array([n0, n1, ambiguous.sum(), empty.sum()]) / len(g))
                covered = (g.contains_1 & true_active) | (g.contains_0 & ~true_active)
                # Class-specific rates use ALL measured actives, not only singletons.
                cells.append(
                    [
                        str(n0),
                        str(n1),
                        f"{100 * (n0 + n1) / len(g):.1f}",
                        f"{100 * (n0 - fn) / n0:.1f}",
                        f"{100 * tp / n1:.1f}",
                        f"{100 * tp / total_active:.1f}",
                        f"{100 * fn / total_active:.1f}",
                        f"{100 * covered.mean():.1f}",
                    ]
                )
                columns.append(f"{1 - alpha:.0%}")
        counts = np.array(counts)
        assert np.allclose(counts.sum(axis=1), 1)
        bottom = np.zeros(6)
        for k, (name, color) in enumerate(outcomes):
            ax.bar(np.arange(6), counts[:, k], bottom=bottom, color=color, label=name, width=0.72)
            bottom += counts[:, k]
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.5, 5.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(range(6), columns, fontsize=7)
        for x, name in ((1, "LAC"), (4, "Mondrian")):
            ax.text(x, -0.12, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_title(title, fontsize=9, pad=10)
        if column == 0:
            ax.set_ylabel("All compounds", fontsize=8)
        else:
            ax.tick_params(axis="y", labelleft=False)
        table_ax = fig.add_axes([0, 0, 1, 1])
        position(table_ax, 32 + column * 76, 22, 70, 43)
        table_ax.axis("off")
        table = table_ax.table(
            cellText=np.array(cells).T,
            rowLabels=names if column == 0 else None,
            cellLoc="center",
            bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        for (row, _col), cell in table.get_celld().items():
            cell.set_edgecolor("#dddddd")
            cell.set_linewidth(0.35)
            if row in (3, 4):
                cell.get_text().set_weight("bold")
        label(fig, "AB"[column], 1 + column * 102, 153)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=4, fontsize=7.5
    )
    save(5, 180, 157, [(vector(fig), 0, 0)])


if __name__ == "__main__":
    main()
