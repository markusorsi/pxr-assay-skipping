"""Figure 1: paired classification rankings, using the original statistical routine."""

from _common import capture, label, position, save, typography, vector


def main() -> None:
    panels = []
    for index, (endpoint, title) in enumerate(
        [("internal-pxr", "PXR activation"), ("cyp3a4-induction", "CYP3A4 induction")]
    ):
        fig = capture("plot_classification.py", "plot_endpoint", (endpoint,))
        fig.set_size_inches(88 / 25.4, 185 / 25.4)
        typography(fig, 7.5)
        ax = fig.axes[0]
        position(ax, 35, 12, 51, 162)
        # Correct the display-only shorthand to the model version in the Methods.
        labels = [t.get_text().replace("Uni-Mol", "Uni-Mol2") for t in ax.get_yticklabels()]
        ax.set_yticks(ax.get_yticks(), labels)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_title(title, loc="left", fontsize=9, pad=9)
        label(fig, "AB"[index], 1, 181)
        panels.append((vector(fig), index * 92, 0))
    save(2, 180, 185, panels)


if __name__ == "__main__":
    main()
