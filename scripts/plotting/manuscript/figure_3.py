"""Figure 2: AURC summaries above TabICL-logD risk-coverage curves."""

from _common import capture, label, position, save, typography, vector


def main() -> None:
    summary = capture("plot_error_ranking_summary.py")
    summary.set_size_inches(180 / 25.4, 62 / 25.4)
    typography(summary)
    for i, ax in enumerate(summary.axes):
        position(ax, 35 + i * 90, 12, 52, 37)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("AURC ↓", fontsize=8.5)
        label(summary, "AB"[i], 1 + i * 90, 59)

    curves = capture("plot_error_ranking.py")
    curves.set_size_inches(180 / 25.4, 98 / 25.4)
    typography(curves)
    for i, ax in enumerate(curves.axes):
        position(ax, 15 + i * 87, 25, 74, 59)
        label(curves, "CD"[i], 1 + i * 90, 94)
    handles, labels = curves.axes[0].get_legend_handles_labels()
    for legend in curves.legends[:]:
        legend.remove()
    curves.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        fontsize=7.5,
        columnspacing=1,
        handlelength=2,
    )
    save(3, 180, 160, [(vector(summary), 0, 98), (vector(curves), 0, 0)])


if __name__ == "__main__":
    main()
