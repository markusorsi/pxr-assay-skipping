"""Figure 3: four calibration summaries and two pooled reliability panels."""

from _common import capture, label, position, save, typography, vector


def main() -> None:
    summary = capture("plot_calibration_summary.py")
    summary.set_size_inches(180 / 25.4, 110 / 25.4)
    typography(summary)
    for i, ax in enumerate(summary.axes):
        row, column = divmod(i, 2)
        position(ax, 26 + column * 90, 65 - row * 52, 61, 30)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("ECE ↓" if column == 0 else "Brier score ↓", fontsize=8.5)
        label(summary, "ABCD"[i], 1 + column * 90, 107 - row * 52)

    reliability = capture("plot_calibration.py")
    reliability.set_size_inches(180 / 25.4, 125 / 25.4)
    typography(reliability)
    for column in range(2):
        position(reliability.axes[column], 27 + column * 79, 49, 71, 61)
        position(reliability.axes[column + 2], 27 + column * 79, 20, 71, 22)
        for text in reliability.axes[column + 2].texts:
            text.set_fontsize(7)
        label(reliability, "EF"[column], 1 + column * 90, 122)
    handles, labels = reliability.axes[0].get_legend_handles_labels()
    for legend in reliability.legends[:]:
        legend.remove()
    reliability.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=6,
        fontsize=7.5,
        columnspacing=0.8,
        handlelength=1.4,
    )
    save(4, 180, 235, [(vector(summary), 0, 125), (vector(reliability), 0, 0)])


if __name__ == "__main__":
    main()
