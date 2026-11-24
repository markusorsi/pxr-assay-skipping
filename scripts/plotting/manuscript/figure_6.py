"""Figure 5: CYP3A4 positive flags in the three evaluation cohorts."""

from _common import capture, label, position, save, typography, vector


def main() -> None:
    fig = capture("plot_cyp_flagging.py")
    fig.set_size_inches(180 / 25.4, 113 / 25.4)
    typography(fig)
    for column in range(3):
        position(fig.axes[column], 20 + column * 54, 44, 49, 53)
        position(fig.axes[column + 3], 20 + column * 54, 13, 49, 13)
        label(fig, "ABC"[column], 1 + column * 60, 110)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    for legend in fig.legends[:]:
        legend.remove()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2, fontsize=8)
    save(6, 180, 113, [(vector(fig), 0, 0)])


if __name__ == "__main__":
    main()
