"""PXR policy figure (Figure 7 in the revised manuscript), including tuned thresholds."""

from _common import capture, label, position, save, typography, vector


def main() -> None:
    fig = capture("plot_selection.py")
    fig.set_size_inches(180 / 25.4, 130 / 25.4)
    typography(fig)
    for i, ax in enumerate(fig.axes):
        position(ax, 16 + i * 89, 55, 67, 67)
        label(fig, "AB"[i], 1 + i * 90, 128)
    setup, policies = fig.legends
    setup_handles = setup.legend_handles
    setup_labels = [t.get_text().replace("gRED", "Genentech") for t in setup.get_texts()]
    policy_handles = policies.legend_handles
    policy_labels = [t.get_text() for t in policies.get_texts()]
    # Probability rules on the first row, conformal rules on the second.
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    setup.remove()
    policies.remove()
    fig.legend(
        handles=setup_handles,
        labels=setup_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.12),
        ncol=4,
        fontsize=7.5,
        columnspacing=0.8,
        handlelength=1.5,
    )
    fig.legend(
        handles=[policy_handles[i] for i in order],
        labels=[policy_labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=4,
        fontsize=7.5,
        columnspacing=0.8,
        handlelength=1,
    )
    fig.canvas.draw()
    boxes = [ax.get_window_extent() for ax in fig.axes]
    assert all(abs(box.width - box.height) < 0.01 for box in boxes)
    assert abs(boxes[0].width - boxes[1].width) < 0.01
    save(7, 180, 130, [(vector(fig), 0, 0)])


if __name__ == "__main__":
    main()
