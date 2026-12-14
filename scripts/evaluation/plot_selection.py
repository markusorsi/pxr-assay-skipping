"""Compare assay savings, NPV, and actives missed on temporal and gRED PXR holdouts.

Conformal setups use one fixed five-train/two-calibration split.
Probability-only setups fit all historical compounds.
Tuned thresholds are selected by cross-validation within those historical data.
"""

from math import ceil, floor
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "results/selection"
SETUPS = {
    ("internal-pxr", "tabicl-logd-2026"): ("2026 · conformal", "#1482fa"),
    ("internal-pxr", "tabicl-logd-2026-full"): ("2026 · full", "#0b41cd"),
    ("internal-pxr", "tabicl-logd-2025-2026"): ("2025-2026 · conformal", "#bc36f0"),
    ("internal-pxr", "tabicl-logd-2025-2026-full"): ("2025-2026 · full", "#7d0096"),
    ("gred-pxr", "raw"): ("gRED · raw", "#004f40"),
    ("gred-pxr", "platt"): ("gRED · Platt", "#65c7ad"),
    ("gred-pxr", "conformal-internal"): ("gRED · internal CP", "#007c6b"),
    ("gred-pxr", "conformal-gred"): ("gRED · local CP", "#00a17d"),
}
POLICIES = {
    "p<0.05": ("p <0.05", "o"),
    "p<0.10": ("p <0.10", "s"),
    "p<0.20": ("p <0.20", "D"),
    "tuned": ("Tuned threshold", "*"),
    "lac-90": ("LAC 90%", "^"),
    "lac-95": ("LAC 95%", "v"),
    "mondrian-lac-90": ("Mondrian 90%", "P"),
    "mondrian-lac-95": ("Mondrian 95%", "X"),
}
METRICS = {"npv": "Negative predictive value ↑", "active_miss_rate": "All actives missed ↓"}


def load_metrics(configuration: str, dataset: str = "internal-pxr") -> pd.DataFrame:
    """Require four conformal policies or three full-training probability policies."""
    if dataset == "gred-pxr":
        table = pd.read_csv(RESULTS / dataset / "tabicl-logd-calibration/metrics.csv")
        table = table.loc[table["setup"] == configuration]
        if len(table) != (3 if configuration in ("raw", "platt") else 4):
            raise ValueError(f"Missing gRED policies: {configuration}")
        if not table["n"].eq(table["n"].iloc[0]).all() or table["policy"].duplicated().any():
            raise ValueError("gRED policies must share the evaluation subset")
        return table.set_index("policy")
    table = pd.read_csv(RESULTS / dataset / configuration / "metrics.csv")
    if not configuration.endswith("-full"):
        if "rotation" in table or not table["policy"].eq("inactive-singleton").all():
            raise ValueError(f"Expected fixed-split conformal results: {configuration}")
        table["policy"] = (
            table["conformal_method"]
            + "-"
            + ((1 - table["alpha"]) * 100).round().astype(int).astype(str)
        )
    if table["policy"].duplicated().any():
        raise ValueError(f"Duplicate policies: {configuration}")
    expected = set(list(POLICIES)[:3] if configuration.endswith("-full") else list(POLICIES)[4:])
    if set(table["policy"]) != expected:
        raise ValueError(f"Unexpected policies: {configuration}")
    return table.set_index("policy")


def main() -> None:
    """Save one two-panel figure using the shared publication typography."""
    apply_style()
    summaries = {key: load_metrics(key[1], key[0]) for key in SETUPS}
    tuned = pd.read_csv(
        RESULTS / "internal-pxr/tabicl-logd-full-threshold-selection/metrics.csv"
    )
    for cohort, key in {
        "Roche 2026": ("internal-pxr", "tabicl-logd-2026-full"),
        "Roche 2025-2026": ("internal-pxr", "tabicl-logd-2025-2026-full"),
        "Genentech": ("gred-pxr", "raw"),
    }.items():
        rows = tuned.loc[tuned.cohort.eq(cohort)].set_index("policy")
        original = summaries[key]
        # Fixed and tuned rules must use identical full-model predictions and populations.
        columns = ["n", "n_actives", "n_skipped", "fn", "npv", "skip_rate", "active_miss_rate"]
        pd.testing.assert_frame_equal(
            rows.loc[original.index, columns], original[columns], check_dtype=False
        )
        assert len(rows) == 4 and not rows.index.duplicated().any()
        summaries[key] = pd.concat([original, rows.loc[["tuned"]]])
    combined = pd.concat(summaries.values())
    fig = plt.figure(figsize=(DOUBLE_WIDTH, 155 / 25.4))
    # Equal square panels with symmetric outer margins, including axis labels.
    axes = [fig.add_axes((left / 280, 46 / 155, 102 / 280, 102 / 155)) for left in (26, 158)]
    for key, (_, color) in SETUPS.items():
        summary = summaries[key]
        for policy, values in summary.iterrows():
            marker = POLICIES[policy][1]
            for ax, metric in zip(axes, METRICS, strict=True):
                ax.plot(
                    values["skip_rate"] * 100,
                    values[metric] * 100,
                    marker=marker,
                    linestyle="none",
                    color=color,
                    markersize=10 if policy == "tuned" else 6,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    clip_on=False,
                    zorder=3,
                )
    for ax, label in zip(axes, METRICS.values(), strict=True):
        ax.set_box_aspect(1)
        ax.set_xlabel("Assays skipped →")
        ax.set_ylabel(label)
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#dbd6d1")
        ax.grid(axis="y", color="#ede9e6", linewidth=0.6, zorder=0)
    # Start from a fixed range but widen it to the observed data, so points outside
    # the usual band are never clipped out of the panel.
    npv_min = min(90, floor(combined["npv"].min() * 10) * 10)
    miss_max = max(40, ceil(combined["active_miss_rate"].max() * 10) * 10)
    axes[0].set_ylim(npv_min, 100)
    axes[0].yaxis.set_major_locator(MultipleLocator(2 if npv_min >= 90 else 10))
    axes[1].set_ylim(0, miss_max)
    axes[1].yaxis.set_major_locator(MultipleLocator(10 if miss_max <= 60 else 20))
    setup_handles = [
        Line2D([], [], color=color, lw=3, label=label) for label, color in SETUPS.values()
    ]
    policy_handles = [
        Line2D([], [], marker=marker, color="#706b69", linestyle="none",
               markersize=10 if marker == "*" else 6, label=label)
        for label, marker in POLICIES.values()
    ]
    fig.legend(
        handles=setup_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.08),
        ncol=4,
        frameon=False,
    )
    fig.legend(
        handles=policy_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=8,
        frameon=False,
        columnspacing=1.2,
    )
    fig.canvas.draw()
    for ax in axes:
        box = ax.get_window_extent()
        assert abs(box.width - box.height) < 0.01
    assert abs(axes[0].get_window_extent().width - axes[1].get_window_extent().width) < 0.01
    output = RESULTS.parent / "figures/diagnostics/selection/selection-tradeoff"
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{extension}"))
    plt.close(fig)
    print(f"Saved {output}.png and .pdf")


if __name__ == "__main__":
    main()
