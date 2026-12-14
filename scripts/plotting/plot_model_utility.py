"""Plot historical MCC against temporal PXR assay savings and missed actives."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

SOURCE = Path("results/selection/internal-pxr/model-comparison")
OUTPUT = Path("results/figures/supplementary")
MODELS = {
    "rf-ecfp4": ("RF\u2013ECFP4", "#0b41cd"),
    "xgboost-monroe": ("XGBoost\u2013Monroe", "#007c6b"),
    "tabicl-logd": ("TabICL\u2013logD", "#ed4a0d"),
    "chemprop-logd-monroe": ("Chemprop\u2013logD + Monroe", "#7d0096"),
    "chemprop-joint": ("Joint Chemprop\u2013logD", "#c40000"),
}
POLICIES = {
    "p<0.05": ("p < 0.05", "o"),
    "p<0.10": ("p < 0.10", "s"),
    "p<0.20": ("p < 0.20", "^"),
    "tuned": ("Tuned", "*"),
}


def main() -> None:
    """Show both outcomes without combining them into an assumed utility score."""
    data = pd.read_csv(SOURCE / "metrics.csv")
    assert len(data) == 80 and set(data.model) == set(MODELS)
    assert not data.duplicated(["model", "period", "role", "policy"]).any()
    apply_style()
    figure, axes = plt.subplots(2, 3, figsize=(DOUBLE_WIDTH, 6.8), sharex="col", sharey=True)
    selections = []
    for row, period in enumerate(("2026", "2025-2026")):
        holdout = data.loc[(data.period == period) & (data.role == "holdout")]
        historical = data.loc[
            (data.period == period) & (data.role == "historical") & (data.policy == "tuned")
        ]
        assert (historical.active_miss_rate <= 0.1).all()
        choices = {
            "MCC": historical.loc[historical.historical_mcc.idxmax(), "model"],
            "Historical assay savings": historical.loc[historical.skip_rate.idxmax(), "model"],
        }
        for criterion, model in choices.items():
            chosen = holdout.loc[(holdout.model == model) & (holdout.policy == "tuned")].iloc[0]
            selection = historical.loc[historical.model == model].iloc[0]
            selections.append(
                {
                    "period": period,
                    "criterion": criterion,
                    "historical_skip_rate": selection.skip_rate,
                    "historical_active_miss_rate": selection.active_miss_rate,
                    **chosen.to_dict(),
                }
            )
        for col, (xmetric, metric, xlabel, ylabel) in enumerate(
            (
                ("historical_mcc", "skip_rate", "Historical CV MCC", "Assays skipped (%)"),
                ("historical_mcc", "active_miss_rate", "Historical CV MCC", "Actives missed (%)"),
                ("skip_rate", "active_miss_rate", "Assays skipped (%)", "Actives missed (%)"),
            )
        ):
            ax = axes[row, col]
            for model, (_label, colour) in MODELS.items():
                values = holdout.loc[holdout.model == model]
                # In the two MCC panels a model's policies all share one x value, so the
                # markers form a vertical column; only the third panel spreads them.
                for policy, (_, marker) in POLICIES.items():
                    point = values.loc[values.policy == policy].iloc[0]
                    ax.scatter(
                        point[xmetric] * (100 if col == 2 else 1),
                        100 * point[metric],
                        marker=marker,
                        s=75 if policy == "tuned" else 32,
                        color=colour,
                        edgecolors="white",
                        linewidths=0.55,
                        zorder=3,
                        clip_on=False,
                    )
            ax.set(
                xlabel=xlabel,
                ylabel=ylabel,
                title=f"Roche {period.replace('-', '\u2013')}",
            )
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
            if col < 2:
                ax.set_xlim(0.4, 0.6)
                ax.set_xticks([0.4, 0.5, 0.6])
            else:
                ax.set_xlim(0, 100)
                ax.set_xticks(range(0, 101, 20))
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.grid(axis="y", color="#dbd6d1", linewidth=0.5)
            ax.text(
                -0.12,
                1.06,
                "ABCDEF"[3 * row + col],
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=13,
            )
            if col > 0:
                ax.axhline(10, color="#c2bab5", linestyle=":", linewidth=0.8, zorder=0)
    model_handles = [
        Line2D([], [], marker="o", color=color, linestyle="none", label=label)
        for label, color in MODELS.values()
    ]
    policy_handles = [
        Line2D(
            [],
            [],
            marker=marker,
            color="#706b69",
            linestyle="none",
            label=label,
            markersize=9 if marker == "*" else 6,
        )
        for label, marker in POLICIES.values()
    ]
    figure.legend(
        handles=model_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=5,
        columnspacing=1.0,
        handletextpad=0.4,
        frameon=False,
        fontsize=9,
    )
    figure.legend(
        handles=policy_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.065, right=0.98, top=0.93, bottom=0.23, wspace=0.40, hspace=0.48)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / "figure_s13.pdf")
    plt.close(figure)
    pd.DataFrame(selections).to_csv(SOURCE / "model-selection.csv", index=False)


if __name__ == "__main__":
    main()
