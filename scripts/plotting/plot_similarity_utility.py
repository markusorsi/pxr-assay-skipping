"""Plot PXR assay-skipping outcomes in nearest-neighbour similarity intervals."""

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from ddi_toolbox.evaluation.chemical_space import nearest_similarities, sha256
from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style
from ddi_toolbox.evaluation.selection import evaluate_selection

SOURCE = Path("results/selection/internal-pxr/tabicl-logd-full-threshold-selection")
TRAINING = Path("results/selection/internal-pxr/tabicl-logd-2026-full/split.csv")
OUTPUT = Path("results/figures/supplementary")
ANALYSIS = Path("results/selection/internal-pxr/similarity-strata")
COHORTS = {"Roche 2026": (586, 76), "Genentech": (812, 381)}
POLICIES = ("p<0.05", "tuned")
EDGES = np.arange(11) / 10
METRICS = {
    "skip_rate": ("Assays skipped", "#0b41cd"),
    "active_miss_rate": ("Actives missed", "#ed4a0d"),
}


def summarize(decisions: pd.DataFrame) -> pd.DataFrame:
    """Return within-bin rates; undefined rates remain missing, not zero.

    Intervals include their lower bound and exclude their upper bound, except
    the final interval, which includes similarity 1.0.
    """
    if not decisions.max_tanimoto.between(0, 1).all():
        raise ValueError("Expected nearest-neighbour similarities between zero and one")
    decisions = decisions.assign(
        bin=np.minimum(np.searchsorted(EDGES, decisions.max_tanimoto, side="right") - 1, 9)
    )
    rows = []
    for (cohort, policy), group in decisions.groupby(["cohort", "policy"], sort=False):
        assert group.threshold.eq(group.threshold.iloc[0]).all()
        for index in range(10):
            subset = group.loc[group.bin == index]
            metrics = {
                "n": 0,
                "n_actives": 0,
                "n_skipped": 0,
                "fn": 0,
                "skip_rate": np.nan,
                "active_miss_rate": np.nan,
            }
            if not subset.empty:
                evaluated = evaluate_selection(subset).iloc[0]
                metrics = {name: evaluated[name] for name in metrics}
            rows.append(
                {
                    "cohort": cohort,
                    "policy": policy,
                    "threshold": group.threshold.iloc[0],
                    "bin": index,
                    "lower": EDGES[index],
                    "upper": EDGES[index + 1],
                    **metrics,
                }
            )
    return pd.DataFrame(rows).rename(columns={"fn": "n_missed"})


def plot(summary: pd.DataFrame) -> None:
    """Show fixed and tuned rules with identical bins and percentage axes."""
    apply_style()
    figure, axes = plt.subplots(2, 2, figsize=(DOUBLE_WIDTH, 8.2), sharex=True, sharey=True)
    positions = np.arange(10)
    labels = [f"{lo:.1f}\u2013{hi:.1f}" for lo, hi in pairwise(EDGES)]
    for row, policy in enumerate(POLICIES):
        for col, cohort in enumerate(COHORTS):
            ax = axes[row, col]
            values = summary.loc[(summary.cohort == cohort) & (summary.policy == policy)]
            values = values.sort_values("bin")
            for offset, (metric, (_label, color)) in zip(
                (-0.18, 0.18), METRICS.items(), strict=True
            ):
                x = positions + offset
                rates = 100 * values[metric].to_numpy()
                ax.bar(x, rates, width=0.34, color=color, zorder=2)
                # A short coloured line distinguishes an observed zero from missing data.
                zero = rates == 0
                ax.plot(x[zero], rates[zero], "_", color=color, markersize=5, clip_on=False)
                for position in x[np.isnan(rates)]:
                    ax.text(position, 2, "\u2013", ha="center", color="#706b69", fontsize=8)
            threshold = values.threshold.iloc[0]
            rule = "p < 0.05" if policy == "p<0.05" else f"Tuned: p < {threshold:.3f}"
            ax.set_title(f"{cohort}  |  {rule}", pad=38)
            ax.text(
                -0.12,
                1.20,
                "ABCD"[2 * row + col],
                transform=ax.transAxes,
                fontsize=13,
                fontweight="bold",
            )
            ax.text(0, 1.10, "Compounds / actives", transform=ax.transAxes, fontsize=8)
            for position, count, actives in zip(positions, values.n, values.n_actives, strict=True):
                ax.text(
                    position,
                    1.025,
                    f"{int(count)}/{int(actives)}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    fontsize=8,
                )
            ax.set(xlim=(-0.6, 9.6), ylim=(0, 100), ylabel="Within-bin percentage (%)")
            ax.set_yticks(range(0, 101, 20))
            ax.set_xticks(positions, labels, rotation=55, ha="right", fontsize=9)
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.set_xlabel("Maximum Tanimoto similarity to training compounds")
    figure.legend(
        handles=[Patch(facecolor=color, label=label) for label, color in METRICS.values()],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
    )
    figure.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.17, wspace=0.24, hspace=0.85)
    figure.savefig(OUTPUT / "figure_s14.pdf")
    plt.close(figure)


def main() -> None:
    """Reuse Figure 7 decisions and compute similarities to their actual training set."""
    saved = pd.read_csv(SOURCE / "predictions.csv")
    decisions = saved.loc[
        saved.period.eq("2026") & saved.cohort.isin(COHORTS) & saved.policy.isin(POLICIES)
    ].copy()
    training = pd.read_csv(TRAINING)
    reference = training.loc[training.role == "train", "smiles"].tolist()
    assert len(reference) == len(set(reference)) == 1234
    for cohort, (count, actives) in COHORTS.items():
        fixed = decisions.loc[(decisions.cohort == cohort) & (decisions.policy == "p<0.05")]
        tuned = decisions.loc[(decisions.cohort == cohort) & (decisions.policy == "tuned")]
        pd.testing.assert_frame_equal(
            fixed[["smiles", "y_true", "y_pred"]].reset_index(drop=True),
            tuned[["smiles", "y_true", "y_pred"]].reset_index(drop=True),
        )
        assert fixed.smiles.is_unique and len(fixed) == count and fixed.y_true.sum() == actives
    assert (decisions.decision.eq("skip") == decisions.y_pred.lt(decisions.threshold)).all()
    thresholds = decisions.loc[decisions.policy == "tuned", "threshold"]
    assert thresholds.eq(thresholds.iloc[0]).all()
    compounds = decisions[["cohort", "smiles"]].drop_duplicates()
    compounds["max_tanimoto"] = nearest_similarities(compounds.smiles.tolist(), reference)
    decisions = decisions.merge(compounds, on=["cohort", "smiles"], validate="many_to_one")
    summary = summarize(decisions)
    # Summing the similarity bins must reproduce the saved Figure 7 totals exactly;
    # any mismatch means the stratification dropped or double-counted compounds.
    totals = summary.groupby(["cohort", "policy"])[
        ["n", "n_actives", "n_skipped", "n_missed"]
    ].sum()
    expected = pd.read_csv(SOURCE / "metrics.csv").rename(columns={"fn": "n_missed"})
    expected = expected.loc[expected.period.eq("2026")].set_index(["cohort", "policy"])
    pd.testing.assert_frame_equal(
        totals, expected.loc[totals.index, totals.columns], check_dtype=False
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(ANALYSIS / "similarity-utility.csv", index=False)
    plot(summary)
    threshold = decisions.loc[decisions.policy == "tuned", "threshold"].iloc[0]
    inputs = [SOURCE / "predictions.csv", SOURCE / "metrics.csv", TRAINING, Path(__file__)]
    (ANALYSIS / "provenance.json").write_text(
        json.dumps(
            {
                "sha256": {str(path): sha256(path) for path in inputs},
                "revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "seed": 42,
                "fingerprint_bits": 2048,
                "radius": 2,
                "chirality": False,
                "similarity_bin_edges": EDGES.tolist(),
                "tuned_threshold": threshold,
            },
            indent=2,
        )
        + "\n"
    )
    print(totals.to_string())


if __name__ == "__main__":
    main()
