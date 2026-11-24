"""Plot pooled OOF conformal outcomes and singleton performance.

Stacked bars partition all compounds into correct singletons, incorrect
singletons, ambiguous sets, and empty sets. The table evaluates classification
on singletons only, with original probabilities for AUROC and AUPRC. Coverage
counts every set containing the true label, including ambiguous sets.
Target coverage is 1 - alpha; neither coverage nor singleton accuracy is a CI.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/conformal"
OUTPUT_DIR = RESULTS_DIR.parent / "figures/diagnostics/conformal"
CONFIGURATIONS = (
    "rf-ecfp4",
    "xgboost-monroe",
    "tabicl-logd",
    "chemprop-logd-v2-monroe",
    "chemprop-logd-v2-joint",
)
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
METHODS = {"lac": "LAC", "mondrian-lac": "Mondrian"}
ALPHAS = (0.20, 0.10, 0.05)
OUTCOMES = {
    "correct": ("Correct singleton", "#0b41cd"),
    "incorrect": ("Incorrect singleton", "#ed4a0d"),
    "ambiguous": ("Ambiguous", "#c2bab5"),
    "empty": ("Empty", "#706b69"),
}
KEYS = ["fold", "calibration_fold", "compound_id"]
TABLE_ROWS = {
    "coverage": ("Coverage", ".0%"),
    "singleton_n": ("Singleton n", ".0f"),
    "singleton_rate": ("Singleton rate", ".0%"),
    "active_fraction": ("Active fraction", ".0%"),
    "accuracy": ("Accuracy", ".0%"),
    "mcc": ("MCC", ".2f"),
    "auroc": ("AUROC", ".2f"),
    "auprc": ("AUPRC", ".2f"),
    "precision": ("Precision", ".2f"),
    "npv": ("NPV", ".2f"),
    "recall": ("Recall / sensitivity", ".2f"),
    "specificity": ("Specificity", ".2f"),
}
HIGHLIGHT_METRICS = {"singleton_rate", "precision", "npv"}


def singleton_scores(group: pd.DataFrame) -> dict[str, float | int]:
    """Score singleton labels and their original probabilities using scikit-learn."""
    selected = group.loc[group["contains_0"] ^ group["contains_1"]]
    scores: dict[str, float | int] = {key: np.nan for key in TABLE_ROWS if key != "coverage"}
    scores["singleton_n"] = len(selected)
    scores["singleton_rate"] = len(selected) / len(group)
    if selected.empty:
        return scores
    labels = selected["y_true"].to_numpy(int)
    predicted_labels = selected["contains_1"].to_numpy(int)
    probabilities = selected["y_pred"].to_numpy(float)
    two_classes = np.unique(labels).size == 2
    scores.update(
        {
            "active_fraction": labels.mean(),
            "accuracy": accuracy_score(labels, predicted_labels),
            "mcc": matthews_corrcoef(labels, predicted_labels) if two_classes else np.nan,
            "auroc": roc_auc_score(labels, probabilities) if two_classes else np.nan,
            "auprc": average_precision_score(labels, probabilities) if two_classes else np.nan,
            "precision": precision_score(labels, predicted_labels, zero_division=np.nan),
            "npv": precision_score(labels, predicted_labels, pos_label=0, zero_division=np.nan),
            "recall": recall_score(labels, predicted_labels, zero_division=np.nan),
            "specificity": recall_score(
                labels, predicted_labels, pos_label=0, zero_division=np.nan
            ),
        }
    )
    return scores


def load_predictions(endpoint: str, configuration: str, method: str) -> pd.DataFrame:
    """Require matched OOF compounds across targets and valid binary prediction sets."""
    path = RESULTS_DIR / endpoint / f"{configuration}-{method}/predictions.csv"
    table = pd.read_csv(path)
    if table.duplicated([*KEYS, "alpha"]).any():
        raise ValueError(f"Duplicate OOF prediction sets: {path}")
    if sorted(table["alpha"].unique()) != sorted(ALPHAS):
        raise ValueError(f"Unexpected alpha values: {path}")
    if not table["conformal_method"].eq(method).all() or not table["y_true"].isin([0, 1]).all():
        raise ValueError(f"Unexpected method or labels: {path}")
    if not np.isfinite(table["y_pred"]).all() or not table["y_pred"].between(0, 1).all():
        raise ValueError(f"Invalid original probabilities: {path}")
    if not table["calibration_fold"].eq((table["fold"] + 1) % 7).all():
        raise ValueError(f"Unexpected calibration folds: {path}")
    for column in ("contains_0", "contains_1"):
        if table[column].dtype != bool:
            raise ValueError(f"Expected boolean prediction-set membership: {path}")
    reference = None
    for alpha in ALPHAS:
        group = table.loc[table["alpha"] == alpha]
        if sorted(group["fold"].unique()) != list(range(7)):
            raise ValueError(f"Expected seven test folds: {path}")
        keys = group[[*KEYS, "y_true"]].sort_values(KEYS).reset_index(drop=True)
        if reference is not None:
            pd.testing.assert_frame_equal(keys, reference, check_exact=True)
        reference = keys
    return table.sort_values([*KEYS, "alpha"]).reset_index(drop=True)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Calculate set composition, singleton accuracy, and marginal coverage."""
    rows = []
    for alpha in ALPHAS:
        group = table.loc[table["alpha"] == alpha]
        inactive = group["contains_0"].to_numpy(bool)
        active = group["contains_1"].to_numpy(bool)
        singleton = inactive ^ active
        covered = np.where(group["y_true"].to_numpy() == 1, active, inactive)
        correct = singleton & covered
        fractions = {
            "correct": correct.mean(),
            "incorrect": (singleton & ~covered).mean(),
            "ambiguous": (inactive & active).mean(),
            "empty": (~inactive & ~active).mean(),
        }
        np.testing.assert_allclose(sum(fractions.values()), 1)
        rows.append(
            {
                "target": 1 - alpha,
                **fractions,
                "coverage": covered.mean(),
                **singleton_scores(group),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Save one endpoint-paired figure per model using OOF test prediction sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, default="tabicl-logd")
    args = parser.parse_args()
    apply_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(DOUBLE_WIDTH, 190 / 25.4),
        sharey="row",
        gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.22},
    )
    for column, (endpoint, title) in enumerate(ENDPOINTS.items()):
        composition_ax, table_ax = axes[:, column]
        predictions = {
            method: load_predictions(endpoint, args.configuration, method) for method in METHODS
        }
        reference = predictions["lac"]
        summaries = {method: summarize(table) for method, table in predictions.items()}
        selected_target = 0.90 if endpoint == "internal-pxr" else 0.95
        selected_position = ALPHAS.index(round(1 - selected_target, 2)) - 0.18
        for ax in (composition_ax, table_ax):
            ax.axvspan(
                selected_position - 0.18,
                selected_position + 0.18,
                color="#0b41cd",
                alpha=0.06,
                linewidth=0,
                zorder=0,
            )
        ticks: list[float] = []
        labels: list[str] = []
        for method_index, (method, label) in enumerate(METHODS.items()):
            table = predictions[method]
            pd.testing.assert_frame_equal(
                table[[*KEYS, "alpha", "y_true"]],
                reference[[*KEYS, "alpha", "y_true"]],
                check_exact=True,
            )
            summary = summaries[method]
            positions = np.arange(len(ALPHAS)) + (method_index - 0.5) * 0.36
            bottom = np.zeros(len(ALPHAS))
            for outcome, (outcome_label, outcome_color) in OUTCOMES.items():
                values = summary[outcome].to_numpy()
                composition_ax.bar(
                    positions,
                    values,
                    bottom=bottom,
                    width=0.32,
                    color=outcome_color,
                    label=outcome_label if method_index == 0 else None,
                )
                bottom += values
            for row_index, (metric, (_, number_format)) in enumerate(TABLE_ROWS.items()):
                for position, value in zip(positions, summary[metric], strict=True):
                    text = format(value, number_format) if np.isfinite(value) else "—"
                    table_ax.text(
                        position,
                        row_index,
                        text,
                        ha="center",
                        va="center",
                        fontweight="bold" if metric in HIGHLIGHT_METRICS else "normal",
                    )
            ticks.extend(positions)
            labels.extend(f"{label}\n{target:.0%}" for target in summary["target"])
        composition_ax.set_title(title, loc="left", pad=12)
        composition_ax.set_ylim(0, 1)
        composition_ax.set_yticks(np.linspace(0, 1, 5))
        composition_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        composition_ax.set_xticks(ticks, labels)
        composition_ax.tick_params(axis="x", length=0)
        composition_ax.set_xlim(-0.5, len(ALPHAS) - 0.5)
        table_ax.set_xlim(-0.5, len(ALPHAS) - 0.5)
        table_ax.set_ylim(len(TABLE_ROWS) - 0.5, -0.5)
        table_ax.set_yticks(range(len(TABLE_ROWS)), [label for label, _ in TABLE_ROWS.values()])
        if column == 0:
            for metric, label in zip(TABLE_ROWS, table_ax.get_yticklabels(), strict=True):
                if metric in HIGHLIGHT_METRICS:
                    label.set_fontweight("bold")
        table_ax.set_xticks([])
        table_ax.tick_params(axis="both", length=0)
        table_ax.spines[:].set_visible(False)
        table_ax.hlines([2.5, 3.5], -0.5, len(ALPHAS) - 0.5, color="#dbd6d1", linewidth=0.6)
    axes[0, 0].set_ylabel("OOF compounds")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=4)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.92, bottom=0.09, wspace=0.2)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{args.configuration}-conformal.png"
    fig.savefig(output)
    plt.close(fig)
    print(f"Saved {output}; coverage: all OOF compounds; performance: singleton subset only")


if __name__ == "__main__":
    main()
