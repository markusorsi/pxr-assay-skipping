"""Plot fold MCC and exploratory comparisons with the highest-mean configuration.

Use only de novo, all-labeled evaluations, including the matching multitask head.
Repeated-measures ANOVA removes the matched fold effect. Tukey HSD uses its
residual variance and corrects across all pairs, following Ash et al. (2025).
Seven folds are not the repeated-CV protocol recommended by Ash et al. (2025):
overlapping training sets remain dependent, these comparisons are exploratory,
and nonsignificance does not imply equivalence. Pooled variance is an assumption.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import studentized_range
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ddi_toolbox.evaluation.plotting import SINGLE_WIDTH, apply_style

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/classification"
OUTPUT_DIR = RESULTS_DIR.parent / "figures/diagnostics/classification"
ALPHA = 0.05
BLUE = "#0b41cd"
GREY = "#c2bab5"
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
TASKS = {"pxr": "internal-pxr", "cyp3a4_induction": "cyp3a4-induction"}


def short_label(name: str) -> str:
    """Shorten display labels without changing configuration identifiers."""
    graph_labels = {
        "chemprop-v2": "CP-v2",
        "chemprop-rigr": "CP-RIGR",
        "chemprop-organic": "CP-Organic",
        "chemprop-v2-monroe": "CP-v2 · Monroe",
        "chemprop-logd-v2": "CP-v2 · logD",
        "chemprop-logd-v2-monroe": "CP-v2 · logD + Monroe",
        "chemprop-logd-v2 · multitask": "CP-v2 · logD · MT",
        "chemprop-logd-v2-joint · multitask": "CP-v2 · logD · Joint",
        "chemprop-logd-v2-axis · multitask": "CP-v2 · logD · Axis",
        "chemeleon-v2": "CP-v2 · CheMeleon",
        "mlpp-logd-attentivefp-dgl": "AttentiveFP · logD",
        "kermt-v2": "KERMT-v2",
    }
    if name in graph_labels:
        return graph_labels[name]
    model, encoding = name.split("-", maxsplit=1)
    models = {"rf": "RF", "xgboost": "XGB", "tabpfn": "TabPFN", "tabicl": "TabICL"}
    encodings = {
        "ecfp4": "ECFP4",
        "ecfp6": "ECFP6",
        "rdkit": "RDKit",
        "mordred": "Mordred",
        "monroe": "Monroe",
        "unimol": "Uni-Mol",
        "chemeleon": "CheMeleon",
        "logd": "logD-CP",
        "mlpp-logd": "logD-AFP",
        "kermt-v2": "KERMT-v2",
    }
    return f"{models[model]} · {encodings[encoding]}"


def load_scores(endpoint: str) -> pd.DataFrame:
    """Read the seven paired fold scores, not pooled overall MCC."""
    rows = []
    for path in sorted(RESULTS_DIR.glob("*/*/metrics.csv")):
        configuration = json.loads((path.parent / "configuration.json").read_text())
        metrics = pd.read_csv(path)
        metrics = metrics.loc[metrics["fold"].astype(str) != "overall"].copy()
        if "task" in metrics:
            metrics = metrics.loc[metrics["task"].map(TASKS) == endpoint]
            metrics = metrics.loc[
                (metrics["setting"] == "de_novo") & (metrics["population"] == "all_labeled")
            ]
        elif configuration["dataset"] != endpoint:
            continue
        if metrics.empty:
            continue
        if sorted(metrics["fold"].astype(int).tolist()) != list(range(7)):
            raise ValueError(f"Expected one score for each of seven folds: {path}")
        if not np.isfinite(metrics["mcc"]).all():
            raise ValueError(f"Nonfinite MCC: {path}")
        name = path.parent.name
        if configuration["dataset"] == "pxr-cyp3a4-multitask":
            name += " · multitask"
        metrics["configuration"] = name
        rows.append(metrics[["configuration", "fold", "mcc", "n"]])
    return pd.concat(rows, ignore_index=True)


def plot_endpoint(endpoint: str) -> None:
    """Save one MCC plot, highlighting nonsignificant paired comparisons."""
    scores = load_scores(endpoint)
    summary = scores.groupby("configuration").agg(mean=("mcc", "mean"), std=("mcc", "std"))
    summary = summary.sort_values("mean", ascending=False)
    best = summary["mean"].idxmax()
    # Balanced repeated-measures ANOVA: configuration effect, blocked by fold.
    # Tukey's studentized range already adjusts for all pairwise comparisons.
    model = ols("mcc ~ C(configuration) + C(fold)", data=scores).fit()
    anova = anova_lm(model, typ=2)
    p_value = anova.loc["C(configuration)", "PR(>F)"]
    critical = studentized_range.ppf(1 - ALPHA, len(summary), model.df_resid)
    threshold = critical * np.sqrt(model.mse_resid / 7)
    summary["not_detected"] = (summary.loc[best, "mean"] - summary["mean"] <= threshold) | (
        p_value >= ALPHA
    )

    apply_style()
    height = max(198, len(summary) * 4.5 + 20) / 25.4
    fig, performance = plt.subplots(figsize=(SINGLE_WIDTH, height))
    for y, (name, row) in enumerate(summary.iterrows()):
        color = BLUE if name == best else GREY
        performance.errorbar(
            row["mean"],
            y,
            xerr=row["std"],
            fmt="o",
            color=color,
            markersize=6,
            elinewidth=1.3,
            capsize=0,
            zorder=3,
        )
    performance.set_yticks(range(len(summary)), [short_label(name) for name in summary.index])
    performance.invert_yaxis()
    performance.set_xlabel("MCC")
    performance.set_xlim(0, 1)
    performance.set_xticks(np.linspace(0, 1, 11))
    if p_value < ALPHA:
        performance.axvspan(
            max(0, summary.loc[best, "mean"] - threshold),
            summary.loc[best, "mean"],
            color=BLUE,
            alpha=0.06,
            linewidth=0,
        )
    performance.axvline(summary.loc[best, "mean"], color=BLUE, linewidth=1, linestyle="--")
    performance.spines[["top", "right", "left"]].set_visible(False)
    performance.tick_params(axis="y", length=0)
    performance.set_axisbelow(True)
    performance.margins(y=0.012)
    fig.tight_layout(pad=0.6)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{endpoint}-mcc.png"
    fig.savefig(output)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    print(
        f"Saved {output}; highest mean: {best} ({summary.loc[best, 'mean']:.3f}); "
        f"ANOVA p={p_value:.3g}; Tukey MCC threshold={threshold:.3f}; "
        f"no detected difference: {summary['not_detected'].sum()}/{len(summary)}"
    )


if __name__ == "__main__":
    for endpoint in ENDPOINTS:
        plot_endpoint(endpoint)
