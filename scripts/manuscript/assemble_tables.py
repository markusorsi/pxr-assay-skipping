"""Assemble SI tables from saved outputs. No model fitting or source-file writes."""

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/tables/supplementary"
SOURCE = ROOT / "docs/manuscript/si/supplementary.md"
sys.path.insert(0, str(ROOT / "src"))
MODELS = [
    "rf-ecfp4",
    "xgboost-monroe",
    "tabicl-logd",
    "chemprop-logd-v2-monroe",
    "chemprop-logd-v2-joint",
]
NAMES = dict(
    zip(
        MODELS,
        [
            "RF\u2013ECFP4",
            "XGB\u2013Monroe",
            "TabICL\u2013logD",
            "CP\u2013logD + Monroe",
            "CP\u2013logD Joint",
        ],
        strict=True,
    )
)
ENDPOINTS = {"internal-pxr": "PXR activation", "cyp3a4-induction": "CYP3A4 induction"}
INPUTS = set()


def read(path):
    path = Path(path)
    INPUTS.add(path)
    return pd.read_csv(path)


def config(path):
    INPUTS.add(path)
    return json.loads(path.read_text())


def mod(name):
    path = ROOT / "scripts/evaluation" / f"{name}.py"
    INPUTS.add(path)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fmt(value, percent=False):
    if pd.isna(value):
        return "—"
    if isinstance(value, str):
        return value.replace("|", "/").replace("\n", " ")
    if percent:
        return f"{100 * value:.1f}"
    if isinstance(value, (int, np.integer)):
        return str(value)
    return f"{value:.3f}"


def table(df, columns, percent=()):
    return "\n".join(
        [
            "| " + " | ".join(columns.values()) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        + [
            "| " + " | ".join(fmt(row[k], k in percent) for k in columns) + " |"
            for _, row in df.iterrows()
        ]
    )


def block(title, df, columns, percent=()):
    return "\n\n### " + title + "\n\n" + table(df, columns, percent) + "\n"


def export(name, df):
    (OUT).mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")


def folds(df):
    f = df[df.fold.astype(str) != "overall"]
    assert sorted(f.fold.astype(int)) == list(range(7))
    return f


def update(name, text):
    # Splicing the rendered table back into the manuscript is optional: the CSV exports
    # above are the published artifacts. Skip it when the local Markdown source is absent.
    path = SOURCE
    if not path.is_file():
        return
    source = path.read_text()
    pattern = rf"<!-- BEGIN {name} -->.*?<!-- END {name} -->"
    source, n = re.subn(
        pattern,
        lambda m: f"<!-- BEGIN {name} -->\n{text.strip()}\n<!-- END {name} -->",
        source,
        flags=re.S,
    )
    assert n == 1, (name, n)
    path.write_text(source)


def similarity_table():
    """Format the within-bin counts underlying Figure S14 without refitting models."""
    data = read(ROOT / "results/selection/internal-pxr/similarity-strata/similarity-utility.csv")
    export("table_s7_similarity_strata", data)
    text = (
        "\n\nS7F. PXR assay-skipping outcomes by nearest-neighbour similarity. "
        "Results correspond to Figure S14. The same TabICL\u2013logD model trained on "
        "1,234 pre-2026 Roche compounds was applied to the Roche 2026 holdout and "
        "the 812 Genentech evaluation compounds; the 324 local calibration compounds "
        "are excluded. Similarity is the maximum Tanimoto similarity to a training "
        "compound, using 2,048-bit radius-2 Morgan fingerprints without chirality. "
        "Intervals include their lower bound and exclude their upper bound, except "
        "the final interval, which includes 1.0. Skipped percentages use all compounds "
        "within each interval; missed-active percentages use all actives within that "
        "interval. Entries give counts with percentages in parentheses. Dashes "
        "indicate undefined percentages when the denominator is zero. The tuned "
        "threshold is 0.174253240, selected using PXR-only historical cross-validation "
        "to maximize skipping while missing at most 10% of historical actives. "
        "Both thresholds were applied unchanged across intervals and cohorts, "
        "without local calibration.\n"
    )
    columns = {
        "interval": "Similarity",
        "n": "Compounds",
        "n_actives": "Actives",
        "fixed_skip": "Skipped n (%) <0.05",
        "fixed_miss": "Missed actives n (%) <0.05",
        "tuned_skip": "Skipped n (%) <0.174",
        "tuned_miss": "Missed actives n (%) <0.174",
    }
    for cohort in ["Roche 2026", "Genentech"]:
        groups = {
            policy: data[(data.cohort == cohort) & (data.policy == policy)].sort_values("bin")
            for policy in ["p<0.05", "tuned"]
        }
        rows = []
        for index in range(11):
            row = {
                "interval": f"{index / 10:.1f}\u2013{(index + 1) / 10:.1f}"
                if index < 10
                else "Total"
            }
            for policy, prefix in [("p<0.05", "fixed"), ("tuned", "tuned")]:
                group = groups[policy]
                values = (
                    group.iloc[index]
                    if index < 10
                    else group[["n", "n_actives", "n_skipped", "n_missed"]].sum()
                )
                row.update(n=int(values["n"]), n_actives=int(values["n_actives"]))
                for metric, numerator, denominator in [
                    ("skip", "n_skipped", "n"),
                    ("miss", "n_missed", "n_actives"),
                ]:
                    count, total = int(values[numerator]), int(values[denominator])
                    percentage = f"{100 * count / total:.1f}" if total else "—"
                    row[f"{prefix}_{metric}"] = f"{count} ({percentage})"
            rows.append(row)
        text += block(cohort, pd.DataFrame(rows), columns)
    return text


def dataset_table():
    """Refresh S1 from the figure inputs, rejecting stale cohort assignments."""
    from ddi_toolbox.evaluation.chemical_space import dataset_overview

    folder = ROOT / "results/chemical-space/dataset-tmap"
    provenance = json.loads((folder / "dataset-tmap-provenance.json").read_text())
    for record in provenance["inputs"].values():
        path = Path(record["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path
        INPUTS.add(path)
    data = dataset_overview(read(folder / "dataset-tmap-nodes.csv"))
    export("table_s1", data)
    update(
        "S1",
        table(
            data,
            {
                "endpoint": "Endpoint",
                "source": "Source",
                "cohort": "Cohort or subset",
                "n": "Compounds",
                "positive": "Positive",
                "negative": "Negative",
            },
        ),
    )


def main():
    classify = mod("plot_classification")
    cp = mod("plot_conformal")
    # S2 retains the exact Figure 2 task/setting/population selection.
    rows = []
    provenance = []
    metrics = ["mcc", "auroc", "auprc", "precision", "recall_sensitivity", "specificity"]
    for endpoint in ENDPOINTS:
        for path in sorted((ROOT / "results/classification").glob("*/*/metrics.csv")):
            c = config(path.parent / "configuration.json")
            d = read(path)
            if "task" in d:
                d = d[
                    (d.task.map(classify.TASKS) == endpoint)
                    & (d.setting == "de_novo")
                    & (d.population == "all_labeled")
                ]
            elif c["dataset"] != endpoint:
                continue
            if d.empty:
                continue
            f = folds(d)
            o = d[d.fold.astype(str) == "overall"]
            assert len(o) == 1
            slug = path.parent.name + (
                " · multitask" if c["dataset"] == "pxr-cyp3a4-multitask" else ""
            )
            row = {
                "endpoint": endpoint,
                "configuration": slug,
                "model": classify.short_label(slug),
                "n": int(o.iloc[0]["n"]),
            }
            for metric in metrics:
                row[metric + "_mean"] = f[metric].mean()
                row[metric + "_sd"] = f[metric].std(ddof=1)
                row[metric + "_pooled"] = o.iloc[0][metric]
            rows.append(row)
            provenance.append(
                {
                    "endpoint": endpoint,
                    "configuration": slug,
                    "source": str(path.parent.relative_to(ROOT)),
                    **c,
                }
            )
    s1 = pd.DataFrame(rows)
    assert len(s1) == 94
    export("table_s2", s1)
    text = ""
    for endpoint, title in ENDPOINTS.items():
        d = s1[s1.endpoint == endpoint].sort_values("mcc_mean", ascending=False).copy()
        assert len(d) == 47
        d["MCC"] = d.apply(lambda r: f"{r.mcc_mean:.3f} ± {r.mcc_sd:.3f}", axis=1)
        text += block(
            title + " fold averages",
            d,
            {
                "model": "Configuration",
                "MCC": "MCC ± SD",
                **{
                    m + "_mean": n
                    for m, n in zip(
                        metrics[1:],
                        ["AUROC", "AP", "Precision", "Recall", "Specificity"],
                        strict=True,
                    )
                },
            },
        )
        text += block(
            title + " pooled predictions",
            d,
            {
                "model": "Configuration",
                **{
                    m + "_pooled": n
                    for m, n in zip(
                        metrics,
                        ["MCC", "AUROC", "AP", "Precision", "Recall", "Specificity"],
                        strict=True,
                    )
                },
            },
        )
    update("S2", text)
    # Fold-average UQ, never the incomplete consolidated summaries.
    for family, number, metric_names in [
        (
            "error-ranking",
            "S3",
            {
                "aurc": "AURC",
                "spearman": "Spearman",
                "risk_50": "Risk 50%",
                "risk_80": "Risk 80%",
                "risk_100": "Risk 100%",
                "mean_absolute_error": "MAE",
                "error_auroc": "Error AUROC",
                "error_auprc": "Error AP",
            },
        ),
        (
            "calibration",
            "S4",
            {
                "brier": "Brier",
                "ece": "ECE",
                "log_loss": "Log loss",
                "mce": "MCE",
                "calibration_intercept": "Intercept",
                "calibration_slope": "Slope",
            },
        ),
    ]:
        rows = []
        for endpoint in ENDPOINTS:
            for model in MODELS:
                for path in sorted(
                    (ROOT / "results" / family / endpoint).glob(f"{model}-*/metrics.csv")
                ):
                    d = read(path)
                    f = folds(d)
                    method = path.parent.name.removeprefix(model + "-")
                    method = {
                        "ensemble": "ensemble-variance",
                        "tanimoto": "tanimoto-distance",
                        "logd-distance": "latent-distance",
                        "monroe-distance": "latent-distance",
                    }.get(method, method)
                    r = {
                        "endpoint": endpoint,
                        "configuration": model,
                        "model": NAMES[model],
                        "method": method,
                    }
                    for m in metric_names:
                        r[m] = f[m].mean()
                        r[m + "_sd"] = f[m].std(ddof=1)
                    rows.append(r)
        d = pd.DataFrame(rows)
        assert len(d) == (58 if number == "S3" else 60)
        export("table_" + number.lower(), d)
        names = {
            "probability": "Probability",
            "ensemble-variance": "Ensemble",
            "error-model": "Error model",
            "latent-distance": "Latent distance",
            "tanimoto-distance": "Tanimoto",
            "random": "Random",
            "uncalibrated": "Uncalibrated",
            "platt": "Platt",
            "isotonic": "Isotonic",
            "beta": "Beta",
            "temperature": "Temperature",
            "venn-abers": "Venn\u2013Abers",
        }
        text = ""
        groups = (
            [list(metric_names)[:5], list(metric_names)[5:]]
            if number == "S3"
            else [list(metric_names)[:4], list(metric_names)[4:]]
        )
        for endpoint, title in ENDPOINTS.items():
            e = d[d.endpoint == endpoint].copy()
            e["method"] = e.method.map(names)
            for j, fields in enumerate(groups):
                text += block(
                    title + (" ranking metrics" if j == 0 else " additional metrics")
                    if number == "S3"
                    else title + (" probability errors" if j == 0 else " calibration diagnostics"),
                    e,
                    {"model": "Model", "method": "Method", **{m: metric_names[m] for m in fields}},
                )
        update(number, text)
    # S5 set membership is authoritative for class-specific assignments.
    rows = []
    for endpoint in ENDPOINTS:
        for model in MODELS:
            for method in cp.METHODS:
                directory = ROOT / "results/conformal" / endpoint / f"{model}-{method}"
                INPUTS.add(directory / "predictions.csv")
                pred = cp.load_predictions(endpoint, model, method)
                met = read(directory / "metrics.csv")
                for alpha in cp.ALPHAS:
                    g = pred[pred.alpha == alpha]
                    y = g.y_true.eq(1)
                    neg = g.contains_0 & ~g.contains_1
                    pos = g.contains_1 & ~g.contains_0
                    o = met[
                        (met.fold.astype(str) == "overall") & np.isclose(met.alpha, alpha)
                    ].iloc[0]
                    r = {
                        "endpoint": endpoint,
                        "configuration": model,
                        "model": NAMES[model],
                        "method": cp.METHODS[method],
                        "target": 1 - alpha,
                        "n": len(g),
                        "n_actives": int(y.sum()),
                        "inactive_n": int(neg.sum()),
                        "active_n": int(pos.sum()),
                        "ambiguous_n": int((g.contains_0 & g.contains_1).sum()),
                        "empty_n": int((~g.contains_0 & ~g.contains_1).sum()),
                        "actives_identified": (pos & y).sum() / y.sum(),
                        "actives_inactive": (neg & y).sum() / y.sum(),
                        **cp.singleton_scores(g),
                    }
                    for k in ["coverage", "coverage_0", "coverage_1", "mean_set_size"]:
                        r[k] = o[k]
                    assert r["inactive_n"] + r["active_n"] + r["ambiguous_n"] + r["empty_n"] == len(
                        g
                    )
                    assert np.isclose(r["coverage"], np.where(y, g.contains_1, g.contains_0).mean())
                    rows.append(r)
    d = pd.DataFrame(rows)
    assert len(d) == 60
    export("table_s5", d)
    text = ""
    for endpoint, title in ENDPOINTS.items():
        e = d[d.endpoint == endpoint].copy()
        e["rule"] = e.apply(lambda r: f"{r.method} {r.target:.0%}", axis=1)
        base = {"model": "Model", "rule": "Rule"}
        text += block(
            title + " set coverage and composition",
            e,
            {
                **base,
                "coverage": "Coverage %",
                "coverage_0": "Inactive coverage %",
                "coverage_1": "Active coverage %",
                "mean_set_size": "Mean size",
                "ambiguous_n": "Both n",
                "empty_n": "Empty n",
            },
            ["coverage", "coverage_0", "coverage_1"],
        )
        text += block(
            title + " class specific singleton outcomes",
            e,
            {
                **base,
                "inactive_n": "Inactive n",
                "active_n": "Active n",
                "npv": "NPV %",
                "precision": "Precision %",
                "actives_identified": "All actives identified %",
                "actives_inactive": "All actives inactive %",
            },
            ["npv", "precision", "actives_identified", "actives_inactive"],
        )
        text += block(
            title + " performance restricted to singletons",
            e,
            {
                **base,
                "singleton_rate": "Singleton %",
                "accuracy": "Accuracy",
                "mcc": "MCC",
                "auroc": "AUROC",
                "auprc": "AP",
                "recall": "Recall¹",
                "specificity": "Specificity¹",
            },
            ["singleton_rate"],
        )
    update("S5", text)
    # S6 exact full-cohort confusion counts.
    rows = []
    for dataset, folder, label, train in [
        ("cyp3a4-induction", "tabicl-logd-2026-full", "2026", 607),
        ("cyp3a4-induction", "tabicl-logd-2025-2026-full", "2025\u20132026", 468),
        ("gred-cyp3a4-induction", "tabicl-logd-2026-full", "Genentech", 607),
    ]:
        d = read(ROOT / "results/selection" / dataset / folder / "metrics.csv")
        d["cohort"] = label
        d["train_n"] = train
        assert (d.tp + d.fn == d.n_actives).all()
        assert (d.tp + d.fp == d.n_flagged).all()
        assert (d.tp + d.fp + d.tn + d.fn == d.n).all()
        rows.append(d)
    d = pd.concat(rows)
    assert len(d) == 9
    export("table_s6", d)
    text = block(
        "Counts by cohort",
        d,
        {
            "cohort": "Cohort",
            "threshold": "Threshold ≥",
            "train_n": "Train n",
            "n": "Test n",
            "n_actives": "Actives",
            "n_flagged": "Flags",
            "tp": "TP",
            "fp": "FP",
            "fn": "FN",
            "tn": "TN",
        },
    )
    text += block(
        "Flag frequency and reliability",
        d,
        {
            "cohort": "Cohort",
            "threshold": "Threshold ≥",
            "flag_rate": "Flagged %",
            "precision": "Precision %",
            "recall_sensitivity": "All actives identified %",
            "specificity": "Specificity %",
        },
        ["flag_rate", "precision", "recall_sensitivity", "specificity"],
    )
    update("S6", text)
    # S7 probabilities and conformal use different fitted classifiers.
    rows = []
    for years, train, cp_train, cal in [("2026", 1234, 881, 353), ("2025-2026", 684, 490, 194)]:
        for suffix in ["-full", ""]:
            d = read(
                ROOT / f"results/selection/internal-pxr/tabicl-logd-{years}{suffix}/metrics.csv"
            )
            d["cohort"] = years
            d["setup"] = "Raw probability" if suffix else "Internal conformal"
            d["train_n"] = train if suffix else cp_train
            d["calibration_n"] = 0 if suffix else cal
            rows.append(d)
    external = read(ROOT / "results/selection/gred-pxr/tabicl-logd-calibration/metrics.csv")
    external["cohort"] = "Genentech"
    external["train_n"] = external.setup.map(
        {"raw": 1234, "platt": 1234, "conformal-internal": 881, "conformal-gred": 881}
    )
    external["calibration_n"] = external.setup.map(
        {"raw": 0, "platt": 324, "conformal-internal": 353, "conformal-gred": 324}
    )
    external["whole_collection_skip_rate"] = external.n_skipped / 1136
    rows.append(external)
    d = pd.concat(rows, ignore_index=True)
    assert len(d) == 28
    assert (d.tn + d.fn == d.n_skipped).all()
    assert np.allclose(d.skip_rate, d.n_skipped / d.n)
    assert np.allclose(d.active_miss_rate, d.fn / d.n_actives)
    export("table_s7_policies", d)
    text = ""
    cols = {
        "policy": "Rule",
        "n_skipped": "Skipped n",
        "tn": "Inactive n",
        "fn": "Active n",
        "skip_rate": "Skipped %",
        "npv": "NPV %",
        "false_omission_rate": "Omission error %",
        "active_miss_rate": "All actives missed %",
    }
    percentages = [
        "skip_rate",
        "npv",
        "false_omission_rate",
        "active_miss_rate",
        "whole_collection_skip_rate",
    ]
    for years in ["2026", "2025-2026"]:
        temporal = d[d.cohort == years].copy()
        temporal["policy"] = temporal.apply(
            lambda r: (
                f"{r.conformal_method} {1 - r.alpha:.0%}"
                if pd.notna(r.get("conformal_method"))
                else r.policy
            ),
            axis=1,
        )
        text += block("S7A " + years + " temporal holdout", temporal, cols, percentages)
    for setup, label in [
        ("raw", "Raw probabilities"),
        ("platt", "Local Platt"),
        ("conformal-internal", "Internal conformal"),
        ("conformal-gred", "Local conformal"),
    ]:
        text += block(
            "S7B Genentech " + label,
            d[(d.cohort == "Genentech") & (d.setup == setup)],
            {**cols, "whole_collection_skip_rate": "Whole collection skipped %"},
            percentages,
        )
    diagnostics = read(ROOT / "results/selection/gred-pxr/tabicl-logd-calibration/diagnostics.csv")
    export("table_s7_diagnostics", diagnostics)
    text += block(
        "S7C External probability diagnostics",
        diagnostics[diagnostics.setup.isin(["raw", "platt"])],
        {
            "setup": "Setup",
            "n": "n",
            "brier": "Brier",
            "log_loss": "Log loss",
            "ece": "ECE",
            "mce": "MCE",
            "calibration_intercept": "Intercept",
            "calibration_slope": "Slope",
        },
    )
    text += block(
        "S7C External conformal diagnostics",
        diagnostics[~diagnostics.setup.isin(["raw", "platt"])],
        {
            "setup": "Calibration",
            "policy": "Rule",
            "coverage": "Coverage %",
            "coverage_0": "Inactive coverage %",
            "coverage_1": "Active coverage %",
            "singleton_rate": "Singleton %",
            "both_rate": "Both %",
            "empty_rate": "Empty %",
        },
        ["coverage", "coverage_0", "coverage_1", "singleton_rate", "both_rate", "empty_rate"],
    )
    sim = read(ROOT / "results/chemical-space/pxr-pre2026/summary.csv")
    export("table_s7_similarity", sim)
    text += block(
        "S7D Similarity to the pre 2026 PXR training compounds",
        sim,
        {
            "set": "Population",
            "n": "n",
            "exact_overlap_n": "Exact overlap",
            "mean": "Mean",
            "q25": "Q1",
            "median": "Median",
            "q75": "Q3",
            "fraction_ge_0.50": "≥0.50 %",
            "fraction_ge_0.65": "≥0.65 %",
        },
        ["fraction_ge_0.50", "fraction_ge_0.65"],
    )
    selected = read(
        ROOT / "results/selection/internal-pxr/tabicl-logd-full-threshold-selection/metrics.csv"
    )
    export("table_s7_threshold_selection", selected)
    text += (
        "\n\n"
        + (
            "S7E. Historically tuned PXR thresholds. Thresholds were selected separately for "
            "the pre-2025 and pre-2026 datasets using seven-fold chemically clustered "
            "cross-validation, maximizing skipping while missing at most 10% of historical "
            "actives. Historical rows describe threshold selection, not held-out performance. "
            "Evaluation rows use the models trained on all historical compounds. Genentech uses"
            " the pre-2026 threshold unchanged on the same 812 evaluation compounds as S7B; no "
            "Genentech labels were used for tuning. Missed-active percentages use all actives "
            "in the corresponding population as denominator. The 10% historical limit does not "
            "guarantee the same error rate on new compounds. Fixed-threshold results are "
            "reported in S7A and S7B."
        )
        + "\n"
    )
    tuned = selected[selected.policy == "tuned"].copy()
    tuned["population"] = tuned.apply(
        lambda r: (
            "Pre-" + ("2025" if r.period == "2025-2026" else "2026") + " cross-validation"
            if r.cohort == "Historical cross-validation"
            else r.cohort.replace("2025-2026", "2025\u20132026")
        ),
        axis=1,
    )
    tuned["cutoff"] = tuned.threshold.map(lambda x: f"{x:.6f}")
    tuned["sample"] = tuned.apply(lambda r: f"{int(r.n):,} ({int(r.n_actives)})", axis=1)
    tuned["saved"] = tuned.apply(lambda r: f"{int(r.n_skipped)} ({100 * r.skip_rate:.1f})", axis=1)
    tuned["missed"] = tuned.apply(lambda r: f"{int(r.fn)} ({100 * r.active_miss_rate:.1f})", axis=1)
    columns = {
        "population": "Population",
        "cutoff": "Threshold <",
        "sample": "n (actives)",
        "saved": "Skipped n (%)",
        "missed": "Missed actives n (%)",
        "npv": "NPV %",
    }
    text += "\n" + table(tuned, columns, ["npv"]) + "\n"
    text += similarity_table()
    update("S7", text)
    # Compact configuration map; full configurations remain with their experiments.
    p = pd.DataFrame(provenance)
    text = ""
    configurations = []
    for endpoint, title in ENDPOINTS.items():
        e = p[p.endpoint == endpoint].copy()
        e["label"] = e.configuration.map(classify.short_label)
        e["features"] = e.apply(
            lambda r: (
                r.get("encoding") if isinstance(r.get("encoding"), str) else r.get("graph", "—")
            ),
            axis=1,
        )
        e["init"] = e.initialization.fillna("—")
        e["dimension"] = e.n_features if "n_features" in e else np.nan
        e["dimension"] = e.dimension.map(lambda x: "—" if pd.isna(x) else str(int(x)))
        text += block(
            title + " recorded configuration map",
            e,
            {
                "label": "Configuration",
                "model": "Algorithm",
                "features": "Encoding",
                "init": "Initialization",
                "dimension": "Extra or input features",
                "seed": "Seed",
            },
        )
        configurations.append(
            e[["endpoint", "label", "model", "features", "init", "dimension", "seed"]]
        )
    export("table_s8", pd.concat(configurations, ignore_index=True))
    update("S8", text)
    dataset_table()
    manifest = {
        str(p.relative_to(ROOT)): {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
        for p in sorted(INPUTS)
    }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Assembled S1\u2013S8; condition counts 94, 58, 60, 60, 9, 28. Source inputs unchanged.")


if __name__ == "__main__":
    main()
