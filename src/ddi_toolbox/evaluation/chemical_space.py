"""Shared-layout TMAP comparison of internal and external assay collections.

Adapted from cyp-public/src/figures/fig1_data_overview.py (panel_c).
Membership is retained across sources; no compound subsampling is performed.
"""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from ddi_toolbox.data.smiles_standardization import process_smiles
from ddi_toolbox.evaluation.plotting import DOUBLE_WIDTH, apply_style

ROOT = Path(__file__).parents[3]
SOURCES = {
    "roche_pxr": "data/ml_ready/internal-pxr.csv",
    "genentech_pxr": "data/ml_ready/external/gred-pxr.csv",
    "roche_cyp": "data/ml_ready/cyp3a4-induction.csv",
    "genentech_cyp": "data/ml_ready/external/gred-cyp3a4-induction.csv",
}
COLORS = {"pre2025": "#022366", "2025": "#0b41cd", "2026": "#1482fa", "genentech": "#007c6b"}
DATE_SOURCES = {
    "pxr": ("data/processed/metadata/internal-pxr-dates.csv", "compound_id", "registration_date"),
    "cyp": (
        "data/processed/metadata/cyp3a4-induction-dates.csv",
        "compound_id",
        "registration_date",
    ),
}


def registration_cohorts(
    compounds: pd.DataFrame, dates: pd.DataFrame, id_column: str, date_column: str
) -> pd.DataFrame:
    """Match the manuscript temporal splits by compound ID and registration date."""
    dates = dates[[id_column, date_column]].rename(
        columns={id_column: "compound_id", date_column: "registration_date"}
    )
    dates = dates.loc[dates["compound_id"].isin(compounds["compound_id"])].copy()
    dates["registration_date"] = pd.to_datetime(dates["registration_date"], format="mixed")
    result = compounds[["compound_id", "smiles"]].merge(
        dates, on="compound_id", how="left", validate="one_to_one"
    )
    if result["registration_date"].isna().any() or not result["smiles"].is_unique:
        raise ValueError("Every unique assay structure must have a registration date")
    result["registration_year"] = result["registration_date"].dt.year
    if result["registration_year"].gt(2026).any():
        raise ValueError("Unexpected registration year after 2026")
    result["cohort"] = result["registration_year"].astype(str)
    result.loc[result["registration_year"].lt(2025), "cohort"] = "pre2025"
    return result


def sha256(path: Path) -> str:
    """Hash an input file or implementation for provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def membership_table(groups: dict[str, set[str]]) -> pd.DataFrame:
    """Give each unique structure one stable row and independent membership flags."""
    if not groups or any(not values for values in groups.values()):
        raise ValueError("Every source must contain at least one valid structure")
    smiles = sorted(set().union(*groups.values()))
    return pd.DataFrame(
        {
            "smiles": smiles,
            **{name: [s in values for s in smiles] for name, values in groups.items()},
        }
    )


def read_structures(path: Path, *, prepared: bool) -> tuple[set[str], dict[str, Any]]:
    """Standardize background parents; require assay inputs to be prestandardized."""
    table = pd.read_csv(path)
    cleaned = [process_smiles(value) for value in table["smiles"]]
    # Some valid input tautomers yield parent SMILES that RDKit cannot read back.
    # Audit these separately before fingerprinting instead of passing None onward.
    unreadable_parents = [
        index
        for index, smiles in enumerate(cleaned)
        if smiles is not None and Chem.MolFromSmiles(smiles) is None
    ]
    for index in unreadable_parents:
        cleaned[index] = None
    valid = {s for s in cleaned if s is not None}
    invalid = sum(s is None for s in cleaned)
    changed = sum(a != b for a, b in zip(table["smiles"], cleaned, strict=True))
    if prepared and (invalid or changed or len(valid) != len(table)):
        raise ValueError(f"Assay input is not unique standardized parent SMILES: {path}")
    return valid, {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "rows": len(table),
        "invalid_rows": invalid,
        "changed_rows": changed,
        "unique_parents": len(valid),
        "duplicate_valid_rows": len(table) - invalid - len(valid),
        "unreadable_parent_rows": unreadable_parents,
        "excluded_drugbank_ids": (
            table.loc[[i for i, s in enumerate(cleaned) if s is None], "drugbank_id"].tolist()
            if "drugbank_id" in table
            else []
        ),
    }


def nearest_similarities(query: list[str], reference: list[str]) -> NDArray[np.float64]:
    """Exact maximum ECFP4 Tanimoto to a nonempty, structure-disjoint reference."""
    if not reference or set(query) & set(reference):
        raise ValueError("Similarity queries must be disjoint from a nonempty reference")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    reference_fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in reference]
    return np.asarray(
        [
            max(
                DataStructs.BulkTanimotoSimilarity(
                    generator.GetFingerprint(Chem.MolFromSmiles(s)), reference_fps
                )
            )
            for s in query
        ],
        dtype=float,
    )


def similarity_distributions(nodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare both temporal cohorts and Genentech against pre-2025 Roche, per endpoint."""
    records: list[dict[str, Any]] = []
    summaries = []
    for endpoint in ("pxr", "cyp"):
        reference = nodes.loc[nodes[f"roche_{endpoint}_cohort"].eq("pre2025"), "smiles"].tolist()
        for cohort in ("2025", "2026", "genentech"):
            mask = (
                nodes[f"genentech_{endpoint}"].astype(bool)
                if cohort == "genentech"
                else nodes[f"roche_{endpoint}_cohort"].eq(cohort)
            )
            candidates = nodes.loc[mask, "smiles"]
            query = sorted(set(candidates) - set(reference))
            values = nearest_similarities(query, reference)
            records.extend(
                {
                    "endpoint": endpoint,
                    "cohort": cohort,
                    "smiles": smiles,
                    "max_tanimoto": float(value),
                }
                for smiles, value in zip(query, values, strict=True)
            )
            summaries.append(
                {
                    "endpoint": endpoint,
                    "cohort": cohort,
                    "reference_n": len(reference),
                    "candidate_n": len(candidates),
                    "exact_overlaps_excluded": len(candidates) - len(query),
                    "n": len(query),
                    "median": float(np.median(values)),
                    "q25": float(np.quantile(values, 0.25)),
                    "q75": float(np.quantile(values, 0.75)),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(summaries)


def dataset_overview(nodes: pd.DataFrame) -> pd.DataFrame:
    """Counts for SI from original labels and saved external split membership."""
    rows = []
    for endpoint, label in (("pxr", "pxr_label"), ("cyp", "cyp_label")):
        internal = pd.read_csv(ROOT / SOURCES[f"roche_{endpoint}"])
        external = pd.read_csv(ROOT / SOURCES[f"genentech_{endpoint}"])
        cohorts = nodes.set_index("smiles")[f"roche_{endpoint}_cohort"]
        subsets = [("Roche", "All", internal)]
        for cohort in ("pre2025", "2025", "2026"):
            subsets.append(
                (
                    "Roche",
                    "<2025" if cohort == "pre2025" else cohort,
                    internal.loc[internal["smiles"].map(cohorts).eq(cohort)],
                )
            )
        subsets.append(("Genentech", "Full collection", external))
        if endpoint == "pxr":
            split = pd.read_csv(
                ROOT / "results/selection/gred-pxr/tabicl-logd-calibration/split.csv"
            )
            merged = external.merge(
                split[["smiles", "role", "y_true"]], on="smiles", how="left", validate="one_to_one"
            )
            if merged["role"].isna().any() or not merged[label].eq(merged["y_true"]).all():
                raise ValueError("Saved external PXR split differs from the prepared dataset")
            for role, title in (("calibration", "Local calibration"), ("test", "Evaluation")):
                subsets.append(("Genentech", title, merged.loc[merged["role"].eq(role)]))
        else:
            historical = internal.loc[internal["smiles"].map(cohorts).ne("2026"), "smiles"]
            overlap = external["smiles"].isin(historical)
            subsets.extend(
                [
                    ("Genentech", "Training overlaps excluded", external.loc[overlap]),
                    ("Genentech", "Evaluation", external.loc[~overlap]),
                ]
            )
        for source, cohort, table in subsets:
            positives = int(table[label].sum())
            rows.append(
                {
                    "endpoint": "PXR" if endpoint == "pxr" else "CYP3A4",
                    "source": source,
                    "cohort": cohort,
                    "n": len(table),
                    "positive": positives,
                    "negative": len(table) - positives,
                }
            )
    return pd.DataFrame(rows)


def descriptor_distributions(nodes: pd.DataFrame) -> pd.DataFrame:
    """Calculate four interpretable descriptors for the standardized parent structures."""
    functions = {
        "Molecular weight (Da)": Descriptors.MolWt,  # type: ignore[attr-defined]
        "cLogP": Descriptors.MolLogP,  # type: ignore[attr-defined]
        "TPSA (Å²)": Descriptors.TPSA,  # type: ignore[attr-defined]
        "Rotatable bonds": Descriptors.NumRotatableBonds,  # type: ignore[attr-defined]
    }
    molecules = [Chem.MolFromSmiles(s) for s in nodes["smiles"]]
    return pd.DataFrame({name: [fn(mol) for mol in molecules] for name, fn in functions.items()})


def draw_descriptors(fig: Any, nodes: pd.DataFrame, output: Path) -> None:
    """Show aggregate histograms with common bins and endpoint-specific source membership."""
    descriptors = descriptor_distributions(nodes)
    groups = [
        ("roche_pxr", COLORS["2025"], "-"),
        ("roche_cyp", COLORS["2025"], "--"),
        ("genentech_pxr", COLORS["genentech"], "-"),
        ("genentech_cyp", COLORS["genentech"], "--"),
        ("background", "#8b8178", ":"),
    ]
    summaries = []
    for index, name in enumerate(descriptors):
        ax = fig.add_axes((0.585 + (index % 2) * 0.225, 0.285 - (index // 2) * 0.18, 0.175, 0.125))
        sets = {group: descriptors.loc[nodes[group].astype(bool), name] for group, _, _ in groups}
        low = min(values.quantile(0.05) for values in sets.values())
        high = max(values.quantile(0.95) for values in sets.values())
        bins = (
            np.arange(np.floor(low) - 0.5, np.ceil(high) + 1.5)
            if name == "Rotatable bonds"
            else np.linspace(low, high, 22)
        )
        for group, color, style in groups:
            values = sets[group]
            counts, _ = np.histogram(values, bins=bins)
            # Normalize by the full collection, not just the displayed central range.
            density = counts / (len(values) * np.diff(bins))
            ax.stairs(density, bins, color=color, linestyle=style, linewidth=1.3)
            summaries.append(
                {
                    "source": group,
                    "descriptor": name,
                    "n": len(values),
                    "q05": values.quantile(0.05),
                    "q25": values.quantile(0.25),
                    "median": values.median(),
                    "q75": values.quantile(0.75),
                    "q95": values.quantile(0.95),
                    "displayed_fraction": float(counts.sum() / len(values)),
                }
            )
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(bottom=0)
        ax.set_xlabel(name, fontsize=10)
        ax.set_ylabel("Density", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.locator_params(axis="x", nbins=4)
        ax.locator_params(axis="y", nbins=3)
        ax.spines[["top", "right"]].set_visible(False)
    pd.DataFrame(summaries).to_csv(output / "dataset-tmap-descriptor-summary.csv", index=False)
    fig.text(0.53, 0.435, "D", fontsize=13, fontweight="bold")
    handles = [
        Line2D([], [], color=color, linestyle=":" if label == "DrugBank" else "-", label=label)
        for label, color in [
            ("Roche", COLORS["2025"]),
            ("Genentech", COLORS["genentech"]),
            ("DrugBank", "#8b8178"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.765, 0.045),
        ncol=3,
        fontsize=9,
        handlelength=1.3,
        columnspacing=1,
    )


def draw_map(
    nodes: pd.DataFrame,
    edges: NDArray[np.int64],
    output: Path,
    background_label: str,
    similarities: pd.DataFrame,
    artwork: Path,
) -> None:
    """Draw maps, combined cumulative similarities, and descriptor distributions."""
    apply_style()
    xy = nodes[["x", "y"]].to_numpy(dtype=float)
    fig = plt.figure(figsize=(DOUBLE_WIDTH, 300 / 25.4))
    axes = [fig.add_axes((left, 0.565, 0.475, 0.395)) for left in (0.015, 0.51)]
    for ax, endpoint, label in zip(
        axes, ("pxr", "cyp"), ("PXR activation", "CYP3A4 induction"), strict=True
    ):
        roche = nodes[f"roche_{endpoint}"].to_numpy(dtype=bool)
        genentech = nodes[f"genentech_{endpoint}"].to_numpy(dtype=bool)
        background = nodes["background"].to_numpy(dtype=bool) & ~roche & ~genentech
        ax.add_collection(LineCollection(xy[edges], colors="#dbd6d1", linewidths=0.25))
        ax.scatter(
            xy[background, 0], xy[background, 1], s=4, color="#c2bab5", edgecolors="none", zorder=2
        )
        ax.scatter(
            xy[genentech & ~roche, 0],
            xy[genentech & ~roche, 1],
            s=9,
            color=COLORS["genentech"],
            edgecolors="none",
            zorder=3,
        )
        counts = []
        for cohort in ("pre2025", "2025", "2026"):
            mask = nodes[f"roche_{endpoint}_cohort"].eq(cohort).to_numpy(dtype=bool)
            counts.append(int(mask.sum()))
            ax.scatter(
                xy[mask, 0], xy[mask, 1], s=10, color=COLORS[cohort], edgecolors="none", zorder=4
            )
        shared = roche & genentech
        ax.scatter(
            xy[shared, 0],
            xy[shared, 1],
            s=32,
            facecolors="none",
            edgecolors=COLORS["genentech"],
            linewidths=1,
            zorder=5,
        )
        ax.set_title(label)
        ax.text(
            -0.025,
            1.035,
            "A" if endpoint == "pxr" else "B",
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.set_xlim(xy[:, 0].min() - 0.03, xy[:, 0].max() + 0.03)
        ax.set_ylim(xy[:, 1].min() - 0.03, xy[:, 1].max() + 0.03)
        ax.set_axis_off()
        box = ax.get_position()
        count_ax = fig.add_axes((box.x0, 0.495, box.width, 0.05))
        count_ax.set_axis_off()
        count_table = count_ax.table(
            cellText=[[f"{n:,}" for n in (*counts, genentech.sum(), shared.sum())]],
            colLabels=["Roche\n<2025", "Roche\n2025", "Roche\n2026", "Genentech", "Shared"],
            cellLoc="center",
            bbox=Bbox.from_bounds(0, 0, 1, 1),
        )
        count_table.auto_set_font_size(False)
        for (row, _), cell in count_table.get_celld().items():
            cell.set_edgecolor("none")
            cell.set_facecolor("white")
            cell.get_text().set_fontsize(10)
            cell.get_text().set_fontweight("bold" if row == 0 else "normal")
    ax = fig.add_axes((0.075, 0.105, 0.39, 0.305))
    for endpoint, style in (("pxr", "-"), ("cyp", "--")):
        for cohort in ("2025", "2026", "genentech"):
            values = np.sort(
                similarities.loc[
                    similarities["endpoint"].eq(endpoint) & similarities["cohort"].eq(cohort),
                    "max_tanimoto",
                ].to_numpy(dtype=float)
            )
            ax.step(
                np.r_[0, values, 1],
                np.r_[0, np.arange(1, len(values) + 1) / len(values), 1],
                where="post",
                color=COLORS[cohort],
                linestyle=style,
                linewidth=1.5,
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Maximum Tanimoto similarity to Roche <2025")
    ax.set_ylabel("Cumulative fraction")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.14, 1.08, "C", transform=ax.transAxes, fontsize=13, fontweight="bold")
    handles = [
        Line2D([], [], color="black", linestyle="-", label="PXR"),
        Line2D([], [], color="black", linestyle="--", label="CYP3A4"),
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.27, 0.045), ncol=2)
    draw_descriptors(fig, nodes, output)
    labels = [
        ("Roche <2025", COLORS["pre2025"]),
        ("Roche 2025", COLORS["2025"]),
        ("Roche 2026", COLORS["2026"]),
        ("Genentech", COLORS["genentech"]),
        (background_label, "#c2bab5"),
    ]
    handles = [Line2D([], [], marker="o", linestyle="none", color=c, label=t) for t, c in labels]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=COLORS["genentech"],
            label="Shared (green outline)",
        )
    )
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.5, 0.465), ncol=6, columnspacing=1.2
    )
    artwork.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(artwork)
    plt.close(fig)


def generate(
    background: Path,
    output: Path,
    seed: int = 42,
    background_label: str = "DrugBank",
    *,
    artwork: Path = ROOT / "results/figures/main/figure_1.pdf",
) -> None:
    """Fit a reproducible ECFP4 TMAP and export local figure and provenance artifacts."""
    from tmap import TMAP

    if not background.is_file():
        raise FileNotFoundError(
            f"Background dataset not found: {background}. Supply a local CSV with --background."
        )
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    inputs = {}
    for name, path in {
        **{k: ROOT / v for k, v in SOURCES.items()},
        "background": background,
    }.items():
        groups[name], inputs[name] = read_structures(path, prepared=name != "background")
        print(f"{name}: {len(groups[name]):,} unique structures", flush=True)
    nodes = membership_table(groups)
    cohort_counts = {}
    for endpoint, (relative_path, id_column, date_column) in DATE_SOURCES.items():
        path = ROOT / relative_path
        cohorts = registration_cohorts(
            pd.read_csv(ROOT / SOURCES[f"roche_{endpoint}"]),
            pd.read_csv(path),
            id_column,
            date_column,
        ).set_index("smiles")
        for column in ("registration_year", "cohort"):
            nodes[f"roche_{endpoint}_{column}"] = nodes["smiles"].map(cohorts[column])
        cohort_counts[endpoint] = cohorts["cohort"].value_counts().sort_index().to_dict()
        inputs[f"{endpoint}_registration_dates"] = {
            "path": str(path),
            "sha256": sha256(path),
            "id_column": id_column,
            "date_column": date_column,
            "date_format": "%Y-%m-%d",
        }
        print(f"{endpoint} registration cohorts: {cohort_counts[endpoint]}", flush=True)
    split_path = ROOT / "results/selection/gred-pxr/tabicl-logd-calibration/split.csv"
    inputs["external_pxr_split"] = {"path": str(split_path), "sha256": sha256(split_path)}
    config = {
        "fingerprint": "Morgan",
        "radius": 2,
        "n_bits": 2048,
        "include_chirality": False,
        "metric": "jaccard",
        "n_neighbors": 20,
        "seed": seed,
        "minhash_seed": seed,
        "layout_iterations": 1000,
        "reproducible": True,
    }
    packages = {
        name: version(name)
        for name in ("tmap2", "rdkit", "numpy", "pandas", "matplotlib", "usearch", "numkong")
    }
    identity = {
        "smiles": nodes["smiles"].tolist(),
        "config": config,
        "packages": packages,
        "layout_protocol": "ecfp4-parent-union-v1",
    }
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = output / f"layout-{cache_key[:16]}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            xy, edges = saved["xy"], saved["edges"]
        print("Loaded matching layout cache", flush=True)
    else:
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, includeChirality=False
        )
        fingerprints = np.stack(
            [generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in nodes["smiles"]]
        )
        print(f"Fitting TMAP on {len(nodes):,} unique structures", flush=True)
        model = TMAP(
            metric="jaccard",
            n_neighbors=20,
            seed=seed,
            minhash_seed=seed,
            layout_iterations=1000,
            reproducible=True,
        )
        model.fit(fingerprints)
        xy = np.asarray(model.embedding_)
        edges = np.asarray(model.tree_.edges, dtype=np.int64)
        np.savez_compressed(cache, xy=xy, edges=edges)
    if xy.shape != (len(nodes), 2) or not np.isfinite(xy).all():
        raise ValueError("TMAP returned invalid coordinates")
    if edges.shape != (len(nodes) - 1, 2) or edges.min() < 0 or edges.max() >= len(nodes):
        raise ValueError("TMAP returned an invalid spanning tree")
    nodes[["x", "y"]] = xy
    nodes.to_csv(output / "dataset-tmap-nodes.csv", index=False)
    similarities, summary = similarity_distributions(nodes)
    similarities.to_csv(output / "dataset-tmap-similarities.csv", index=False)
    summary.to_csv(output / "dataset-tmap-similarity-summary.csv", index=False)
    dataset_overview(nodes).to_csv(output / "dataset-overview.csv", index=False)
    draw_map(nodes, edges, output, background_label, similarities, artwork)
    git_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    provenance = {
        "status": "exploratory manuscript figure draft",
        "similarity_reference": "endpoint-specific Roche registered before 2025",
        "similarity_overlap_rule": "exclude queries present in the reference by parent SMILES",
        "similarity_summary": summary.to_dict(orient="records"),
        "descriptor_reference": "https://doi.org/10.1021/acs.jcim.6c03598.s001, Figure S1",
        "descriptor_display": "four descriptors; full-collection density; widest 5-95% range",
        "inputs": inputs,
        "config": config,
        "packages": packages,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_revision": git_revision,
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        ),
        "implementation_sha256": sha256(Path(__file__)),
        "cache_key": cache_key,
        "unique_union": len(nodes),
        "edges": len(edges),
        "registration_cohort_counts": cohort_counts,
        "source_counts": {k: len(v) for k, v in groups.items()},
        "overlap_by_endpoint": {
            e: len(groups[f"roche_{e}"] & groups[f"genentech_{e}"]) for e in ("pxr", "cyp")
        },
        "source_workflow": "cyp-public/src/figures/fig1_data_overview.py: panel_c",
        "source_workflow_revision": "c08db4af1d85fbb083fd24ceb127261018586c8b",
        "background_label": background_label,
        "background_source": str(background.resolve()),
    }
    (output / "dataset-tmap-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Saved {artwork}; supporting data in {output}", flush=True)
