"""Export public DrugBank points with coarse, suppressed confidential density layers.

Follows the public-points/density-cloud separation in the current public
markusorsi/cyp-induction/src/figures/tmap_interactive.py workflow. Its private
cloud builder is not published; the aggregation here is an independent implementation.
"""

import base64
import io
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image
from rdkit import Chem
from scipy.ndimage import gaussian_filter
from tmap.visualization import TmapViz

from ddi_toolbox.data.smiles_standardization import process_smiles
from ddi_toolbox.evaluation.chemical_space import COLORS, ROOT, sha256

GRID_SIZE = 24
MIN_CELL_COUNT = 5
SMOOTHING_SIGMA = 0.8
DENSITY_LEVELS = 4


def density_image(xy: NDArray[np.float64], color: str) -> str:
    """Rasterize normalized coordinates; suppress sparse cells before smoothing.

    Intensity is relative within each layer, not a cross-cohort count scale.
    Export only four nonzero opacity levels, never exact cell counts.
    """
    counts, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=GRID_SIZE, range=((0, 1), (0, 1)))
    counts[counts < MIN_CELL_COUNT] = 0
    smooth = gaussian_filter(counts, sigma=SMOOTHING_SIGMA)
    if smooth.max() > 0:
        smooth /= smooth.max()
    levels = np.rint(smooth * DENSITY_LEVELS) / DENSITY_LEVELS
    rgba = np.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=np.uint8)
    rgba[:, :, :3] = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    rgba[:, :, 3] = np.rint(levels * 190).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(rgba).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def public_payload(nodes: pd.DataFrame, public: pd.DataFrame) -> dict[str, Any]:
    """Allowlist public structures and metadata; discard all private per-point fields."""
    if not nodes.smiles.is_unique or not public.smiles.is_unique:
        raise ValueError("Map and public parent structures must be unique")
    if not set(public.smiles) <= set(nodes.smiles):
        raise ValueError("Public structures are missing from the saved layout")
    xy = nodes[["x", "y"]].to_numpy(dtype=float)
    if not np.isfinite(xy).all() or np.ptp(xy, axis=0).min() <= 0:
        raise ValueError("Invalid map coordinates")
    # One square extent keeps relative distances and the original aspect ratio.
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    span = float(np.ptp(xy, axis=0).max()) * 1.06
    normalized = (xy - center) / span + 0.5
    normalized[:, 1] = 1 - normalized[:, 1]
    positions = pd.DataFrame(normalized, columns=["x", "y"], index=nodes.smiles)
    points = public[["drugbank_id", "smiles"]].merge(
        positions, left_on="smiles", right_index=True, validate="one_to_one"
    )
    layers = []
    for endpoint, title in (("pxr", "PXR activation"), ("cyp", "CYP3A4 induction")):
        for cohort, color in COLORS.items():
            mask = (
                nodes[f"genentech_{endpoint}"].to_numpy(dtype=bool)
                if cohort == "genentech"
                else nodes[f"roche_{endpoint}_cohort"].eq(cohort).to_numpy(dtype=bool)
            )
            name = "Genentech" if cohort == "genentech" else f"Roche {cohort}"
            layers.append(
                {
                    "endpoint": title,
                    "name": name.replace("pre2025", "<2025"),
                    "color": color,
                    "image": density_image(normalized[mask], color),
                }
            )
    return {"points": points.to_dict(orient="records"), "layers": layers}


def native_html(payload: dict[str, Any], edges: list[tuple[int, int]]) -> str:
    """Use TMAP2's native viewer, extending only its density-overlay controls."""
    points = pd.DataFrame(payload["points"])
    viz = TmapViz()
    viz.title = "Chemical space: public DrugBank structures"
    viz.set_points(points.x.to_numpy(), -points.y.to_numpy())
    if edges:
        source, target = zip(*edges, strict=True)
        viz.set_edges(list(source), list(target))
        viz.set_edge_style(color="#777777", width=0.6, opacity=0.25)
    viz.add_color_layout(
        "Source", ["DrugBank"] * len(points), categorical=True, color={"DrugBank": "#b0aaa4"}
    )
    viz.add_smiles(points.smiles.tolist())
    viz.add_label("DrugBank ID", points.drugbank_id.tolist())
    viz.configure_column("DrugBank ID", link_template="https://go.drugbank.com/drugs/{DrugBank ID}")
    viz.configure_card(title_column="DrugBank ID", subtitle_column="Source", fields=["DrugBank ID"])
    viz.searchable = ["DrugBank ID", "SMILES"]
    viz.background_color = "#ffffff"
    viz.point_size = 4.0
    viz.opacity = 0.85
    # TMAP2 normalizes public points again to [-1,1]. Transform image bounds
    # using the same public-point extent; private point coordinates never enter HTML.
    coordinates = points[["x", "y"]].to_numpy(dtype=float)
    center = (coordinates.max(axis=0) + coordinates.min(axis=0)) / 2
    scale = float(np.ptp(coordinates, axis=0).max()) / 2
    bounds = [
        -center[0] / scale,
        (center[1] - 1) / scale,
        (1 - center[0]) / scale,
        center[1] / scale,
    ]
    extension = Path(__file__).with_suffix(".js").read_text()
    extension = extension.replace("__DENSITY_LAYERS__", json.dumps(payload["layers"]))
    extension = extension.replace("__DENSITY_BOUNDS__", json.dumps(bounds))
    # Native runtime is embedded in a JavaScript template literal.
    extension = extension.replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${")
    html: str = viz.to_html()
    # The native light-theme CSS overrides the configured white background.
    html = html.replace(
        '[data-theme="light"], [data-theme="light"] body { background: #0d0d0e !important;',
        '[data-theme="light"], [data-theme="light"] body { background: #ffffff !important;',
    )
    # Start in light mode directly, rather than toggling after the map loads.
    html = html.replace('<html lang="en">', '<html lang="en" data-theme="light">', 1)
    html = html.replace(
        "let isDarkTheme = true;\n"
        "// Force dark background on load regardless of viz.background_color\n"
        "scatterplot.set({ backgroundColor: darkBg });",
        "let isDarkTheme = false;\n"
        "document.documentElement.dataset.theme = 'light';\n"
        "scatterplot.set({ backgroundColor: lightBg });",
    )
    anchor = "\n`;\n\n    const runtimeUrl = mkModule(runtime);"
    if html.count(anchor) != 1:
        raise ValueError("TMAP2 runtime changed; review the density integration before exporting")
    return html.replace(anchor, "\n" + extension + anchor)


def generate_interactive(figure_directory: Path, background: Path, output: Path) -> None:
    """Build one shareable HTML; keep input hashes and audit details in a local sidecar."""
    provenance_path = figure_directory / "dataset-tmap-provenance.json"
    provenance = json.loads(provenance_path.read_text())
    for record in provenance["inputs"].values():
        if sha256(Path(record["path"])) != record["sha256"]:
            raise ValueError("Figure inputs changed; regenerate dataset-tmap first")
    if sha256(background) != provenance["inputs"]["background"]["sha256"]:
        raise ValueError("DrugBank input differs from the static figure")
    nodes_path = figure_directory / "dataset-tmap-nodes.csv"
    nodes = pd.read_csv(nodes_path, keep_default_na=False)
    public = pd.read_csv(background, usecols=["drugbank_id", "smiles"])
    public["smiles"] = public["smiles"].map(process_smiles)
    valid = public["smiles"].map(lambda s: s is not None and Chem.MolFromSmiles(s) is not None)
    public = public.loc[valid].drop_duplicates("smiles").sort_values("smiles")
    payload = public_payload(nodes, public)
    # Membership can overlap DrugBank, but that private membership is never exported.
    allowed = {"drugbank_id", "smiles", "x", "y"}
    if any(set(point) != allowed for point in payload["points"]):
        raise ValueError("Unexpected fields in public export")
    if {point["smiles"] for point in payload["points"]} != set(public.smiles):
        raise ValueError("Export contains structures outside the public allowlist")
    cache = figure_directory / f"layout-{provenance['cache_key'][:16]}.npz"
    with np.load(cache, allow_pickle=False) as saved:
        if not np.allclose(saved["xy"], nodes[["x", "y"]].to_numpy()):
            raise ValueError("Saved layout coordinates differ from the figure node table")
        tree_edges = saved["edges"]
    public_index = {point["smiles"]: i for i, point in enumerate(payload["points"])}
    remap = {i: public_index[s] for i, s in enumerate(nodes.smiles) if s in public_index}
    edges = [(remap[a], remap[b]) for a, b in tree_edges if a in remap and b in remap]
    template = Path(__file__).with_suffix(".js")
    html = native_html(payload, edges)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    audit = {
        "status": "local draft for review; not published",
        "public_points": len(payload["points"]),
        "public_edges": len(edges),
        "viewer": "native tmap2 TmapViz with aggregate density extension",
        "public_point_fields": sorted(allowed),
        "confidential_export": (
            "coarse raster density only; no private records or edges involving private points"
        ),
        "density": {
            "grid_size": GRID_SIZE,
            "minimum_cell_count": MIN_CELL_COUNT,
            "smoothing_sigma_cells": SMOOTHING_SIGMA,
            "nonzero_opacity_levels": DENSITY_LEVELS,
            "normalization": "each layer independently; sparse cells removed before smoothing",
        },
        "layout": "same combined layout as static figure; only public point coordinates exported",
        "inputs": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in (background, nodes_path, provenance_path, cache)
        },
        "implementation_sha256": sha256(Path(__file__)),
        "template_sha256": sha256(template),
        "output_sha256": sha256(output),
        "source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        ),
        "packages": {
            name: version(name) for name in ("numpy", "scipy", "pandas", "rdkit", "pillow", "tmap2")
        },
        "public_workflow_reference": "https://github.com/markusorsi/cyp-induction/blob/main/src/figures/tmap_interactive.py",
    }
    (figure_directory / "dataset-tmap-interactive.provenance.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(f"Saved {output}: {len(public):,} public points and eight aggregate layers")
