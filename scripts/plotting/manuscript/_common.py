"""Reuse existing plot artists and assemble vector PDFs without source-file writes."""

import importlib.util
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from pypdf import PdfReader, PdfWriter, Transformation

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "results/figures/main"
MM = 72 / 25.4


def capture(script: str, function: str = "main", args: tuple = ()) -> Figure:
    """Run the original calculation/plot routine, intercepting every save call."""
    path = ROOT / "scripts/evaluation" / script
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    figures = []

    def retain(fig, *args, **kwargs):
        if fig not in figures:
            figures.append(fig)

    # CLI defaults select TabICL-logD. Never write to the source output paths.
    with (
        patch.object(Figure, "savefig", retain),
        patch.object(sys, "argv", [str(path)]),
        redirect_stdout(io.StringIO()),
    ):
        getattr(module, function)(*args)
    if len(figures) != 1:
        raise ValueError(f"Expected one figure from {script}, found {len(figures)}")
    return figures[0]


def typography(fig: Figure, size: float = 8) -> None:
    """Set physical type sizes; retain colors, plotted values, and axis limits."""
    for text in fig.findobj(Text):
        text.set_fontsize(size)
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(size + 0.5)
        ax.yaxis.label.set_fontsize(size + 0.5)
        ax._left_title.set_fontsize(size + 1)
        ax.title.set_fontsize(size + 1)


def position(ax: Axes, x: float, y: float, width: float, height: float) -> None:
    """Position axes in millimeters, with y measured from the page bottom."""
    fig_width, fig_height = ax.figure.get_size_inches() * 25.4
    ax.set_position([x / fig_width, y / fig_height, width / fig_width, height / fig_height])


def label(fig: Figure, text: str, x: float, y: float) -> None:
    """Place a bold panel label in physical millimeters from the bottom left."""
    width, height = fig.get_size_inches() * 25.4
    fig.text(x / width, y / height, text, fontsize=10, fontweight="bold", va="top")


def vector(fig: Figure) -> PdfReader:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    buffer.seek(0)
    return PdfReader(buffer)


def save(
    number: int, width: float, height: float, panels: list[tuple[PdfReader, float, float]]
) -> None:
    """Merge (PDF reader, x_mm, y_mm) layers at native scale at native scale."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    page = writer.add_blank_page(width=width * MM, height=height * MM)
    for reader, x, y in panels:
        page.merge_transformed_page(reader.pages[0], Transformation().translate(x * MM, y * MM))
    writer.add_metadata(
        {"/Title": f"Manuscript Figure {number}", "/Creator": "ddi-toolbox figure assembly"}
    )
    output = OUTPUT / f"figure_{number}.pdf"
    with output.open("wb") as stream:
        writer.write(stream)
    plt.close("all")
    print(f"Saved {output.relative_to(ROOT)} ({width:g} x {height:g} mm)")
