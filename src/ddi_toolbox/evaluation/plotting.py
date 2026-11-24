"""Shared typography and physical widths for scientific figures."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).parents[3]
SINGLE_WIDTH = 140 / 25.4
DOUBLE_WIDTH = 280 / 25.4


def apply_style() -> None:
    """Use local publication assets when available, otherwise Matplotlib's bundled font."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            "errorbar.capsize": 3,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 1200,
            "pdf.fonttype": 42,
        }
    )
    for font in (ROOT / "assets/fonts").glob("SpaceGrotesk-*.ttf"):
        font_manager.fontManager.addfont(font)
    style = ROOT / "assets/plot.mplstyle"
    if style.is_file():
        plt.style.use(style)
        try:
            font_manager.findfont(plt.rcParams["font.family"][0], fallback_to_default=False)
        except ValueError:
            plt.rcParams["font.family"] = "DejaVu Sans"
