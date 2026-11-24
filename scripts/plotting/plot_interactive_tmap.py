"""Prepare a local interactive TMAP with public structures and confidential density layers."""

import argparse
from pathlib import Path

from ddi_toolbox.evaluation.interactive_chemical_space import generate_interactive

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Export the current layout for inspection without publishing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-directory", type=Path, default=ROOT / "results/chemical-space/dataset-tmap"
    )
    parser.add_argument(
        "--background", type=Path, default=ROOT / "data/raw/external/drugbank-structures.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/figures/interactive/dataset-tmap.html",
    )
    args = parser.parse_args()
    generate_interactive(args.data_directory, args.background, args.output)


if __name__ == "__main__":
    main()
