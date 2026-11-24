"""Compare Roche and Genentech collections on a shared DrugBank TMAP background."""

import argparse
from pathlib import Path

from ddi_toolbox.evaluation.chemical_space import generate

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Generate an exploratory figure; retain all artifacts outside version control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--background", type=Path, default=ROOT / "data/raw/external/drugbank-structures.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/chemical-space/dataset-tmap")
    parser.add_argument("--figure", type=Path, default=ROOT / "results/figures/main/figure_1.pdf")
    parser.add_argument("--background-label", default="DrugBank")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.background, args.output, args.seed, args.background_label, artwork=args.figure)


if __name__ == "__main__":
    main()
