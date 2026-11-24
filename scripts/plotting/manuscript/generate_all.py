"""Regenerate every main-text figure without writing to the original plot directories."""

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    scripts = Path(__file__).resolve().parent
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run(
        [sys.executable, str(scripts.parent / "plot_dataset_tmap.py")], check=True, env=environment
    )
    for number in range(2, 8):
        subprocess.run(
            [sys.executable, "-B", str(scripts / f"figure_{number}.py")],
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
