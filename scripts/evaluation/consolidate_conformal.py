"""Consolidate completed conformal experiments into one table."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[2]
RESULTS_DIR = ROOT / "results/conformal"
OUTPUT_PATH = RESULTS_DIR / "summary.csv"


def main() -> None:
    """Write one row per coverage level and completed experiment."""
    rows = []

    for metrics_path in sorted(RESULTS_DIR.glob("*/*/metrics.csv")):
        experiment_dir = metrics_path.parent
        configuration_path = experiment_dir / "configuration.json"
        if not configuration_path.exists():
            continue

        configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
        metrics = pd.read_csv(metrics_path)
        overall = metrics.loc[metrics["fold"].astype(str) == "overall"]
        if overall.empty:
            raise ValueError(f"No overall rows in {metrics_path}")

        for _, result in overall.iterrows():
            scores = result.drop(labels=["calibration_fold", "fold"]).to_dict()
            scores["n"] = int(scores["n"])
            rows.append(
                {
                    "dataset": configuration["dataset"],
                    "configuration": experiment_dir.name,
                    "model": configuration["model"],
                    "encoding": configuration.get(
                        "encoding", configuration.get("features", configuration.get("graph", ""))
                    ),
                    "initialization": configuration.get("initialization", ""),
                    **scores,
                }
            )

    if not rows:
        raise ValueError(f"No completed experiments found in {RESULTS_DIR}")

    summary = pd.DataFrame(rows).sort_values(
        ["dataset", "configuration", "conformal_method", "alpha"]
    )
    summary.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(summary)} conformal results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
