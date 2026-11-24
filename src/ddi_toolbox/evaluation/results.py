"""Write reproducible experiment outputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd


def save_results(
    output_dir: Path,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    configuration: Mapping[str, object] | None = None,
) -> None:
    """Write predictions, metrics, and optional configuration without overwriting a run."""
    output_dir.mkdir(parents=True, exist_ok=False)

    sort_columns = [
        column
        for column in ("configuration", "seed", "fold", "compound_id")
        if column in predictions
    ]
    if sort_columns:
        predictions = predictions.sort_values(sort_columns, kind="stable")

    predictions.to_csv(output_dir / "predictions.csv", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    if configuration is not None:
        path = output_dir / "configuration.json"
        path.write_text(
            json.dumps(configuration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
