# DDI Toolbox

Code and final results for **When Can Molecular Predictions Support Decisions? A
Benchmark of Performance and Uncertainty for PXR Activation and CYP3A4 Induction**.

The study compares molecular representations and classifiers, evaluates prediction
uncertainty, probability calibration and conformal prediction, and examines two
applications: omitting PXR assays for compounds predicted inactive and flagging
potential CYP3A4 induction liabilities. Decision rules are evaluated on temporal
holdouts and an external compound collection.

## What is included

- Classification, uncertainty and decision-rule experiments.
- Reusable data-processing, encoding and evaluation code.
- The final main and supplementary figures and aggregate tables.
- An interactive chemical-space map with public DrugBank structures and aggregate
  density overlays for the confidential collections.

Roche and Genentech compound records, assay measurements, predictions for individual
compounds, trained weights and internal export mappings are not distributed. The
proprietary MLPP integration used for the AttentiveFP experiments is also excluded.
The full benchmark therefore cannot be reproduced from this repository alone. The
remaining workflows can be used with compatible datasets and model checkpoints.

## Repository layout

```text
data/          Empty directories for local raw, processed and modeling data
models/        Empty directories for local model checkpoints
results/
  figures/main/             Figures 1–7
  figures/supplementary/    Figures S1–S14
  figures/interactive/      Interactive TMAP
  tables/supplementary/     Aggregate supplementary tables
scripts/
  data/        Structure preparation and fold construction
  pretraining/ Encoder pretraining
  experiments/ Classification, uncertainty and decision-rule experiments
  evaluation/  Result consolidation and analysis
  plotting/    Main, supplementary and interactive figures
  manuscript/  Table assembly and document export utilities
src/ddi_toolbox/ Reusable Python package
```

Data and model directories contain placeholders only. Intermediate results, local
assets, manuscripts and development material are excluded from version control.

## Installation

Python 3.12 or later and [uv](https://docs.astral.sh/uv/) are required. Run commands
from the repository root:

```bash
uv sync --locked --no-dev
```

For TMAPs and manuscript figure assembly, include the plotting dependencies:

```bash
uv sync --locked --no-dev --extra plotting
```

Some encoders download public checkpoints or require a local checkpoint. Internally
pretrained logD checkpoints are not included; the Chemprop pretraining script is
provided for use with your own auxiliary data. Plotting falls back to Matplotlib's
bundled font when local publication assets are unavailable.

## Using the code

Experiment scripts define their inputs, outputs, model settings and random seeds
near the top of each file. Modeling tables use `compound_id`, standardized parent
`smiles`, a binary endpoint label (`pxr_label` or `cyp_label`), and a `fold` column
for cross-validation. The temporal analyses read separate date tables from
`data/processed/metadata/<dataset>-dates.csv`, with `compound_id` and
`registration_date` in `YYYY-MM-DD` format. No internal export schema is required.

For example, with a compatible PXR dataset at `data/ml_ready/internal-pxr.csv`:

```bash
uv run python -m scripts.experiments.classification.internal_pxr.rf_ecfp4
uv run python -m scripts.evaluation.consolidate_classification
```

The reusable evaluation functions operate on prediction tables containing `fold`,
`y_true` and `y_pred`, where `y_pred` is the predicted probability of activity.
Individual experiment outputs remain local and are ignored by Git.

Figure-generation scripts use the saved experiment outputs; the final PDFs and
aggregate tables alone are not sufficient to regenerate every figure. With the
required local inputs available:

```bash
uv run python -m scripts.plotting.manuscript.generate_all
uv run python -m scripts.plotting.plot_supplementary
uv run python -m scripts.plotting.plot_interactive_tmap
```

Document exporters additionally require local manuscript sources, `python-docx`,
Pandoc, Poppler and the fonts specified in the export scripts.

## Viewing the results

The [main figures](results/figures/main/),
[supplementary figures](results/figures/supplementary/) and
[supplementary tables](results/tables/supplementary/) can be inspected directly.

Download [the interactive TMAP](results/figures/interactive/dataset-tmap.html) and
open it in a browser. Internet access is needed to load the viewer dependencies.
Selectable points contain DrugBank structures and identifiers only. Roche and
Genentech collections are shown as coarse density images, with sparse cells
suppressed; individual confidential structures, identifiers and assay values are
not embedded in the HTML.
