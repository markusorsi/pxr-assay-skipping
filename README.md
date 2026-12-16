# From Prediction to Decision: Evaluating the Impact of Machine Learning on Industrial Drug Discovery Workflows for PXR Activation and CYP3A4 Induction

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-0b41cd?style=flat-square&logo=python&logoColor=white)](#run-the-code)
[![License: MIT](https://img.shields.io/badge/License-MIT-007c6b?style=flat-square)](LICENSE)
[![Release DOI: pending](https://img.shields.io/badge/Release_DOI-pending-707070?style=flat-square)](#release-doi)

This repository accompanies our study of how molecular predictions could support
PXR screening and CYP3A4 induction testing in drug discovery. It contains the
modeling and analysis workflows, final figures, and aggregate result tables.
The code is shared so readers can inspect how the analyses were run and reuse
the methods with their own data. This guide follows the paper's figures and
explains each analysis and where to find its code.

<p align="center">
  <a href="https://markusorsi.github.io/pxr-assay-skipping/">
    <img src=".github/images/tmap-banner.png" width="780" alt="Explore the interactive TMAP: browse DrugBank structures and compare Roche and Genentech density overlays. Opens in your browser without installation.">
  </a>
</p>

**Start here:** [Study context](#study-context) · [What is shared](#what-is-shared) · [Figure guide](#figure-guide) · [Run the code](#run-the-code) · [Repository layout](#repository-layout)

---

<a id="study-context"></a>
## Study context

Activation of the pregnane X receptor (PXR) can increase the expression of CYP3A4,
an enzyme involved in drug metabolism of the majority of marketed drugs. In the discovery workflow studied here,
PXR is screened early to identify possible CYP3A4 induction liabilities. Compounds
selected for further development later undergo CYP3A4 induction testing in human
hepatocytes, which measures the downstream response more directly.

We examine two uses for molecular predictions:

| PXR activation | CYP3A4 induction |
| --- | --- |
| Identify compounds unlikely to activate PXR, so their early screening assay could be omitted. | Flag possible induction liabilities before experimental induction testing. |
| Measure how many assays could be saved and how many active compounds would be missed. | Measure how many warnings are correct and how many inducers are identified. |

The study starts by comparing prediction models on their classification performance, then examines uncertainty and
calibration, and finally tests explicit decision rules on later Roche compounds
and an external Genentech collection. All decision outcomes were evaluated
retrospectively using measured assay results. 

```mermaid
flowchart LR
    A["Describe the data<br/>Figure 1"] --> B["Compare models<br/>Figure 2"]
    B --> C["Assess prediction reliability<br/>Figures 3–5"]
    C --> D["Flag CYP3A4 liabilities<br/>Figure 6"]
    C --> E["Evaluate PXR assay skipping<br/>Figure 7"]
    classDef data fill:#e8f0ff,stroke:#0b41cd,color:#16345c;
    classDef methods fill:#eef7f5,stroke:#007c6b,color:#17483f;
    classDef decisions fill:#f3ecf7,stroke:#7d0096,color:#532461;
    class A data;
    class B,C methods;
    class D,E decisions;
```

---

<a id="what-is-shared"></a>
## What is shared

The code makes the experimental setup available for inspection and reuse. You
can follow how compounds were split, how models were fitted, how uncertainty was
evaluated, and how predictions were converted into decisions. The evaluation
functions can also be used with predictions from other models. Because the data comes from active
projects, it is highly confidential, and therefore cannot be shared publicly. 

| Included in this repository | Not distributed |
| --- | --- |
| Model and analysis scripts, including settings and random seeds | Roche and Genentech compound structures, assay measurements, and individual predictions |
| Structure-processing, splitting, and evaluation methods | Internal raw-export adapters and the proprietary MLPP integration used for AttentiveFP |
| Public model integrations and Chemprop logD pretraining code | Internally trained encoder and endpoint-model checkpoints |
| Main and supplementary figure PDFs, aggregate CSV tables, and an interactive TMAP | The complete intermediate outputs needed to regenerate every figure |

**Use this repository to inspect the analyses and adapt the code to your own data.**
The confidential study data are not included, so the published results cannot
be reproduced from this public repository alone. The `data/` and `models/`
directories contain placeholders. To run the workflows on your own data, adjust
the paths, endpoint settings, and cohort checks in the relevant scripts.

---

<a id="figure-guide"></a>
## Figure guide

| Figure | Analysis | What it helps you assess |
| --- | --- | --- |
| [1](#figure-1) | Compound collections | How training and evaluation set chemistry differ |
| [2](#figure-2) | Classification benchmark | How well different models predict each endpoint |
| [3](#figure-3) | Error ranking | Whether uncertainty identifies less reliable predictions |
| [4](#figure-4) | Probability calibration | Whether predicted probabilities match observed frequencies |
| [5](#figure-5) | Conformal prediction | How many compounds receive a single label, and how reliable those labels are |
| [6](#figure-6) | CYP3A4 liability flags | The correctness and frequency of early warnings |
| [7](#figure-7) | PXR assay skipping | Experimental savings and missed active compounds |

The previews below link to the full-resolution PDFs. 

---

<a id="figure-1"></a>
### 1. Describe the compound collections

The evaluation compounds can differ from those used for training. We first
characterize these differences, using registration years to define different Roche
cohorts and Genentech compounds for external evaluation. DrugBank structures
provide a publicly available reference for orientation in chemical space.

Three comparisons describe different aspects of the data:

- **TMAPs** arrange compounds by ECFP4 Tanimoto similarity to show how the collections
  occupy chemical space. 
- **Nearest-neighbor similarity** measures how similar each evaluation compound is
  to its closest match among Roche compounds registered before 2025. This gives a
  quantitative comparison alongside the map.
- **RDKit molecular properties** describe molecular weight, calculated logP,
  topological polar surface area, and rotatable bonds.

Together, these analyses describe the confidential collections without displaying
individual structures. To make the comparison easier to explore, we also provide
an **[interactive TMAP](https://markusorsi.github.io/pxr-assay-skipping/)** that opens
directly in your browser. DrugBank structures can be inspected individually;
Roche and Genentech compounds are shown as aggregate density overlays.
The [HTML file](results/figures/interactive/dataset-tmap.html) can also be downloaded
for local viewing.

<p align="center">
  <a href="results/figures/main/figure_1.pdf"><img src=".github/images/figure_1.png" alt="Figure 1: TMAPs, nearest-neighbor similarity distributions, and molecular property distributions for the compound collections." width="50%"></a>
</p>

**Code:** [Chemical-space calculations](src/ddi_toolbox/evaluation/chemical_space.py) · [Figure 1](scripts/plotting/plot_dataset_tmap.py) · [Interactive TMAP](scripts/plotting/plot_interactive_tmap.py)

**Results:** [Dataset composition, Table S1](results/tables/supplementary/table_s1.csv)

---

<a id="figure-2"></a>
### 2. Compare predictive performance

Both endpoints are binary classification tasks. A compound is labeled active
when its response reaches at least 20% of the assay-specific positive control.
The internal datasets contain 1,820 PXR compounds and 677 CYP3A4 compounds.

The benchmark compares 47 configurations per endpoint: 36 combinations of tabular
classifiers and molecular representations, eight single-task graph models, and
three multitask graph models. Tabular models use fixed fingerprints, descriptors,
or pretrained embeddings.

The same seven chemically clustered folds are used across configurations. Each
fold is tested once while the others are used for training. Matthews correlation
coefficient (MCC) is the primary metric of comparison.

<p align="center">
  <a href="results/figures/main/figure_2.pdf"><img src=".github/images/figure_2.png" alt="Figure 2: Ranked MCC values and variation across seven chemical folds for PXR and CYP3A4 models." width="50%"></a>
</p>

**Code:** [Fold construction](scripts/data/create_folds.py) · [Classification experiments](scripts/experiments/classification/) · [Metrics](src/ddi_toolbox/evaluation/classification.py) · [Statistical comparison and plotting](scripts/evaluation/plot_classification.py)

**Results:** [Classification metrics, Table S2](results/tables/supplementary/table_s2.csv) · [Configurations, Table S8](results/tables/supplementary/table_s8.csv)

---

<a id="figure-3"></a>
### 3. Identify predictions that are more likely to be wrong

A model's average performance does not tell us which individual predictions are
reliable. We compare uncertainty estimates based on predicted probabilities,
ensemble variance, a separately trained error model, and distance from training
compounds in fingerprint or latent space. 

Predictions are ordered from least to most uncertain. A risk–coverage curve
shows the average prediction error as more compounds are retained. Here, error
is the absolute difference between the predicted active probability and the
observed binary label. A lower area under this curve (AURC) means that predictions
ranked as less uncertain have smaller errors.

<p align="center">
  <a href="results/figures/main/figure_3.pdf"><img src=".github/images/figure_3.png" alt="Figure 3: Comparison of uncertainty methods using AURC and risk–coverage curves." width="50%"></a>
</p>

**Code:** [Uncertainty experiments](scripts/experiments/error_ranking/) · [Error-ranking metrics](src/ddi_toolbox/evaluation/error_ranking.py)

**Results:** [Table S3](results/tables/supplementary/table_s3.csv) · [Model-specific figures S1–S4](results/figures/supplementary/)

---

<a id="figure-4"></a>
### 4. Check what the probabilities mean

Error ranking concerns the order of predictions. Calibration concerns their
numerical values: among compounds assigned an active probability near 0.8, for
example, approximately 80% should be active if those probabilities are calibrated.
This becomes relevant when a decision depends on a probability threshold.

We compare uncalibrated probabilities with Platt scaling, isotonic regression,
beta calibration, temperature scaling, and Venn–Abers calibration. Each
transformation is fitted on a separate calibration fold and assessed on the test
fold. Expected calibration error (ECE) summarizes agreement between predicted
probabilities and observed frequencies; the Brier score measures squared
probability error.

<p align="center">
  <a href="results/figures/main/figure_4.pdf"><img src=".github/images/figure_4.png" alt="Figure 4: Calibration metrics and reliability curves before and after probability calibration." width="50%"></a>
</p>

**Code:** [Calibration experiments](scripts/experiments/calibration/) · [Calibration methods and metrics](src/ddi_toolbox/evaluation/calibration.py)

**Results:** [Table S4](results/tables/supplementary/table_s4.csv) · [Model-specific figures S5–S8](results/figures/supplementary/)

---

<a id="figure-5"></a>
### 5. Allow the model to return an uncertain assignment

Conformal prediction uses a calibration set to decide which labels to include
for a new compound. The output can be inactive only, active only, both labels,
or neither. A prediction containing one label is called a singleton.

We compare standard least ambiguous classification (LAC) with class-conditional
Mondrian LAC, which calibrates active and inactive labels separately. Increasing
the target coverage generally leaves fewer compounds with a single-label
prediction. The internal evaluations use five folds for training, one for
calibration, and one for testing, rotating through all seven test folds.

Inactive singletons are candidates for PXR assay skipping; active singletons
could provide liability warnings. We therefore examine their number and
correctness separately.

<p align="center">
  <a href="results/figures/main/figure_5.pdf"><img src=".github/images/figure_5.png" alt="Figure 5: Active, inactive, ambiguous, and empty conformal prediction sets, with their counts and reliability." width="50%"></a>
</p>

**Code:** [Conformal experiments](scripts/experiments/conformal/) · [Prediction sets and evaluation](src/ddi_toolbox/evaluation/conformal.py)

**Results:** [Table S5](results/tables/supplementary/table_s5.csv) · [Model-specific figures S9–S12](results/figures/supplementary/)

---

<a id="figure-6"></a>
### 6. Use predictions to flag CYP3A4 induction liabilities

The first decision application asks whether a high predicted probability can
provide an early warning of induction liability. We use TabICL with embeddings
from a logD-pretrained Chemprop encoder and flag compounds at active-probability
thresholds of 0.50, 0.70, and 0.90. These evaluations use raw probabilities, without
post hoc calibration or conformal prediction.

Two measures describe the warnings: **precision** is the proportion of flagged
compounds that are inducers, and **recall** is the proportion of all inducers
that were flagged. A threshold can produce mostly correct warnings while still
missing most inducers.

<p align="center">
  <a href="results/figures/main/figure_6.pdf"><img src=".github/images/figure_6.png" alt="Figure 6: Correct and incorrect CYP3A4 liability flags at three probability thresholds on temporal and external sets." width="50%"></a>
</p>

**Code:** [CYP3A4 decision experiment](scripts/experiments/selection/cyp3a4_induction/tabicl_logd.py) · [Decision metrics](src/ddi_toolbox/evaluation/selection.py)

**Results:** [Table S6](results/tables/supplementary/table_s6.csv)

---

<a id="figure-7"></a>
### 7. Use predictions to decide when PXR testing could be omitted

The second application asks whether compounds predicted inactive could skip the
early PXR assay. We compare fixed probability thresholds of 0.05, 0.10, and 0.20,
thresholds selected from historical data, and inactive singletons from standard
and Mondrian conformal prediction.

Historical threshold selection maximizes assay savings while missing at most
10% of historical actives. That limit is an analysis choice, not a universally
acceptable operational error rate. The selected threshold is then applied to
new compounds without adjustment. Its missed-active rate can differ from the
historical value.

The decision is evaluated from three perspectives:

| Measure | Meaning |
| --- | --- |
| Assays skipped | Fraction of all evaluation compounds selected to omit testing |
| Negative predictive value (NPV) | Fraction of skipped compounds that are experimentally inactive |
| Actives missed | Fraction of all experimentally active compounds selected to skip testing |

For the 2026 Roche holdout, a threshold of 0.05 would have skipped 48.1% of assays
while missing 10.5% of actives. On the external evaluation set, the same threshold
selected only 0.7% of compounds for skipping. The application therefore depends
on both the decision rule and the compounds on which it is used.

The scripts also compare models by assay savings, examine outcomes by similarity
to training compounds, and evaluate whether local calibration improves external
assay skipping. Figures S13 and S14 cover the model comparison and similarity
analyses, respectively.

<p align="center">
  <a href="results/figures/main/figure_7.pdf"><img src=".github/images/figure_7.png" alt="Figure 7: PXR assay savings versus negative predictive value and the fraction of actives missed for probability and conformal rules." width="50%"></a>
</p>

**Code:** [Full-training probability rules](scripts/experiments/selection/internal_pxr/tabicl_logd_full.py) · [Historical threshold selection](scripts/experiments/selection/internal_pxr/tune_full_thresholds.py) · [Conformal rules](scripts/experiments/selection/internal_pxr/tabicl_logd.py) · [Local calibration](scripts/experiments/selection/internal_pxr/calibrate_gred.py) · [Model comparison](scripts/experiments/selection/internal_pxr/compare_models.py) · [Similarity analysis](scripts/plotting/plot_similarity_utility.py)

**Results:** [Decision outcomes](results/tables/supplementary/table_s7_policies.csv) · [Tuned thresholds](results/tables/supplementary/table_s7_threshold_selection.csv) · [Similarity strata](results/tables/supplementary/table_s7_similarity_strata.csv) · [Figure S13](results/figures/supplementary/figure_s13.pdf) · [Figure S14](results/figures/supplementary/figure_s14.pdf)

---

<a id="run-the-code"></a>
## Run the code with your own data

### Install the environment

Use Python 3.12 or later and [uv](https://docs.astral.sh/uv/). Run commands from
the repository root. The lockfile records the resolved dependency versions.

```bash
uv sync --locked --no-dev
```

For TMAPs and manuscript figure assembly, include the plotting dependencies:

```bash
uv sync --locked --no-dev --extra plotting
```

Pretrained workflows may download large checkpoints on first use. The
random-forest example below uses calculated fingerprints and needs no model
checkpoint.

### Start with random forest and ECFP4 fingerprints

Supply a CSV at `data/ml_ready/internal-pxr.csv`, or change `DATA_PATH` in the
[experiment script](scripts/experiments/classification/internal_pxr/rf_ecfp4.py).
Each row represents one standardized parent structure.

| Column | Contents |
| --- | --- |
| `compound_id` | Your compound identifier |
| `smiles` | Valid standardized parent SMILES |
| `pxr_label` | Binary measured label: 0 for inactive, 1 for active |
| `fold` | Integer cross-validation assignment; the study uses 0–6 |

Assign folds before running the experiment, keeping each structure in one fold
and both classes in every training subset. The
[fold-construction script](scripts/data/create_folds.py) shows the study's
chemical clustering and balancing procedure; its input paths target the two
study endpoints and must be adapted for other datasets.

```bash
uv run python -m scripts.experiments.classification.internal_pxr.rf_ecfp4
uv run python -m scripts.evaluation.consolidate_classification
```

The experiment saves predictions, metrics, and configuration details under
`results/classification/internal-pxr/rf-ecfp4/`. The second command combines
completed classification experiments into `results/classification/summary.csv`.

### Continue with uncertainty and calibration

These examples read the same prepared table and each fit their own models using
separate training, calibration, and test folds:

```bash
uv run python -m scripts.experiments.error_ranking.internal_pxr.rf_ecfp4_probability
uv run python -m scripts.experiments.calibration.internal_pxr.rf_ecfp4_platt
uv run python -m scripts.experiments.conformal.internal_pxr.rf_ecfp4_mondrian_lac
```

For an existing model, the functions in
[`src/ddi_toolbox/evaluation/`](src/ddi_toolbox/evaluation/) can instead be used
with your prediction tables. The usual columns are `fold`, `y_true`, and `y_pred`,
where `y_pred` is the predicted probability of activity. Individual analyses
require additional information, such as uncertainty scores or calibration labels.

<details>
<summary><strong>Other endpoints, model checkpoints, and temporal inputs</strong></summary>

- CYP3A4 modeling tables use `cyp_label` instead of `pxr_label`.
- Temporal analyses read `data/processed/metadata/<dataset>-dates.csv` with
  `compound_id` and `registration_date` in `YYYY-MM-DD` format. The study's date
  cutoffs, cohort sizes, and consistency checks need adjustment for other data.
- Public model integrations are under [`src/ddi_toolbox/encoding/`](src/ddi_toolbox/encoding/)
  and [`src/ddi_toolbox/modeling/`](src/ddi_toolbox/modeling/). Their modules specify
  checkpoint locations and model-specific requirements.
- KERMT needs its upstream source as well as the checkpoint. The required source
  revision is specified in [`kermt.py`](src/ddi_toolbox/encoding/kermt.py).
- The internal logD encoders are not distributed. The
  [Chemprop pretraining script](scripts/pretraining/chemprop_v2_logd.py) can be
  adapted to your own auxiliary measurements.
- The proprietary MLPP/AttentiveFP integration is not included in this release.

</details>

<details>
<summary><strong>Regenerate figures when the required inputs are available</strong></summary>

The plotting scripts read experiment outputs and, for some analyses, compound
structures. The included aggregate tables do not replace every required input.
With those inputs available, the main entry points are:

```bash
uv run python -m scripts.plotting.manuscript.generate_all
uv run python -m scripts.plotting.plot_supplementary
uv run python -m scripts.plotting.plot_interactive_tmap
```

Plotting falls back to Matplotlib's bundled font when the publication fonts are
absent. PNG previews in this README are rendered from the final PDF figures.

</details>

---

<a id="repository-layout"></a>
## Repository layout

```text
src/ddi_toolbox/       Reusable structure, encoding, modeling, and evaluation functions
scripts/
  data/               Data preparation and fold construction
  pretraining/        Auxiliary logD pretraining
  experiments/        Classification, uncertainty, calibration, and decision experiments
  evaluation/         Result consolidation, summaries, and diagnostic plots
  plotting/           Main, supplementary, and interactive figures
  manuscript/         Supplementary table assembly from saved outputs
results/
  figures/main/       Figures 1–7
  figures/supplementary/ Figures S1–S14
  figures/interactive/ Downloadable TMAP HTML
  tables/supplementary/ Aggregate CSV tables
.github/images/       README previews of the main figures
data/                 Placeholders for your local datasets
models/               Placeholders for your local checkpoints
```

---

<a id="release-doi"></a>
## License and release

The original code in this repository is available under the [MIT License](LICENSE).
Third-party software, model checkpoints, and data retain their respective licenses.

**Release DOI:** To be added.
<!-- When the release DOI is assigned, add its link here and update the DOI badge above. -->

[Back to the beginning](#study-context)
