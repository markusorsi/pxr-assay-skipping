"""Check source integrity, SI coverage, and decisions against saved predictions."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ddi_toolbox.evaluation.selection import select_skipping_threshold

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "results/tables/supplementary"
SOURCE = ROOT / "docs/manuscript/si/supplementary.md"
for path, record in json.loads((HERE / "source_manifest.json").read_text()).items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == record["sha256"], path
source = SOURCE.read_text()
assert [int(n) for n in re.findall(r"^Figure S(\d+)\.", source, re.M)] == list(range(1, 15))
assert [int(n) for n in re.findall(r"^Table S(\d+)\.", source, re.M)] == list(range(1, 9))
assert "[REF]" not in source
checked = 0
folders = [
    ROOT / "results/selection" / d / f
    for d, f in [
        ("cyp3a4-induction", "tabicl-logd-2026-full"),
        ("cyp3a4-induction", "tabicl-logd-2025-2026-full"),
        ("gred-cyp3a4-induction", "tabicl-logd-2026-full"),
        ("internal-pxr", "tabicl-logd-2026-full"),
        ("internal-pxr", "tabicl-logd-2025-2026-full"),
        ("internal-pxr", "tabicl-logd-2026"),
        ("internal-pxr", "tabicl-logd-2025-2026"),
        ("gred-pxr", "tabicl-logd-calibration"),
    ]
]
for folder in folders:
    metrics = pd.read_csv(folder / "metrics.csv")
    pred = pd.read_csv(folder / "predictions.csv")
    for _, row in metrics.iterrows():
        p = pred.copy()
        if "threshold" in metrics:
            selected = p.y_pred >= row.threshold
            assert selected.sum() == row.n_flagged
            assert (selected & p.y_true.eq(1)).sum() == row.tp
        else:
            for key in ["policy", "setup", "conformal_method", "alpha"]:
                if key in metrics and key in p and pd.notna(row[key]):
                    p = p[np.isclose(p[key], row[key]) if key == "alpha" else p[key].eq(row[key])]
            selected = p.decision.eq("skip")
            assert selected.sum() == row.n_skipped, (folder, row.to_dict(), p.decision.unique())
            assert (selected & p.y_true.eq(1)).sum() == row.fn
        assert len(p) == row.n
        assert p.y_true.sum() == row.n_actives
        checked += 1
assert checked == 37
folder = ROOT / "results/selection/internal-pxr/tabicl-logd-full-threshold-selection"
metrics = pd.read_csv(folder / "metrics.csv")
pred = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
exported = pd.read_csv(HERE / "table_s7_threshold_selection.csv")
pd.testing.assert_frame_equal(metrics, exported, check_exact=False, rtol=1e-10, atol=1e-12)
settings = json.loads((folder / "configuration.json").read_text())
for path, digest in settings["sha256"].items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path

for period, record in settings["histories"].items():
    cal = pred[
        (pred.cohort == "Historical cross-validation")
        & (pred.policy == "tuned")
        & (pred.period == period)
    ]
    assert (
        select_skipping_threshold(cal.y_pred.to_numpy(), cal.y_true.to_numpy(), 0.1)
        == record["threshold"]
    )
for _, row in metrics.iterrows():
    p = pred[
        (pred.cohort == row.cohort) & (pred.policy == row.policy) & (pred.period == row.period)
    ]
    selected = p.y_pred < row.threshold
    assert np.array_equal(selected, p.decision.eq("skip"))
    assert len(p) == row.n and p.y_true.sum() == row.n_actives
    assert selected.sum() == row.n_skipped and p.loc[selected, "y_true"].sum() == row.fn
    assert np.isclose(row.skip_rate, row.n_skipped / row.n)
    assert np.isclose(row.active_miss_rate, row.fn / row.n_actives)
    checked += 1
assert checked == 57
strata = pd.read_csv(HERE / "table_s7_similarity_strata.csv")
pd.testing.assert_frame_equal(
    strata,
    pd.read_csv(ROOT / "results/selection/internal-pxr/similarity-strata/similarity-utility.csv"),
    check_exact=False,
    rtol=1e-10,
    atol=1e-12,
)
assert len(strata) == 40 and "S7F. PXR assay-skipping" in source
for (cohort, policy), group in strata.groupby(["cohort", "policy"]):
    assert group.bin.tolist() == list(range(10))
    row = metrics[
        (metrics.period == "2026") & (metrics.cohort == cohort) & (metrics.policy == policy)
    ].iloc[0]
    for col, expected in [
        ("n", "n"),
        ("n_actives", "n_actives"),
        ("n_skipped", "n_skipped"),
        ("n_missed", "fn"),
    ]:
        assert group[col].sum() == row[expected]
    assert np.allclose(
        group.skip_rate, group.n_skipped / group.n.replace(0, np.nan), equal_nan=True
    )
    assert np.allclose(
        group.active_miss_rate, group.n_missed / group.n_actives.replace(0, np.nan), equal_nan=True
    )
print(
    f"Validated {checked} decision policies against saved predictions; "
    "source hashes and numbering intact."
)
