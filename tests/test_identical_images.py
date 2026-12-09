"""The SRPBS scan set of the cross-dataset prediction (paper Fig 4) must equal the Table 2 set (identical-image rule, 95 scans).

Bug 2026-12-09: budget_covariance.py and budget_fig3_correlation.py dropped only the ATT site. On the raw
SRPBS table that keeps the 4 scans whose image is stored under two people (99 scans instead of 95).
The synthetic tests run always; the real-table test runs when SRPBS_CONTRAST_VOLUMES points to the raw
SRPBS contrast_volumes.tsv (a tabular file, no images).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import budget_covariance as bc  # noqa: E402
import identical_images as ii  # noqa: E402


def _synthetic_srpbs() -> pd.DataFrame:
    """3 people x sites A, B, ATV + ATT copies of ATV (one per person) + one image shared by p1 and p2 at C."""
    rng = np.random.default_rng(0)
    rows = []
    for p in ("p0", "p1", "p2"):
        for g in ("A", "B", "ATV"):
            rows.append({"person": p, "group": g, **{c: float(rng.uniform(1, 9)) for c in ii.IDENTITY_COLUMNS}})
    for p in ("p0", "p1", "p2"):  # ATT copy of ATV, listed first as in the real table
        atv = next(r for r in rows if r["person"] == p and r["group"] == "ATV")
        rows.insert(0, {**atv, "group": "ATT"})
    shared = {c: float(rng.uniform(1, 9)) for c in ii.IDENTITY_COLUMNS}
    rows += [{"person": "p1", "group": "C", **shared}, {"person": "p2", "group": "C", **shared}]
    return pd.DataFrame(rows)


def _signature_people(d: pd.DataFrame) -> pd.Series:
    return d["person"].groupby(ii.image_signature(d, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)).nunique()


def test_rule_removes_shared_images_and_copies():
    raw = _synthetic_srpbs()
    kept, n = ii.drop_identical_images(raw, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
    assert n == {"shared_between_people": 2, "repeated_copies": 3, "kept": 9}
    assert _signature_people(kept).max() == 1
    ii.check_one_person_per_image(kept, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
    # the old rule (drop the ATT site only) keeps the shared image: it would fail the check
    old = raw[raw["group"] != "ATT"]
    assert len(old) == 11
    with pytest.raises(ValueError):
        ii.check_one_person_per_image(old, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)


def test_loader_uses_the_rule_and_checks_the_count(tmp_path):
    path = tmp_path / "contrast_volumes.tsv"
    _synthetic_srpbs().to_csv(path, sep="\t", index=False)
    d = bc.load_srpbs_scan_set(path, 9, set())
    assert len(d) == 9 and "hippocampus" in d.columns
    with pytest.raises(ValueError, match="expected 11"):
        bc.load_srpbs_scan_set(path, 11, set())
    with pytest.raises(ValueError, match="not all found"):
        bc.load_srpbs_scan_set(path, 9, {("p9", "A")})


def test_identity_columns_match_table2_script():
    src = (Path(__file__).resolve().parents[1] / "analysis" / "contrast_offset_multi.py").read_text(encoding="utf-8")
    assert "ii.drop_identical_images(" in src
    assert "SRPBS_DUPLICATE_SITE" not in src
    for name in ("budget_covariance.py", "budget_fig3_correlation.py"):
        text = (Path(__file__).resolve().parents[1] / "analysis" / name).read_text(encoding="utf-8")
        code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
        assert not any('!= cov.SRPBS_DUPLICATE_SITE' in ln or '!= SRPBS_DUPLICATE_SITE' in ln for ln in code), name


@pytest.mark.skipif(not os.environ.get("SRPBS_CONTRAST_VOLUMES"), reason="SRPBS_CONTRAST_VOLUMES not set")
def test_real_srpbs_table_gives_95_scans_one_person_per_image():
    path = Path(os.environ["SRPBS_CONTRAST_VOLUMES"])
    d = bc.load_srpbs_scan_set(path, ii.SRPBS_SCANS_AFTER_RULE, set())
    assert len(d) == 95
    assert d["group"].nunique() == 11
    back = d.rename(columns={s: f"{s}_ml" for s in bc.STRUCTURES})
    assert _signature_people(back).max() == 1
    assert not d.duplicated(["person", "group"]).any()
