"""SRPBS repair aggregator on synthetic tables (no SRPBS data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v24_p1"))
import srpbs_skull_repair_v2_agg as m  # noqa: E402


def _tbl(sites, scale, rng, brain):
    return pd.DataFrame({"key": [f"s_ses-site{s}" for s in sites], "reference": "s_ses-siteREF", "skull_cap_scale": scale,
                         "scale_range_3_seeds": rng, "skull_cap_scale_volume_pct": [100 * (x ** 3 - 1) for x in scale],
                         "brain_labels_pct": brain})


def test_repair_counts_and_sd():
    v1 = _tbl(["A", "B", "C"], [1.02, 1.0, 1.0], [0.0001, 0.01, 0.0001], [0.0, 0.0, 0.0])  # A mismatch, B unstable
    v2 = _tbl(["A"], [1.0], [0.0001], [0.0])
    r = m.summarize(v1, v2)
    assert (r["before_unstable"], r["before_mismatch"], r["before_either"]) == (1, 1, 2)
    assert (r["after_unstable"], r["after_mismatch"], r["after_either"], r["repaired"]) == (1, 0, 1, 1)
    assert r["remaining_by_site"] == "B:1"
    assert r["n_sites"] == 4  # three movers plus the reference at 0
    assert r["after_site_sd"] < r["before_site_sd"]
    assert np.isclose(r["after_site_sd"], 0.0)
