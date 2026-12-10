"""Synthetic checks for analysis/v23_rq4/rq4_confound_plots.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v23_rq4"))

import rq4_confound_plots as rp  # noqa: E402


def _table(drop=None):
    rows = []
    a = {"m1": 1.0, "m2": -0.5, "m3": -0.5}
    b = {"s1": 2.0, "s2": 0.0, "s3": -3.0, "s4": 1.0}
    for m, av in a.items():
        for s, bv in b.items():
            if (m, s) != drop:
                rows.append({"method": m, "session": s, "y": 10 + av + bv})
    return pd.DataFrame(rows), a, b


@pytest.mark.parametrize("drop", [None, ("m2", "s3")])
def test_two_way_recovers_additive_effects_complete_and_unbalanced(drop):
    d, a, b = _table(drop)
    fa, fb, res, mu = rp.two_way(d, "method", "session", "y")
    assert np.allclose(res, 0, atol=1e-6)
    assert np.allclose(fb.loc[list(b)] - fb.loc[list(b)].mean(), np.array(list(b.values())) - np.mean(list(b.values())), atol=1e-6)


def test_two_way_rejects_duplicate_cells():
    d, _, _ = _table()
    with pytest.raises(ValueError):
        rp.two_way(pd.concat([d, d.iloc[:1]]), "method", "session", "y")


def test_detrended_sd_is_zero_for_a_line():
    x = np.arange(6.0)
    assert rp.detrended_sd(x, 2 * x + 1) == pytest.approx(0, abs=1e-9)
