"""Synthetic checks for analysis/v24_p1/asymmetry.py (asymmetry index SDs with the Table 2 estimators)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v24_p1"))
import asymmetry as asy  # noqa: E402


def test_asymmetry_index_ignores_a_scaling_shared_by_both_sides():
    assert asy.asym([4.2], [3.8])[0] == pytest.approx(5.0)
    assert asy.asym([4.2 * 1.07], [3.8 * 1.07])[0] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        asy.asym([0.0], [1.0])


def test_scanner_sd_centres_people_and_drops_single_scan_scanners():
    v = pd.Series([1.0, 3.0, 11.0, 13.0, 50.0])
    scanner = pd.Series(["A", "B", "A", "B", "C"])
    person = pd.Series(["p1", "p1", "p2", "p2", "p3"])
    sd, n = asy.scanner_sd(v, scanner, person)
    assert n == 2 and sd == pytest.approx(np.std([-1.0, 1.0], ddof=1))


def test_pooled_and_median_cell_sd():
    v = pd.Series([0.0, 2.0, 10.0, 10.0, 10.0, 7.0])
    g = pd.Series(["a", "a", "b", "b", "b", "c"])
    sd, n = asy.pooled_within(v, g)
    assert n == 2 and sd == pytest.approx(np.sqrt(2.0 / 3.0))
    med, k = asy.median_cell_sd(v, g)
    assert k == 2 and med == pytest.approx(np.median([np.sqrt(2.0), 0.0]))


def test_within_part_plus_between_part_is_total():
    v = pd.Series([1.0, 2.0, 4.0, 7.0, 8.0])
    g = pd.Series([0, 0, 1, 1, 1])
    w = asy.within_part(v, g)
    m = v.groupby(g).transform("mean")
    b = np.sqrt(((m - v.mean()) ** 2).sum() / (len(v) - 1))
    assert w ** 2 + b ** 2 == pytest.approx(v.var(ddof=1))


def test_anchor_flags_a_wrong_cell():
    rows = [{"source": s, "dataset": d, "structure": k, "bilateral_sd_pct": want}
            for (s, d), cells in asy.ANCHOR.items() for k, want in cells.items()]
    t = pd.DataFrame(rows)
    assert asy.check_anchor(t) == []
    t.loc[0, "bilateral_sd_pct"] += 0.1
    assert len(asy.check_anchor(t)) == 1
