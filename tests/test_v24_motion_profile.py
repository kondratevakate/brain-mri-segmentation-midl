"""analysis/v24_p1/motion_profile.py: cell selection, per-structure statistics, rank correlation and its intervals."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

P1 = Path(__file__).resolve().parents[1] / "analysis" / "v24_p1"
sys.path.insert(0, str(P1))
import motion_profile as mp  # noqa: E402


def _mrart():
    return pd.DataFrame({"sub": ["a", "a", "b", "b", "c", "c"], "score": [3, 3, 3, 3, 2, 3],
                         "structure": ["Hippocampus", "Brain mask", "Hippocampus", "Brain mask", "Hippocampus",
                                       "Hippocampus"],
                         "change_pct": [1.0, 9.0, -3.0, 9.0, 50.0, 2.0]})


def test_mrart_keeps_worst_score_and_drops_whole_brain_measures():
    cell = mp.select_mrart(_mrart())
    assert set(cell.structure) == {"Hippocampus"}
    assert sorted(cell.change_pct) == [-3.0, 1.0, 2.0]  # score-2 scan (50%) left out


def test_ds_selects_nod_off_wore_done_only():
    long = pd.DataFrame({"sub": ["01"] * 5, "structure": ["Amygdala"] * 5,
                         "condition": ["nod", "nod", "shake", "nod", "nod"], "pmc": ["off", "on", "off", "off", "off"],
                         "rec": ["wore", "wore", "wore", "wre", "wore"], "status": ["DONE"] * 4 + ["FAILED"],
                         "change_pct": [-10.0, 1.0, 2.0, 3.0, np.nan]})
    assert mp.select_ds(long).change_pct.tolist() == [-10.0]


def test_profile_statistics_match_paper_definitions():
    cell = pd.DataFrame({"sub": list("abcd"), "structure": ["Hippocampus"] * 4, "change_pct": [1.0, -3.0, 2.0, 4.0]})
    p = mp.profile(cell).loc["Hippocampus"]
    assert p.sd_pct == pytest.approx(np.std([1, -3, 2, 4], ddof=1))
    assert p.median_abs_pct == pytest.approx(2.5)
    assert p.mean_pct == pytest.approx(1.0)


def test_rank_correlation_intervals_and_partial():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert mp.spearman(a, a ** 2) == pytest.approx(1.0)
    lo, hi = mp.fisher_ci(0.5, 13)
    assert -1 < lo < 0.5 < hi < 1
    with pytest.raises(ValueError):
        mp.fisher_ci(0.5, 3)
    rng = np.random.default_rng(0)
    assert mp.perm_p(a, a, 2000, rng) < 0.01
    # a profile fully explained by the covariate gives NaN, not a spurious 1
    z = np.array([3.0, 1.0, 4.0, 1.5, 5.0, 9.0])
    assert np.isnan(mp.partial_spearman(z, z * 2 + 1, z))
    # two profiles that share only the covariate: high raw rho, much lower partial rho
    z8 = np.arange(1.0, 9.0)
    x, y = np.array([2, 1, 3, 4, 6, 5, 7, 8.0]), np.array([1, 2, 4, 3, 5, 6, 8, 7.0])
    assert mp.spearman(x, y) > 0.9 and mp.partial_spearman(x, y, z8) < mp.spearman(x, y) - 0.5


def test_bootstrap_over_people_reproduces_identical_profiles():
    rng = np.random.default_rng(1)
    rows = []
    for s, scale in zip(["A", "B", "C", "D", "E"], [1, 2, 4, 8, 16]):
        for p in range(30):
            rows.append({"sub": f"p{p}", "structure": s, "change_pct": rng.normal(0, scale)})
    cell = pd.DataFrame(rows)
    boot = mp.bootstrap(cell, cell.copy(), list("ABCDE"), 50, rng)
    assert boot.sd_pct.min() > 0.5  # widely separated SDs keep their order under resampling


def test_cli_requires_explicit_inputs(tmp_path):
    r = subprocess.run([sys.executable, "-I", str(P1 / "motion_profile.py"), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "required" in r.stderr
    with pytest.raises(SystemExit, match="missing input"):
        mp.need(tmp_path / "nope.tsv")
