"""Synthetic checks for analysis/budget_covariance.py (no real data)."""
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import budget_covariance as bc  # noqa: E402


def _simulate(sd_person, sd_scanner, sd_ps, sd_rep, n_people=24, n_scanners=6, n_rep=2, seed=1):
    rng = np.random.default_rng(seed)
    up = rng.normal(0, sd_person, n_people)
    us = rng.normal(0, sd_scanner, n_scanners)
    rows = []
    for p in range(n_people):
        for s in range(n_scanners):
            ups = rng.normal(0, sd_ps)
            for _ in range(n_rep):
                y = 300 + up[p] + us[s] + ups + rng.normal(0, sd_rep)
                rows.append({"person": f"p{p}", "group": f"s{s}", "hippocampus": np.exp(y / 100)})
    return pd.DataFrame(rows)


def test_reml_recovers_components():
    d = _simulate(5.0, 2.0, 1.0, 0.8)
    comp, _ = bc.fit_vc(d, "hippocampus", True)
    sd = {k: np.sqrt(v) for k, v in comp.items()}
    # 24 people and 6 scanners: these two are estimated from few levels, so only a loose range
    assert 2.5 < sd["person"] < 7.5
    assert 0.8 < sd["scanner"] < 4.0
    assert abs(sd["ps"] - 1.0) < 0.3
    assert abs(sd["residual"] - 0.8) < 0.15


def test_reml_finds_no_interaction_when_absent():
    d = _simulate(5.0, 2.0, 0.0, 0.8, seed=3)
    comp, ll_full = bc.fit_vc(d, "hippocampus", True)
    _, ll_red = bc.fit_vc(d, "hippocampus", False)
    assert np.sqrt(comp["ps"]) < 0.3
    assert 2 * (ll_full - ll_red) < 3.84


def test_split_scanner_offsets_adds_up():
    off = pd.DataFrame({"person": ["a", "a", "b", "b"], "group": ["x", "y", "x", "y"],
                        **{s: [1.0, -1.0, 3.0, -3.0] for s in bc.STRUCTURES}})
    parts = bc.split_scanner_offsets(off, "t")
    means = parts["t: scanner means"].set_index("group")
    resid = parts["t: person x scanner residual"]
    assert means.loc["x", "hippocampus"] == 2.0
    recon = resid["hippocampus"] + resid["group"].map(means["hippocampus"])
    assert np.allclose(recon, off["hippocampus"])


def test_one_person_sets_drops_and_reports_failed_segmentation(capsys):
    """MyConnectome ses-001 had hippocampus 0 and entered the correlations as a -100% offset."""
    rows = [{"dataset": ds, "session": f"ses-{k}", "scanner": "Skyra",
             **{s: 10.0 + k for s in bc.STRUCTURES}} for ds in ("SIMON", "MyConnectome") for k in range(1, 5)]
    scans = pd.DataFrame(rows)
    bad = (scans["dataset"] == "MyConnectome") & (scans["session"] == "ses-1")
    scans.loc[bad, "hippocampus"] = 0.0
    scans.loc[(scans["dataset"] == "SIMON") & (scans["session"] == "ses-2"), "amygdala"] = np.nan

    sets = bc.one_person_sets(scans)

    assert list(sets["MyConnectome, Skyra sessions"]["session"]) == ["ses-2", "ses-3", "ses-4"]
    assert "ses-2" not in set(sets["SIMON within scanner model"]["session"])
    out = capsys.readouterr().out
    assert "dropped 2 failed" in out
    assert "MyConnectome ses-1" in out and "SIMON ses-2" in out


def test_rq4_title_uses_session_count_and_short_lines():
    title = bc.rq4_title(19)
    assert "19 sessions" in title
    assert max(len(line) for line in title.split("\n")) < 160
