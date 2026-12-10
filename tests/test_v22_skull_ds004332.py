"""ds004332 skull cell: pair selection, QC flags and the cell SD on synthetic rows (no ds004332 data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v22_limitations"))
import skull_ds004332 as m  # noqa: E402


def _long(n):
    rows = []
    for i in range(1, n + 1):
        s = f"{i:02d}"
        for cond, pmc, rec, run in (("nod", "off", "wore", "02"), ("nod", "on", "wore", "02"), ("shake", "off", "wore", "03")):
            for st in ("Hippocampus", "Amygdala"):
                rows.append(dict(sub=s, sid=f"sub-{s}_acq-mpragepmc{pmc}_rec-{rec}_run-{run}", condition=cond, pmc=pmc,
                                 rec=rec, status="DONE", structure=st,
                                 still_sid=f"sub-{s}_acq-mpragepmc{pmc}_rec-wore_run-01"))
    return pd.DataFrame(rows)


def test_pairs_select_only_the_cell():
    p = m.make_pairs(_long(3), n_people=3)
    assert list(p["motion_sid"]) == [f"sub-0{i}_acq-mpragepmcoff_rec-wore_run-02" for i in (1, 2, 3)]
    assert all(p["still_sid"].str.endswith("pmcoff_rec-wore_run-01"))
    with pytest.raises(SystemExit):
        m.make_pairs(_long(3), n_people=22)


def test_flags_and_sd():
    scale = np.array([1.0, 1.001, 0.999, 1.02])
    skull = 100 * (scale ** 3 - 1)
    brain = np.array([0.0, 0.5, -0.3, -1.0])  # last: skull +6.1 vs brain -1.0 -> mismatch
    rng = np.array([0.0001, 0.003, 0.0002, 0.0001])  # second: unstable
    f = pd.DataFrame(dict(key=list("abcd"), skull_cap_scale=scale, skull_cap_scale_volume_pct=skull,
                          brain_labels_pct=brain, scale_range_3_seeds=rng,
                          unstable=["False", "True", "False", "False"],
                          skull_brain_mismatch=["False", "False", "False", "True"]))
    g = m.flag(f)
    assert list(g["flagged"]) == [False, True, False, True]
    s = m.cell_sd(g)
    assert s["sd_pct"] == pytest.approx(np.std(skull, ddof=1))
    assert s["n"] == 4 and s["n_flagged"] == 2 and s["n_unflagged"] == 2
    assert s["sd_pct_unflagged"] == pytest.approx(np.std(skull[[0, 2]], ddof=1))
    bad = f.assign(skull_brain_mismatch="False")
    with pytest.raises(SystemExit):
        m.flag(bad)
