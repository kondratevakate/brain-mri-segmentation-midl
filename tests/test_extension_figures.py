"""The two extension figures must stay readable: independent skull axis, shared y limits per row."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import contrast_offset_multi as com  # noqa: E402
import mrart_bone_summary as mbs  # noqa: E402


def test_mrart_skull_axis_has_its_own_range():
    n = 30
    rng = np.random.default_rng(0)
    d = pd.DataFrame({c: rng.normal(0, 20, n) for c in mbs.MEASURES})
    d["skull_cap_scale_volume_pct"] = rng.uniform(-1, 1, n)
    d["radiologist_score"] = rng.integers(1, 4, n)
    d["visibly_broken"] = False
    d["sid"] = [f"sub-{i}_acq-headmotion1" for i in range(n)]
    ax = mbs.make_figure(d).axes[1]
    assert ax.get_xlim()[1] < 1.2 and ax.get_ylim()[1] > 20


def test_onharmony_rows_share_limits_and_legend_is_outside():
    codes = list(com.SCANNERS)
    rng = np.random.default_rng(0)
    s = pd.DataFrame({"person": ["p01", "p02"] * 8, "group": codes * 2,
                      "hippocampus_ml": rng.uniform(8, 9, 16), "thalamus_ml": rng.uniform(14, 15, 16),
                      **{p: rng.uniform(0.5, 0.8, 16) for p in com.PANELS}})
    fig = com.make_figure(s)
    assert len(fig.axes) == 6 and len(fig.legends) == 1
    assert len({a.get_ylim() for a in fig.axes[:3]}) == 1
