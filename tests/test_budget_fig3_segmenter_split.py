import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import budget_fig3_segmenter_split as sp  # noqa: E402


def _vol(tool_site_effect: float, offset: float) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    people, sites = [f"p{i}" for i in range(8)], [f"s{j}" for j in range(6)]
    site_eff = dict(zip(sites, rng.normal(0, 0.04, len(sites))))
    tool_eff = dict(zip(sites, rng.normal(0, tool_site_effect, len(sites))))
    rows = []
    for p in people:
        base = rng.normal(0, 0.1)
        for s in sites:
            noise = rng.normal(0, 0.005)
            for tool, sign in [("fastsurfer", 1), ("fs8", -1)]:
                lv = base + site_eff[s] + noise + rng.normal(0, 0.003) + sign * tool_eff[s] + (offset if tool == "fs8" else 0)
                rows.append({"person": p, "group": s, "tool": tool, **{st: 10 * np.exp(lv) for st in sp.S}})
    return pd.DataFrame(rows)


def test_constant_offset_is_bias_not_tool_variance():
    out = sp.split_two_tools(_vol(0.0, np.log(1.2)))
    assert np.allclose(out["offset_fs8_vs_fastsurfer_pct"], 20.0, atol=0.2)
    assert (out["site_var_tool"] < 0.05).all()
    assert (out["site_var_common"] > 1.0).all()


def test_site_by_tool_interaction_lands_in_tool_part():
    out = sp.split_two_tools(_vol(0.03, 0.0))
    assert (out["site_var_tool"] > 1.0).all()
    # the two parts add up to the mean single-tool site variance (approximately: separate REML fits)
    mean_single = (out["site_var_fastsurfer"] + out["site_var_fs8"]) / 2
    assert np.allclose(out["site_var_common"] + out["site_var_tool"], mean_single, rtol=0.05)


def test_label_recipe_counts_dkt_parcels_as_cortex_and_cc_as_wm():
    lab = np.array([3, 1028, 2035, 251, 77, 2, 4, 5, 17, 18, 10, 24])
    m = sp.merged(lab)
    code = {v: k for k, v in sp.CODE.items()}
    assert [code.get(int(x), "none") for x in m] == [
        "cortex", "cortex", "cortex", "white_matter", "white_matter", "white_matter",
        "lateral_ventricles", "lateral_ventricles", "hippocampus", "amygdala", "thalamus", "none"]


def test_degenerate_fit_raises():
    import pytest
    v = _vol(0.03, 0.0)
    v.loc[v["tool"] == "fs8", sp.S] = v.loc[v["tool"] == "fastsurfer", sp.S].to_numpy() * 0.9  # zero tool residual
    with pytest.raises(ValueError, match="degenerate"):
        sp.split_two_tools(v)


def test_coronal_view_puts_superior_on_top():
    lia = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    v = np.zeros((4, 4, 4))
    ijk = np.indices(v.shape).reshape(3, -1)
    z = (lia[2, :3] @ ijk).reshape(v.shape)  # world superior coordinate of every voxel
    out = sp.coronal_view(z, lia, 1)
    assert (out[0] > out[-1]).all()
