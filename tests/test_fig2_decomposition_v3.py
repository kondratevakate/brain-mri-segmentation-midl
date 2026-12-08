import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import fig2_decomposition_v3 as f3  # noqa: E402


def simulate(n, k, sd_shared, sd_mxs, rng):
    return (rng.normal(0, sd_shared, n)[:, None] + rng.normal(0, 5, k)[None, :]
            + rng.normal(0, sd_mxs, (n, k)))


def test_recovers_known_components_on_large_simulation():
    rng = np.random.default_rng(1)
    shared, mxs, _ = f3.decompose(simulate(4000, 8, 2.0, 1.0, rng))
    assert abs(shared - 2.0) < 0.1 and abs(mxs - 1.0) < 0.03


def test_pure_shared_change_has_no_method_part():
    y = np.arange(5.0)[:, None] + np.array([0.0, 10.0, -3.0])[None, :]
    shared, mxs, raw = f3.decompose(y)
    assert np.isclose(mxs, 0.0) and np.isclose(shared, raw) and np.isclose(shared, np.std(np.arange(5.0), ddof=1))


def test_pure_method_noise_truncates_shared_at_zero():
    y = np.array([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]])
    shared, mxs, _ = f3.decompose(y)
    assert shared == 0.0 and mxs > 0


def test_missing_volume_rejected():
    y = np.ones((4, 3))
    y[1, 2] = np.nan
    with pytest.raises(ValueError):
        f3.decompose(y)


def test_block_drops_incomplete_session_or_method():
    ps = pd.DataFrame({"session": ["a", "b", "c", "a", "b"], "method": ["m1"] * 3 + ["m2"] * 2,
                       "ml": [1.0, 2.0, 3.0, 1.0, 2.0]})
    assert list(f3.block(ps, ["m1", "m2"], True).index) == ["a", "b"]
    assert list(f3.block(ps, ["m1", "m2"], False).columns) == ["m1"]


def test_example_mean_is_the_shared_row_mean():
    ps = pd.DataFrame({"structure": "x", "session": ["a", "b", "c"] * 2, "method": ["m1"] * 3 + ["m2"] * 3,
                       "ml": [100.0, 110.0, 120.0, 200.0, 200.0, 200.0]})
    pv = pd.DataFrame({"structure": ["x", "x"], "method": ["m1", "m2"], "in_reference": [True, True]})
    ex = f3.example_table(ps, pv, "x")
    assert np.allclose(ex[["m1", "m2"]].mean(axis=0), 0.0)
    assert np.allclose(ex["all_methods_mean"], ex[["m1", "m2"]].mean(axis=1))


def test_session_labels_require_every_session(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("session_id,run,acquisition_date,man_model_name\n1,1,2001-09-20,T5\n1,2,2001-09-20,T5\n",
                 encoding="utf-8")
    assert f3.session_labels(str(f), ["ses-001"]) == ["2001 T5"]
    with pytest.raises(ValueError):
        f3.session_labels(str(f), ["ses-001", "ses-009"])


def _vol(methods, sessions, copies, ml=lambda m, s, c: 10.0):
    return pd.DataFrame([{"method": m, "session": s, "image": c, "measure": "hippocampus", "ml": ml(m, s, c)}
                         for m in methods for s in sessions for c in copies])


def test_tta_deviations_centre_each_image_and_drop_methods_without_copies():
    vol = _vol(["a", "b"], ["s1", "s2"], f3.TTA_COPIES,
               ml=lambda m, s, c: 10.0 * (1 + 0.01 * f3.TTA_COPIES.index(c)))
    vol = pd.concat([vol, _vol(["fs74"], ["s1", "s2"], ["orig"])])
    t = f3.tta_deviations(vol, "hippocampus", ["a", "b", "fs74"], ["s1", "s2"])
    assert sorted(t.method.unique()) == ["a", "b"]
    assert np.allclose(t.groupby(["method", "session"]).dev.sum(), 0.0)
    assert len(t) == 2 * 2 * 4


def test_tta_deviations_drop_method_missing_a_copy_on_one_session():
    vol = _vol(["a", "b"], ["s1", "s2"], f3.TTA_COPIES)
    vol = vol[~((vol.method == "b") & (vol.session == "s2") & (vol.image == "r5"))]
    t = f3.tta_deviations(vol, "hippocampus", ["a", "b"], ["s1", "s2"])
    assert list(t.method.unique()) == ["a"]


def test_tta_deviations_reject_nonpositive_volume():
    vol = _vol(["a"], ["s1"], f3.TTA_COPIES)
    vol.loc[0, "ml"] = 0.0
    with pytest.raises(ValueError):
        f3.tta_deviations(vol, "hippocampus", ["a"], ["s1"])


def test_r0_must_match_panel_a_volumes():
    ps = pd.DataFrame({"structure": "hippocampus", "method": ["a"], "session": ["s1"], "ml": [10.0]})
    tta = pd.DataFrame({"method": ["a"], "session": ["s1"], "image": ["r0"], "ml": [10.0]})
    f3.check_r0_matches(ps, tta, "hippocampus")
    tta.loc[0, "ml"] = 10.5
    with pytest.raises(ValueError):
        f3.check_r0_matches(ps, tta, "hippocampus")


def test_box_stats():
    b = f3.box_stats(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    assert (b["min"], b["q1"], b["median"], b["q3"], b["max"], b["n"]) == (0.0, 1.0, 2.0, 3.0, 4.0, 5)
