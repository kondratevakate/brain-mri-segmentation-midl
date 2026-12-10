"""analysis/v20/registration_budget.py: the registration part and the no-silent-default input checks."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

V20 = Path(__file__).resolve().parents[1] / "analysis" / "v20"
sys.path.insert(0, str(V20))
import registration_budget as rb  # noqa: E402

DATA = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")


def test_registration_part_is_quadrature_difference_and_never_forced_to_zero():
    assert rb.reg_part(5.0, 3.0) == pytest.approx(4.0)
    assert rb.reg_part(1.0, 1.0) == 0.0
    assert math.isnan(rb.reg_part(0.7, 0.8))  # after > before: NaN, not 0


def test_missing_input_stops(tmp_path):
    with pytest.raises(SystemExit, match="missing input"):
        rb.need(tmp_path / "nope", "dir")
    r = subprocess.run([sys.executable, "-I", str(V20 / "registration_budget.py"), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "required" in r.stderr


@pytest.mark.skipif(not (DATA / "registration_budget_v1_20261210").is_dir(), reason="run output not on this machine")
def test_saved_run_matches_the_v2_thp_summary_and_flag_totals():
    import pandas as pd
    t = pd.read_csv(DATA / "registration_budget_v1_20261210" / "registration_budget.tsv", sep="\t").set_index("dataset")
    assert int(t["n_fits"].sum()) == 510 and int(t["n_flagged"].sum()) == 28
    assert t.loc["THP", "sd_after_pct"] == pytest.approx(rb.summary_scanner_sd(DATA / "skull_thp_v2_20261210"), abs=1e-3)


def test_onharmony_repair_replaces_the_v1_row_and_recomputes_flags():
    import pandas as pd
    oh = pd.DataFrame({"key": ["a_ses-R", "a_ses-X1"], "reference": ["a_ses-R", "a_ses-R"],
                       "skull_cap_scale": [1.0, 1.02], "scale_range_3_seeds": [0.0, 0.01], "unstable": ["False", "True"],
                       "skull_cap_scale_volume_pct": [np.nan, 6.12], "brain_labels_pct": [np.nan, 0.5],
                       "skull_cap": [1.0, 1.02 ** 3]})
    oh["is_ref"] = oh["key"] == oh["reference"]
    oh = rb._oh_flags(oh)
    rep = pd.DataFrame({"key": ["a_ses-X1"], "reference": ["a_ses-R"], "skull_cap_scale": [1.001],
                        "scale_range_3_seeds": [0.0003], "unstable": [False], "skull_cap_scale_volume_pct": [0.3],
                        "brain_labels_pct": [0.5]}).set_index("key")
    new = rb._oh_replace(oh, rep, ["a_ses-X1"]).set_index("key")
    assert new.loc["a_ses-X1", "skull_cap"] == pytest.approx(1.001 ** 3)
    assert new.loc["a_ses-X1", "y"] == pytest.approx(300 * np.log(1.001))
    assert not new.loc["a_ses-X1", "unstable"] and not new.loc["a_ses-X1", "mismatch"]
    rep.loc["a_ses-X1", "reference"] = "a_ses-OTHER"
    with pytest.raises(SystemExit, match="reference"):
        rb._oh_replace(oh, rep, ["a_ses-X1"])


def test_onharmony_repair_flags_must_be_given_together(tmp_path):
    d = str(tmp_path)
    args = ["--failures-dir", d, "--thp-v1", d, "--thp-v2", d, "--m4raw-full", d, "--m4raw-rerun", d,
            "--onharmony-all", __file__, "--srpbs", d, "--out", str(tmp_path / "o"),
            "--onharmony-repair", d, "--onharmony-repair-keys", "none"]
    r = subprocess.run([sys.executable, "-I", str(V20 / "registration_budget.py"), *args], capture_output=True, text=True)
    assert r.returncode != 0 and "both be 'none'" in r.stderr
