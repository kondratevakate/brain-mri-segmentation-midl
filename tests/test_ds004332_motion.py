"""analysis/v20/ds004332_motion.py: MR-ART change definition, missing-is-never-zero, variants, input checks."""
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

V20 = Path(__file__).resolve().parents[1] / "analysis" / "v20"
sys.path.insert(0, str(V20))
import ds004332_motion as dm  # noqa: E402

OUT = Path("C:/Projects/data/projects/brain-mri-segmentation-midl/ds004332_motion_v1_20261210")


def test_change_matches_mrart_simple_percent_and_log_is_nan_for_zero():
    assert dm.change_pct(90.0, 100.0) == pytest.approx(-10.0)
    assert dm.change_pct(0.0, 100.0) == pytest.approx(-100.0)  # a collapsed segmentation as produced
    assert dm.change_log(100.0 * math.e ** 0.1, 100.0) == pytest.approx(10.0)
    assert math.isnan(dm.change_log(0.0, 100.0)) and math.isnan(dm.change_log(float("nan"), 100.0))


def test_variants_keep_failed_scan_missing_except_b():
    long = pd.DataFrame({"status": ["DONE", "FAILED", "DONE", "DONE"], "flagged": [False, False, True, False],
                         "screen_collapsed": [False, True, False, True]})
    assert dm.variant_mask(long, "a_all").tolist() == [True, False, True, True]
    assert dm.variant_mask(long, "b_failed_as_failure").tolist() == [True, True, True, True]
    assert dm.variant_mask(long, "c_without_flagged").tolist() == [True, False, False, True]
    assert dm.variant_mask(long, "d_without_screen").tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        dm.variant_mask(long, "unknown")


def test_missing_inputs_stop(tmp_path):
    with pytest.raises(SystemExit, match="missing input"):
        dm.need(tmp_path / "nope.csv", "file")
    r = subprocess.run([sys.executable, "-I", str(V20 / "ds004332_motion.py"), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "required" in r.stderr


@pytest.mark.skipif(not (OUT / "motion_by_cell.tsv").is_file(), reason="run output not on this machine")
def test_run_output_cells_and_failed_scan():
    d = pd.read_csv(OUT / "motion_by_cell.tsv", sep="\t")
    h = d[(d.structure == "Hippocampus")]
    assert len(h) == 4 * 8  # 4 variants x (2 motions x 2 PMC x 2 rec)
    assert set(h.n_scans_in_cell) == {22}
    cell = h[(h.condition == "shake") & (h.pmc == "off") & (h.rec == "wore")].set_index("variant")
    assert cell.loc["a_all", "n_used"] == 21 and cell.loc["a_all", "n_missing"] == 1
    assert cell.loc["b_failed_as_failure", "n_used"] == 22
