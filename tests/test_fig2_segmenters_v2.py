import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import fig2_segmenters_extract_v2 as ex  # noqa: E402
import fig2_segmenters_v2 as f2  # noqa: E402


def test_ventral_dc_is_brain_not_ventricle():
    cols, vent, wm = ex.table_columns("tigerbx", ["case", "28_L_ventralDC", "4_L_lateral_ventricle",
                                                  "5_L_inf_lat_vent", "24_CSF", "2_L_cerebral_WM",
                                                  "7_L_cerebellum_WM"])
    assert "28_L_ventralDC" in cols and "28_L_ventralDC" not in vent
    assert set(vent) == {"4_L_lateral_ventricle", "5_L_inf_lat_vent", "24_CSF"}
    assert wm == ["2_L_cerebral_WM"]


def test_synthseg_cortical_parcels_not_counted_twice():
    cols, _, _ = ex.table_columns("synthseg", ["total intracranial", "left cerebral cortex", "ctx-lh-bankssts"])
    assert cols == ["left cerebral cortex"]


def test_mindsnap_corpus_callosum_added_to_white_matter():
    _, _, wm = ex.table_columns("brainchop_mindsnap", ["85_Left-Cerebral-White-Matter", "99_CC_Posterior",
                                                       "95_Left-Cerebellum-White-Matter"])
    assert wm == ["85_Left-Cerebral-White-Matter", "99_CC_Posterior"]


def test_name_measures_excludes_ventricles_csf_and_nonbrain():
    r = {"Left-Cerebral-White-Matter": 1000.0, "CC_Central": 100.0, "Left-Lateral-Ventricle": 500.0,
         "CSF": 300.0, "Skull": 900.0, "Left-VentralDC": 50.0}
    m = ex.name_measures(r)
    assert np.isclose(m["brain_tissue"], 1.15) and np.isclose(m["cerebral_wm"], 1.1)


def test_offsets_drawn_as_true_percent():
    assert np.isclose(f2.pct(100 * np.log(0.35)), -65.0)
    assert np.isclose(f2.pct(0.0), 0.0)
