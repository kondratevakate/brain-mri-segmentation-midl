import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v22_limitations"))
import rq4_tta_qc as q  # noqa: E402


def test_voxel_ml_and_dice():
    assert q.voxel_ml(np.diag([1.0, 1.0, 1.2, 1.0])) == pytest.approx(0.0012)
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    assert q.dice(a, b) == pytest.approx(0.5)


def test_summary_excludes_control_and_needs_two_copies():
    v = pd.DataFrame({"model": ["m"] * 4, "copy": ["t00", "t01", "t02", "t03"],
                      "hippo_ml": [99.0, 4.0, 5.0, 6.0], "dice_vs_t00": [1.0, 0.9, 0.8, 0.85]})
    s = q.tta_summary(v).iloc[0]
    assert s.n_aug == 3 and s.mean_ml == pytest.approx(5.0) and s.sd_ml == pytest.approx(1.0)
    assert s.cv_pct == pytest.approx(20.0) and s.t00_ml == 99.0 and s.min_dice_vs_t00 == 0.8
    with pytest.raises(ValueError):
        q.tta_summary(v.iloc[:2])
