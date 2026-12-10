"""RQ5 SRPBS sensitivity: prediction formula and verdict rule on synthetic numbers."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v22_limitations"))
import rq5_srpbs_sensitivity as m  # noqa: E402


def test_prediction_is_srpbs_site_sd_plus_onh_residual_in_quadrature():
    comp = pd.DataFrame([{"set": "all 8 scanners", "structure": s, "component": c, "sd_pct": v}
                         for s in m.STRUCTURES for c, v in (("scanner", 9.0), ("residual", 4.0))])
    pred = m.predictions({s: 3.0 for s in m.STRUCTURES}, comp, "all 8 scanners")
    assert pred["hippocampus"]["pred_srpbs"] == pytest.approx(5.0)
    assert m.where(2.41, 1.05, 2.34) == "observed below prediction"
    with pytest.raises(SystemExit):
        m.srpbs_site_sd(pd.DataFrame({"structure": ["hippocampus"] * 2, "offset_sd_raw": [2.0, 2.1]}))
