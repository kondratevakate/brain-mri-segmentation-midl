"""MR750 offset test: per-person offset, leave-one-scanner-out drop and sign-flip p on synthetic volumes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v22_limitations"))
import mr750_offset_test as m  # noqa: E402


def test_offset_and_placebo_single_out_the_shifted_scanner():
    rows = []
    for i in range(6):
        for k in ("A", "B", "C", "D"):
            f = 0.9 if k == "D" else 1.0 + 0.001 * i * (k == "B")
            rows.append({"person": f"p{i}", "group": k, **{f"{s}_ml": 3.0 * f for s in m.STRUCTURES}})
    d = pd.DataFrame(rows)
    x = m.offsets(d, "hippocampus", "D")
    assert x.mean() == pytest.approx(100 * np.log(0.9), abs=0.1)
    r = m.scanner_rows(d, "hippocampus").set_index("scanner")
    assert r.loc["D", "rank_sd_drop"] == 1 and r.loc["D", "rank_abs_offset"] == 1
    assert m.sign_flip_p(np.array([-1.0] * 6)) == pytest.approx(2 / 64)
