import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import budget_fig3_correlation as f3  # noqa: E402


def test_quadrature_and_interval_rule():
    assert f3.quadrature(9.0, 16.0) == 5.0
    assert f3.inside(3.0, 1.0, 2.0) == "above"
    assert f3.inside(0.5, 1.0, 2.0) == "below"
    assert f3.inside(1.5, 1.0, 2.0) == "inside"


def test_resample_people_keeps_every_scan_of_a_drawn_person():
    d = pd.DataFrame({"person": ["a", "a", "b", "b"], "x": [1, 2, 3, 4]})
    r = f3.resample_people(d, np.random.default_rng(0))
    assert len(r) == 4
    assert r.groupby("person").size().tolist() == [2, 2]
