"""RQ5 criterion on synthetic numbers (no THP data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "thp_rq5"))
import thp_person_by_scanner as thp  # noqa: E402


def components() -> pd.DataFrame:
    rows = []
    for name, scanner in (("all 8 scanners", 3.0), ("without GE MR750", 1.0)):
        for comp, sd in (("person", 7.0), ("scanner", scanner), ("ps", 9.0), ("residual", 4.0)):
            rows.append({"set": name, "structure": "hippocampus", "component": comp, "sd_pct": sd})
    return pd.DataFrame(rows)


def test_prediction_adds_scanner_and_residual_only():
    assert thp.predicted_sd(components(), "all 8 scanners", "hippocampus") == pytest.approx(5.0)


def test_missing_component_raises():
    with pytest.raises(KeyError):
        thp.predicted_sd(components(), "all 8 scanners", "amygdala")


def test_observed_excludes_person_and_clips_negative():
    assert thp.observed_sd({"person": 100.0, "scanner": 9.0, "ps": -1.0, "residual": 16.0}) == pytest.approx(5.0)


def test_verdict_direction():
    rows = thp.verdict_rows("hippocampus", 5.0, np.linspace(4.5, 5.5, 101), components())
    by_set = {r["prediction_set"]: r["result"] for r in rows}
    assert by_set == {"all 8 scanners": "inside", "without GE MR750": "observed above prediction"}
