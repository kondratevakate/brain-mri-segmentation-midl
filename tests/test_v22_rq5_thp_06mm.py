"""THP 0.6 mm: protocol contrast and scan-set variants on synthetic volumes (no THP data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v22_limitations"))
import rq5_thp_06mm as m  # noqa: E402


def _vol(person, group, factor, scan):
    return dict(scan=scan, person=person, group=group, session=group + "1", run="01",
                **{s: 100.0 * factor for s in m.STRUCTURES})


def test_contrast_and_variants():
    primary = pd.DataFrame([_vol("P1", "DART", 1.0, "a"), _vol("P1", "CCF", 1.0, "b"), _vol("P2", "DART", 1.0, "c")])
    fine = pd.DataFrame([_vol("P1", "DART", 1.02, "f1"), _vol("P1", "DART", 1.02, "f2")])
    per, summ = m.protocol_contrast(primary, fine)
    assert per.loc[per.structure == "hippocampus", "offset_pct"].iloc[0] == pytest.approx(100 * np.log(1.02))
    assert summ["fine_repeat_sd_pct"].iloc[0] == pytest.approx(0.0)
    add = m.variant_data(primary, fine, "add_as_site")
    assert len(add) == 5 and (add.group == m.FINE_GROUP).sum() == 2
    rep = m.variant_data(primary, fine, "replace_dart")
    assert len(rep) == 4 and set(rep.loc[rep.person == "P1", "scan"]) == {"b", "f1", "f2"}
    assert list(rep.person.unique()) == ["P1", "P2"]
