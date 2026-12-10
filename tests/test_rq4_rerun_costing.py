"""Arithmetic checks for analysis/v23_rq4/rq4_rerun_costing.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v23_rq4"))

import rq4_rerun_costing as rc  # noqa: E402


def test_longitudinal_counts_one_base_per_person():
    assert rc.core_hours(10, 2, ["fs74_long"]) == pytest.approx(2 * 11.4 + 10 * 3.8)


def test_wall_time_never_below_the_fs74_chain():
    t = rc.table(vcpus=1000, usd_core_h=0.01, usd_gib_h=0.001, gib_per_vcpu=4, usd_disk_h=0, hours_left=24)
    row = t[t.option.str.startswith("SRPBS: all missing")].iloc[0]
    assert row.gcp_wall_h >= 7.2 + 5.7 + 3.8
