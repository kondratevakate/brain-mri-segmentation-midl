"""Unit tests for the explore-6 literature features in analysis/explore_unified/image_features_v2.py.

Synthetic data only; no scans are read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "explore_unified"))
ifv2 = pytest.importorskip("image_features_v2")


def test_haar_hhh_sigma_recovers_gaussian_sigma():
    rng = np.random.default_rng(0)
    img = 100.0 + rng.normal(0, 7.0, (64, 64, 64))
    obj = np.ones(img.shape, bool)
    assert ifv2.haar_hhh_sigma(img, obj) == pytest.approx(7.0, rel=0.03)


def test_sidecar_lit_never_stores_raw_serial(tmp_path):
    serial = "SERIAL-12345"
    p = tmp_path / "scan.json"
    p.write_text(json.dumps({"Manufacturer": "Siemens", "DeviceSerialNumber": serial,
                             "SeriesDescription": "t1_mp2rage_UNI_Images"}), encoding="utf-8")
    out = ifv2.sidecar_lit(str(p))
    assert out["is_mp2rage"] == 1
    assert len(out["sc_device_id"]) == 12
    assert serial not in json.dumps(out) and "12345" not in out["sc_device_id"]


def test_sidecar_lit_plain_mprage_and_missing_sidecar():
    assert ifv2.sidecar_lit("")["is_mp2rage"] != 1
    assert ifv2.sidecar_lit(float("nan"))["sc_device_id"] == ""
