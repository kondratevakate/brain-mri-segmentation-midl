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


def test_unring_energy_float32_matches_float64_path():
    """unring_energy feeds dipy float32; the result must match a float64 run on the same slab."""
    from dipy.denoise.gibbs import gibbs_removal
    rng = np.random.default_rng(1)
    img = np.zeros((48, 48, 12))
    img[12:36, 12:36, :] = 100.0  # sharp box edge rings after any band limit
    img += rng.normal(0, 2.0, img.shape)
    brain = np.zeros(img.shape, bool)
    brain[14:34, 14:34, :] = True
    e32 = ifv2.unring_energy(img, brain)
    zz = np.nonzero(brain.any(axis=(0, 1)))[0]
    z0 = max(0, int(zz[len(zz) // 2]) - ifv2.UNRING_SLICES // 2)
    sub = img[:, :, z0:z0 + ifv2.UNRING_SLICES]
    b = brain[:, :, z0:z0 + ifv2.UNRING_SLICES]
    u = gibbs_removal(sub.copy(), slice_axis=2, num_processes=1)
    e64 = np.sum((sub[b] - u[b]) ** 2) / np.sum((sub[b] - sub[b].mean()) ** 2)
    assert e32 == pytest.approx(e64, rel=1e-3)
