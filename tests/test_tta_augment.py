import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import tta_augment as ta  # noqa: E402


def blob(shape=(24, 28, 20)):
    d = np.zeros(shape, np.float32)
    d[6:16, 8:20, 5:15] = 100.0
    d[6:9, 8:12, 5:8] = 200.0  # asymmetric marker
    return d


def test_identity_transform_keeps_image():
    d, a = blob(), np.diag([1.0, 1.0, 1.0, 1.0])
    t = ta.world_transform(np.eye(3), np.zeros(3), False, np.array([10.0, 12.0, 9.0]))
    assert np.allclose(ta.resample(d, a, t), d)


def test_integer_shift_moves_content_by_voxels():
    d, a = blob(), np.diag([2.0, 2.0, 2.0, 1.0])
    t = ta.world_transform(np.eye(3), np.array([4.0, 0.0, 0.0]), False, np.zeros(3))
    out = ta.resample(d, a, t)
    assert np.allclose(out[8:18, 8:20, 5:15], d[6:16, 8:20, 5:15])


def test_flip_mirrors_about_centre_and_keeps_volume():
    d, a = blob(), np.eye(4)
    c = np.array([11.5, 13.5, 9.5])
    out = ta.resample(d, a, ta.world_transform(np.eye(3), np.zeros(3), True, c))
    assert np.allclose(out, d[::-1])
    assert np.isclose((out > 50).sum(), (d > 50).sum())


def test_rotation_is_orthonormal():
    r = ta.rotation(4.0, -3.0, 5.0)
    assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)


def test_bias_field_bounded_by_amplitude_inside_head():
    d = blob()
    head = d > 0
    f = ta.bias_field(d.shape, np.eye(4), head, np.random.default_rng(0).normal(size=9), 0.1)
    assert np.abs(f[head] - 1).max() <= 0.1 + 1e-9 and np.isclose(np.abs(f[head] - 1).max(), 0.1)


def test_control_copy_is_shift_only_and_draws_stay_in_range(tmp_path):
    img = nib.Nifti1Image(blob(), np.eye(4))
    nib.save(img, tmp_path / "in.nii.gz")
    ta.main(str(tmp_path / "in.nii.gz"), str(tmp_path / "out"), "c1", "7", "4")
    p = pd.read_csv(tmp_path / "out" / "c1_params.tsv", sep="\t")
    assert list(p["copy"]) == ["t00", "t01", "t02", "t03"]
    c = p.iloc[0]
    assert c.tx == ta.CONTROL_SHIFT_MM and c.rx == c.ry == c.rz == 0 and c.noise_frac == 0 and c.bias_amp == 0
    r = p.iloc[1:]
    assert (r[["rx", "ry", "rz"]].abs() <= ta.ROT_DEG).all().all()
    assert (r[["tx", "ty", "tz"]].abs() <= ta.SHIFT_MM).all().all()
    assert r.noise_frac.between(*ta.NOISE_RANGE).all() and r.bias_amp.between(0, ta.BIAS_MAX).all()
    out = nib.load(tmp_path / "out" / "c1_t01.nii.gz")
    assert out.shape == img.shape and np.allclose(out.affine, img.affine)
    assert (np.asarray(out.dataobj) >= 0).all()


def test_same_seed_same_copies_and_refuses_overwrite(tmp_path):
    nib.save(nib.Nifti1Image(blob(), np.eye(4)), tmp_path / "in.nii.gz")
    for o in ("a", "b"):
        ta.main(str(tmp_path / "in.nii.gz"), str(tmp_path / o), "c1", "7", "3")
    a = np.asarray(nib.load(tmp_path / "a" / "c1_t02.nii.gz").dataobj)
    b = np.asarray(nib.load(tmp_path / "b" / "c1_t02.nii.gz").dataobj)
    assert np.array_equal(a, b)
    with pytest.raises(SystemExit):
        ta.main(str(tmp_path / "in.nii.gz"), str(tmp_path / "a"), "c1", "7", "3")
