"""Test-time augmentation (TTA) copies of one T1w image, for single-segmenter stability (extra layer to RQ4).

Usage (all arguments required):
  python -I tta_augment.py <input.nii.gz> <out_dir> <case_id> <seed> <n_copies>

Augmentation set (PROPOSED prereg addendum, 2026-12-08; fixed here before any run):
  copy 00: control, 0.3 mm shift along x only (the same interpolation as the other copies, like the old r0);
  copies 01..n-1, each drawn independently with numpy default_rng(seed + crc32(case_id)):
    rotation       about the image centre, each axis U(-5, +5) deg;
    translation    each axis U(-2, +2) mm;
    left-right     mirror in world x with probability 0.5 (volumes are summed left + right);
    bias field     multiplicative, 1 + a * p(x) with p a random 2nd-order polynomial in normalised world
                   coordinates scaled to max |p| = 1 inside the head, a ~ U(0, 0.10);
    noise          Rician: |x + n1 + i n2|, n ~ N(0, sigma), sigma = U(0.01, 0.03) x the 99th percentile of
                   the input's nonzero voxels.
  Resampling is linear on the input grid (same shape, same affine); intensities are kept >= 0.
Writes <out_dir>/<case_id>_tNN.nii.gz and <out_dir>/<case_id>_params.tsv. Refuses to overwrite.
"""
import sys
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

ROT_DEG, SHIFT_MM, P_FLIP, BIAS_MAX, NOISE_RANGE = 5.0, 2.0, 0.5, 0.10, (0.01, 0.03)
CONTROL_SHIFT_MM = 0.3


def rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """3x3 rotation, angles in degrees, applied x then y then z."""
    a, b, c = np.deg2rad([rx, ry, rz])
    rxm = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rym = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rzm = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rzm @ rym @ rxm


def world_transform(rot: np.ndarray, shift: np.ndarray, flip: bool, centre: np.ndarray) -> np.ndarray:
    """4x4 world-space map applied to the head: mirror x about the centre (optional), rotate about the
    centre, then translate."""
    f = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
    m = rot @ f
    t = np.eye(4)
    t[:3, :3] = m
    t[:3, 3] = centre - m @ centre + shift
    return t


def resample(data: np.ndarray, affine: np.ndarray, t_world: np.ndarray) -> np.ndarray:
    """Output voxel v shows world point T^-1(A v): pull-back on the same grid, linear interpolation."""
    vox = np.linalg.inv(affine) @ np.linalg.inv(t_world) @ affine
    return ndimage.affine_transform(data, vox[:3, :3], offset=vox[:3, 3], order=1, mode="constant", cval=0.0)


def bias_field(shape: tuple, affine: np.ndarray, head: np.ndarray, coef: np.ndarray, amp: float) -> np.ndarray:
    """1 + amp * p, p = 2nd-order polynomial (10 coefficients, constant excluded from the scaling) in world
    coordinates normalised to [-1, 1] over the head, scaled to max |p| = 1 inside the head."""
    ijk = np.indices(shape).reshape(3, -1)
    xyz = (affine[:3, :3] @ ijk + affine[:3, 3:4])
    lo, hi = xyz[:, head.ravel()].min(axis=1, keepdims=True), xyz[:, head.ravel()].max(axis=1, keepdims=True)
    u = 2 * (xyz - lo) / np.maximum(hi - lo, 1e-6) - 1
    x, y, z = u
    terms = np.stack([x, y, z, x * x, y * y, z * z, x * y, x * z, y * z])
    p = (coef[:, None] * terms).sum(axis=0)
    p -= p[head.ravel()].mean()
    p /= max(np.abs(p[head.ravel()]).max(), 1e-12)
    return (1.0 + amp * p).reshape(shape)


def draw(rng: np.random.Generator) -> dict:
    return {"rx": rng.uniform(-ROT_DEG, ROT_DEG), "ry": rng.uniform(-ROT_DEG, ROT_DEG),
            "rz": rng.uniform(-ROT_DEG, ROT_DEG), "tx": rng.uniform(-SHIFT_MM, SHIFT_MM),
            "ty": rng.uniform(-SHIFT_MM, SHIFT_MM), "tz": rng.uniform(-SHIFT_MM, SHIFT_MM),
            "flip": bool(rng.random() < P_FLIP), "bias_amp": rng.uniform(0, BIAS_MAX),
            "bias_coef": rng.normal(0, 1, 9), "noise_frac": rng.uniform(*NOISE_RANGE)}


def augment(data: np.ndarray, affine: np.ndarray, prm: dict, rng: np.random.Generator) -> np.ndarray:
    head = data > 0.05 * np.percentile(data[data > 0], 99)
    centre = (affine @ np.r_[np.array(ndimage.center_of_mass(head)), 1.0])[:3]
    t = world_transform(rotation(prm["rx"], prm["ry"], prm["rz"]), np.array([prm["tx"], prm["ty"], prm["tz"]]),
                        prm["flip"], centre)
    out = resample(data, affine, t)
    if prm["bias_amp"] > 0:
        out = out * bias_field(out.shape, affine, resample(head.astype(np.float32), affine, t) > 0.5,
                               prm["bias_coef"], prm["bias_amp"])
    if prm["noise_frac"] > 0:
        sigma = prm["noise_frac"] * np.percentile(data[data > 0], 99)
        out = np.sqrt((out + rng.normal(0, sigma, out.shape)) ** 2 + rng.normal(0, sigma, out.shape) ** 2)
    return np.clip(out, 0, None).astype(np.float32)


def main(inp: str, out: str, case_id: str, seed: str, n_copies: str) -> None:
    out_dir, n = Path(out), int(n_copies)
    if n < 2:
        raise SystemExit("n_copies must be >= 2 (control + at least one augmented copy)")
    params_path = out_dir / f"{case_id}_params.tsv"
    if params_path.exists() or any(out_dir.glob(f"{case_id}_t*.nii.gz")):
        raise SystemExit(f"refusing to overwrite outputs for {case_id} in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    img = nib.load(inp)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim != 3 or not (data > 0).any():
        raise ValueError(f"{inp}: expected a non-empty 3-D image, got shape {data.shape}")
    rng = np.random.default_rng(int(seed) + zlib.crc32(case_id.encode()))
    rows = []
    for k in range(n):
        if k == 0:
            prm = {"rx": 0.0, "ry": 0.0, "rz": 0.0, "tx": CONTROL_SHIFT_MM, "ty": 0.0, "tz": 0.0, "flip": False,
                   "bias_amp": 0.0, "bias_coef": np.zeros(9), "noise_frac": 0.0}
        else:
            prm = draw(rng)
        a = augment(data, img.affine, prm, rng)
        hdr = img.header.copy()
        hdr.set_data_dtype(np.float32)
        name = f"{case_id}_t{k:02d}.nii.gz"
        nib.save(nib.Nifti1Image(a, img.affine, hdr), out_dir / name)
        rows.append({"copy": f"t{k:02d}", "file": name, **{x: prm[x] for x in prm if x != "bias_coef"},
                     "bias_coef": ",".join(f"{c:.4f}" for c in prm["bias_coef"])})
        print(f"[{k + 1}/{n}] {name}", flush=True)
    pd.DataFrame(rows).to_csv(params_path, sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(*sys.argv[1:])
