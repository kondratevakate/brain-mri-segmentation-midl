"""V0: known-scale calibration of head scale estimators that differ only in the tissue mask (SIMON reference).

The reference T1w is resampled with a known object size factor k (plus a fixed rotation and shift); nuisances
(blur, gamma, bias field, noise) are applied to the moving copy only. The fixed copy is interpolated too (0.3 mm
shift), so interpolation smoothing is not asymmetric. Registration and similarity fit are imported unchanged from
mri-face-avatar-benchmark/src/ageing_delta.py; every estimator does its own rigid start with its own mask.

Masks (from the saved gp_v5 tissue_ref.npz of the SIMON reference):
  A_cranium  ageing_delta.cranium_mask (head deeper than 12 mm, above eye level; the existing estimator)
  brain      deepbet brain mask
  B_bone     gp_v5 skull region (dark bone band with diploe, dilated 3 mm) outside the brain mask
  C_shell    head, 3-30 mm outside the brain mask, above the brain centre (bone + scalp; MR-ART session rule)

Usage (all arguments required):
    python -I bone_scale_v0_simon.py <avatar_src_dir> <tissue_ref_npz> <ref_mesh_dir> <out_dir> <threads> <cases: smoke|full>
Writes out_dir/v0.tsv (appended per fit) and out_dir/masks.npz. out_dir must not exist.
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

ROT_DEG, SHIFT_MM, FIXED_SHIFT_MM = 3.0, (2.0, -1.0, 1.5), (0.3, 0.3, 0.3)
SHELL_MM = (3.0, 30.0)
NUISANCES = ("none", "blur0.5", "blur1.0", "gamma0.7", "gamma1.4", "bias20", "noise3")


def nuisance(img, name):
    """Apply one nuisance to a SimpleITK float image; unknown names raise."""
    if name == "none":
        return img
    if name.startswith("blur"):
        return sitk.DiscreteGaussian(img, [float(name[4:]) ** 2] * 3, 32, 0.001, True)
    a = sitk.GetArrayFromImage(img)
    p99 = np.percentile(a, 99)
    if name.startswith("gamma"):
        a = p99 * np.clip(a / p99, 0, None) ** float(name[5:])
    elif name == "bias20":
        z = np.linspace(-1, 1, a.shape[0])[:, None, None]
        x = np.linspace(-1, 1, a.shape[2])[None, None, :]
        a = a * (1 + 0.2 * z + 0.1 * x ** 2)
    elif name == "noise3":
        a = np.abs(a + np.random.default_rng(1).normal(0, 0.03 * p99, a.shape))
    else:
        raise ValueError(name)
    out = sitk.GetImageFromArray(a.astype(np.float32))
    out.CopyInformation(img)
    return out


def to_mask(arr, ref):
    m = sitk.GetImageFromArray(arr.astype(np.uint8))
    m.CopyInformation(ref)
    return m


def build_masks(ad, ref, tis, o, H):
    sp = np.array(ref.GetSpacing())[::-1]
    a = sitk.GetArrayFromImage(ref).astype(np.float32)
    head = ndi.binary_fill_holes(ndi.gaussian_filter(a, 1) > 0.15 * np.percentile(a, 99))
    brain = tis["brain_mask"]
    if brain.shape != a.shape:
        raise ValueError("tissue_ref.npz is not on the reference grid")
    dist = ndi.distance_transform_edt(~brain, sampling=sp)
    # superior = +z in LPS physical space; per-voxel physical z from the direction matrix
    D = np.array(ref.GetDirection()).reshape(3, 3)
    zz, yy, xx = np.ogrid[: a.shape[0], : a.shape[1], : a.shape[2]]
    s = ref.GetSpacing()
    phys_z = ref.GetOrigin()[2] + D[2, 0] * s[0] * xx + D[2, 1] * s[1] * yy + D[2, 2] * s[2] * zz
    phys_z = np.broadcast_to(phys_z, a.shape)
    above = phys_z > phys_z[brain].mean()
    cr = sitk.GetArrayFromImage(ad.cranium_mask(ref, o, H)) > 0
    masks = {"A_cranium": cr, "brain": brain, "B_bone": tis["region_skull"] & ~brain,
             "C_shell": head & (dist > SHELL_MM[0]) & (dist <= SHELL_MM[1]) & above}
    return masks, brain


def main(src, tissue, ref_dir, out_dir, threads, cases):
    sys.path.insert(0, src)
    import ageing_delta as ad  # noqa: E402

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(threads))
    ref = sitk.Cast(sitk.ReadImage(ad.t1_path(ad.REF_ROW)[0]), sitk.sitkFloat32)
    mesh = np.load(Path(ref_dir) / "mesh.npz")
    masks, brain = build_masks(ad, ref, np.load(tissue), mesh["o"], mesh["H"])
    np.savez_compressed(out_dir / "masks.npz", brain_mask=brain, **masks)
    print({k: int(v.sum()) for k, v in masks.items()},
          "A inside brain %.3f" % (masks["A_cranium"] & brain).sum().__truediv__(masks["A_cranium"].sum()), flush=True)

    c = np.argwhere(brain).mean(0)[::-1]
    centre = ref.TransformContinuousIndexToPhysicalPoint([float(v) for v in c])
    ft = sitk.TranslationTransform(3, FIXED_SHIFT_MM)
    fixed = sitk.Cast(sitk.Resample(ref, ref, ft, sitk.sitkBSpline, 0.0), sitk.sitkFloat32)

    grid = [(k, "none") for k in (0.995, 1.0, 1.005, 1.010)]
    grid += [(k, n) for n, k in itertools.product(NUISANCES[1:], (1.0, 1.010))]
    if cases == "smoke":
        grid = [(1.010, "none")]
    elif cases != "full":
        raise ValueError("cases must be smoke or full")
    tsv, n, total = out_dir / "v0.tsv", 0, len(grid) * len(masks)
    for k, nui in grid:
        t = sitk.Similarity3DTransform()
        t.SetCenter(centre)
        t.SetRotation((1.0, 0.0, 0.0), float(np.deg2rad(ROT_DEG)))
        t.SetTranslation(SHIFT_MM)
        t.SetScale(1.0 / k)
        mov = nuisance(sitk.Cast(sitk.Resample(ref, ref, t, sitk.sitkBSpline, 0.0), sitk.sitkFloat32), nui)
        for name, m in masks.items():
            t0, rec = time.time(), {"true_k": k, "nuisance": nui, "mask": name}
            try:
                T, metric = ad.register(fixed, mov, to_mask(m, ref))
                est = ad.cranium_scale(fixed, mov, to_mask(m, ref), T)
                rec.update(est=est, error=est - k, rigid_metric=metric, start=ad.register.last["start"], status="ok")
            except Exception as e:  # noqa: BLE001 - recorded per fit, never silent
                rec.update(est=np.nan, error=np.nan, rigid_metric=np.nan, start="", status=f"error:{type(e).__name__}")
            rec["seconds"] = time.time() - t0
            pd.DataFrame([rec]).to_csv(tsv, sep="\t", index=False, float_format="%.6f", mode="a", header=(n == 0))
            n += 1
            print(f"{n}/{total} k={k} {nui} {name} est {rec['est']:.5f} {rec['status']} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    main(*sys.argv[1:])
