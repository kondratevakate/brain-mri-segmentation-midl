"""Skull cap scale next to FastSurfer segmentation volumes, v2 (2026-12-10).

v2 changes against simon_bone_vs_brain.py (v1, kept unchanged for the earlier runs):
  - a fourth rigid start from the FastSurfer brain masks: moments of the two binary brain masks, then a rigid MI
    fit on the reference brain (dilated by BRAIN_START_DILATE_MM), then the shell fit from there with small steps.
    Reason: on THP0004 JHU1 (run-01 and run-02) all three v1 starts converged to the same false optimum
    (shell MI -0.09 against about -1.0 for good fits; skull +32 % while the brain changed +0.4 %); the three
    similarity seeds then agree on the wrong answer, so the seed-range flag did not catch it.
  - as in v1 the start with the lowest shell metric wins; every start's metric is written.
  - new flag skull_brain_mismatch: |skull cap volume change - brain label volume change| > MISMATCH_PCT.
    It is a QC flag, not an exclusion rule.


Every scan is compared with one reference scan of the same person. Layers:
  - skull cap shell (bone + scalp, outside the brain): similarity scale of a registration restricted
    to the shell of the reference scan (same estimator as mrart_bone_smoke.py, in millimetres);
  - brain: volumes counted from the FastSurfer label volume (voxel count x voxel volume; no
    partial-volume correction, unlike the stats files used for MR-ART).

Inputs: either the flat files kept from the 2025 runs (<key>[_T1w]_orig.mgz and
<key>[_T1w]_aparcDKT+aseg.mgz) or FastSurfer subject folders (<key>/mri/orig.mgz and
aparc.DKTatlas+aseg.deep.mgz). Conformed, LIA, isotropic; voxel size differs between scans.
The scale is the median of three similarity fits with different sampling seeds; their range is reported.

Usage (all arguments required):
    python simon_bone_vs_brain.py <files_dir> <avatar_src_dir> <out_dir> <figure:yes|no> <reference_key> <key_or_@listfile> [<key> ...]
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

BRAIN_MARGIN_MM = 3
SHELL_REACH_MM = 30
LABELS = {"thalamus": [10, 49], "amygdala": [18, 54], "hippocampus": [17, 53], "white_matter": [2, 41],
          "lateral_ventricles": [4, 5, 43, 44]}


SEEDS = (1, 2, 3)          # the similarity fit is repeated with three random sample sets
UNSTABLE_RANGE = 0.002     # scans whose three scale estimates spread more than this are flagged
BRAIN_START_DILATE_MM = 5  # the brain start fits on the reference brain mask dilated by this margin
MISMATCH_PCT = 5.0         # QC flag: skull cap and brain volume changes differ by more than this (percentage points)


def _mask_image(a, vox):
    return sitk.Cast(to_sitk(a.astype(np.float32), vox), sitk.sitkFloat32)


def register_v2(ad, f, m, shell, r_brain, m_brain, r_vox, m_vox):
    """v1 starts (ageing_delta.register: moments, geometry, head_shape) plus the brain-mask start.
    Returns (T, shell_metric, start_name, {start: metric})."""
    T, metric = ad.register(f, m, shell)
    metrics = {"v1_best_" + ad.register.last["start"]: metric}
    best = (T, metric, ad.register.last["start"])
    fb, mb = _mask_image(r_brain, r_vox), _mask_image(m_brain, m_vox)
    init = sitk.CenteredTransformInitializer(fb, mb, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    dist = ndi.distance_transform_edt(~r_brain, sampling=r_vox)
    bmask = sitk.Cast(to_sitk(dist <= BRAIN_START_DILATE_MM, r_vox), sitk.sitkUInt8)
    fs, ms = sitk.Cast(f, sitk.sitkFloat32), sitk.Cast(m, sitk.sitkFloat32)
    Tb, mb_metric = ad._register_from(fs, ms, bmask, init)
    Ts, ms_metric = ad._register_from(fs, ms, shell, Tb, step=0.5, shrink=(2, 1), smooth=(1, 0))
    metrics["brain_start_brain_fit"] = mb_metric
    metrics["brain_start"] = ms_metric
    if ms_metric < best[1]:
        best = (Ts, ms_metric, "brain_start")
    return best[0], best[1], best[2], metrics


def scale_fit(f, m, mask, T, seed):
    """Same fit as ageing_delta.cranium_scale (similarity, Mattes MI on the shell, started from the rigid
    result) with the sampling seed exposed, so that silent optimizer failures show up as disagreement."""
    f, m = sitk.Cast(f, sitk.sitkFloat32), sitk.Cast(m, sitk.sitkFloat32)
    init = sitk.Similarity3DTransform()
    init.SetCenter(T.GetCenter())
    init.SetMatrix(T.GetMatrix())
    init.SetTranslation(T.GetTranslation())
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50)
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=seed)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-5, 200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(f, m)
    while hasattr(out, "GetNumberOfTransforms"):
        out = out.GetNthTransform(0)
    return float(sitk.Similarity3DTransform(out).GetScale())


def find(files_dir, key, kind):
    nested = Path(files_dir) / key / "mri"   # FastSurfer subject folder layout
    if nested.is_dir():
        p = nested / {"orig": "orig.mgz", "aparcDKT+aseg": "aparc.DKTatlas+aseg.deep.mgz"}[kind]
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    hits = [p for p in Path(files_dir).glob(f"{key}*_{kind}.mgz")
            if re.fullmatch(re.escape(key) + r"(_T1w)?_" + re.escape(kind) + r"\.mgz", p.name)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{key} {kind}: {len(hits)} matches")
    return hits[0]


def load(files_dir, key):
    o, s = nib.load(find(files_dir, key, "orig")), nib.load(find(files_dir, key, "aparcDKT+aseg"))
    if o.shape != s.shape or not np.allclose(o.affine, s.affine, atol=1e-3):
        raise ValueError(f"{key}: image and labels are on different grids")
    if "".join(nib.aff2axcodes(o.affine)) != "LIA":
        raise ValueError(f"{key}: not LIA")
    vox = [float(z) for z in o.header.get_zooms()[:3]]
    return np.asarray(o.dataobj).astype(np.float32), np.asarray(s.dataobj).astype(np.int32), vox


def head_mask(img, vox):
    m = ndi.binary_fill_holes(ndi.gaussian_filter(img, 1.0 / vox[0]) > 0.15 * np.percentile(img, 99))
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("empty head mask")
    # largest connected component only: drops skin fiducial markers (seen on SIMON ses-044) and ghosts
    return lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))


def shell_mask(img, brain, vox):
    dist = ndi.distance_transform_edt(~brain, sampling=vox)
    shell = head_mask(img, vox) & (dist > BRAIN_MARGIN_MM) & (dist <= SHELL_REACH_MM)
    shell[:, int(np.round(np.mean(np.nonzero(brain)[1]))):, :] = False  # cap above the brain centre (axis 1: S -> I)
    return shell


def to_sitk(a, vox):
    im = sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)).astype(np.float32))
    im.SetSpacing(vox)
    return im


def volumes(lab, vox):
    v = float(np.prod(vox)) / 1000.0
    out = {k: float(np.isin(lab, ids).sum()) * v for k, ids in LABELS.items()}
    out["cortex"] = float(((lab >= 1000) & (lab < 3000)).sum()) * v
    out["brain_labels"] = float((lab > 0).sum()) * v
    return out


def main(files_dir, avatar_src, out_dir, figure, ref_key, keys):
    if figure not in ("yes", "no"):
        raise ValueError("figure must be yes or no")
    draw = figure == "yes"
    if len(keys) == 1 and keys[0].startswith("@"):
        keys = Path(keys[0][1:]).read_text().split()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad  # noqa: E402

    r_img, r_lab, r_vox = load(files_dir, ref_key)
    r_brain = r_lab > 0
    shell = shell_mask(r_img, r_brain, r_vox)
    f = to_sitk(r_img, r_vox)
    mask = sitk.Cast(to_sitk(shell, r_vox), sitk.sitkUInt8)
    r_vol = volumes(r_lab, r_vox)
    fig, axes = plt.subplots(len(keys) if draw else 1, 3, figsize=(13, 4.3 * (len(keys) if draw else 1)), squeeze=False)
    for i, key in enumerate(keys):
        m_img, m_lab, m_vox = load(files_dir, key)
        m = to_sitk(m_img, m_vox)
        T, metric, start, start_metrics = register_v2(ad, f, m, mask, r_brain, m_lab > 0, r_vox, m_vox)
        fits = [scale_fit(f, m, mask, T, seed) for seed in SEEDS]
        scale = float(np.median(fits))
        vol = volumes(m_lab, m_vox)
        rec = {"key": key, "reference": ref_key, "voxel_mm": m_vox[0], "skull_cap_scale": scale,
               "scale_range_3_seeds": max(fits) - min(fits), "unstable": (max(fits) - min(fits)) > UNSTABLE_RANGE,
               "skull_cap_scale_volume_pct": 100 * (scale ** 3 - 1), "registration_metric": metric,
               "registration_start": start, "script": "v2"}
        rec.update({f"metric_{k}": v for k, v in start_metrics.items()})
        rec.update({f"{k}_pct": 100 * (vol[k] - r_vol[k]) / r_vol[k] for k in vol})
        rec.update({f"{k}_ml": vol[k] for k in vol})
        rec["skull_brain_mismatch"] = abs(rec["skull_cap_scale_volume_pct"] - rec["brain_labels_pct"]) > MISMATCH_PCT
        pd.DataFrame([rec]).to_csv(out_dir / "bone_vs_brain.tsv", sep="\t", index=False, float_format="%.5f",
                                   mode="a", header=(i == 0))
        print(f"{i + 1}/{len(keys)} {key} start {start} metric {metric:.3f} scale {scale:.4f} range {max(fits) - min(fits):.4f} brain {rec['brain_labels_pct']:+.2f}%", flush=True)
        if not draw:
            continue
        moved = sitk.GetArrayFromImage(sitk.Resample(m, f, T, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        k = int(np.round(np.mean(np.nonzero(r_brain)[1]))) - int(round(25 / r_vox[1]))
        a0, a1 = np.rot90(r_img[:, k, :]), np.rot90(moved[:, k, :])
        n0, n1 = a0 / np.percentile(r_img, 99.5), a1 / max(np.percentile(moved, 99.5), 1e-6)
        ax = axes[i]
        ax[0].imshow(n0, cmap="gray", vmin=0, vmax=1)
        ax[0].contour(np.rot90(shell[:, k, :]), levels=[0.5], colors="#ffd60a", linewidths=0.7)
        ax[0].set_title(f"reference {ref_key}\nyellow = skull cap shell used for registration", fontsize=9)
        ax[1].imshow(n1, cmap="gray", vmin=0, vmax=1)
        ax[1].contour(np.rot90(head_mask(r_img, r_vox)[:, k, :]), levels=[0.5], colors="#00b4d8", linewidths=0.7)
        ax[1].set_title(f"{key} aligned on the shell (rigid)\nblue = skin outline of the reference", fontsize=9)
        ax[2].imshow(n1 - n0, cmap="RdBu_r", vmin=-0.4, vmax=0.4)
        ax[2].set_title(f"difference, each image scaled to its own brightness\nskull cap {rec['skull_cap_scale_volume_pct']:+.2f}% vol, "
                        f"brain {rec['brain_labels_pct']:+.2f}%, cortex {rec['cortex_pct']:+.2f}%", fontsize=9)
        for a in ax:
            a.axis("off")
    if draw:
        fig.tight_layout()
        fig.savefig(out_dir / "qc_bone_alignment.png", dpi=95)


if __name__ == "__main__":
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
