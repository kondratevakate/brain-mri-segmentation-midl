"""QC sheet of the skull cap similarity fit for chosen SIMON scans: rigid start, similarity fit and per-axis affine fit
against the reference skin outline, with cap Dice and head-surface distance. Read-only on data.

Usage: python -I simon_skull_fit_qc.py <files_dir> <avatar_src> <analysis_dir> <ref_key> <out.png> <key> [<key> ...]
Outputs of the 2026-12-03 run: data/projects/brain-mri-segmentation-midl/skull-fit-qc-v1-20261203
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
files_dir, avatar_src, analysis, ref_key, out_png = sys.argv[1:6]
keys = sys.argv[6:]
sys.path.insert(0, analysis)
import simon_bone_vs_brain as sb
import simon_bone_affine as sa

def sim_fit(f, m, mask, T, seed):
    f, m = sitk.Cast(f, sitk.sitkFloat32), sitk.Cast(m, sitk.sitkFloat32)
    init = sitk.Similarity3DTransform(); init.SetCenter(T.GetCenter()); init.SetMatrix(T.GetMatrix()); init.SetTranslation(T.GetTranslation())
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50); R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, seed=seed)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-5, 200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift(); R.SetShrinkFactorsPerLevel([2, 1]); R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(f, m)
    while hasattr(out, "GetNumberOfTransforms"): out = out.GetNthTransform(0)
    S = sitk.Similarity3DTransform(out)
    return S, float(R.GetMetricValue())

ad, f, mask, r_img, r_vox, shell = sa.setup(files_dir, avatar_src, ref_key)
r_head = sb.head_mask(r_img, r_vox)
kc = int(np.round(np.mean(np.nonzero(r_head)[1])))
k_orb = kc - int(round(10 / r_vox[1]))
cap = np.zeros_like(r_head); cap[:, :kc, :] = True   # region above the head centre (axis 1 runs S -> I)
xm = r_img.shape[0] // 2
fig, ax = plt.subplots(2 * len(keys), 3, figsize=(13, 4.3 * 2 * len(keys)), squeeze=False)
rows = []
for i, key in enumerate(keys):
    m_img, _, m_vox = sb.load(files_dir, key)
    m = sb.to_sitk(m_img, m_vox)
    T, rm = ad.register(f, m, mask)
    sims = [sim_fit(f, m, mask, T, s) for s in (1, 2, 3)]
    S, smet = sims[0]
    A, amet = sa.affine_fit(f, m, mask, T, 1)
    rec = {"key": key, "start": ad.register.last["start"], "rigid_metric": rm, "sim_metric_seed1": smet, "affine_metric_seed1": amet,
           "sim_scales": " ".join(f"{s.GetScale():.5f}" for s, _ in sims)}
    for j, (tr, name) in enumerate([(T, "rigid"), (S, "similarity"), (A, "affine")]):
        mv = sitk.GetArrayFromImage(sitk.Resample(m, f, tr, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        mh = sb.head_mask(mv, r_vox)
        a, b = r_head & cap, mh & cap
        dice = 2 * (a & b).sum() / (a.sum() + b.sum())
        # mean distance (mm) from the moved head surface to the reference head surface, cap region
        import scipy.ndimage as ndi
        d = ndi.distance_transform_edt(~(r_head ^ ndi.binary_erosion(r_head)), sampling=r_vox)
        surf = (mh ^ ndi.binary_erosion(mh)) & cap
        rec[f"{name}_cap_dice"] = dice; rec[f"{name}_cap_surface_mm"] = float(d[surf].mean())
        n = mv / max(np.percentile(mv, 99.5), 1e-6)
        ax[2 * i, j].imshow(np.rot90(n[:, k_orb, :]), cmap="gray", vmin=0, vmax=1)
        ax[2 * i, j].contour(np.rot90(r_head[:, k_orb, :]), levels=[0.5], colors="#00b4d8", linewidths=0.7)
        ax[2 * i, j].set_title(f"{key}, {name}, axial; blue = reference skin outline", fontsize=9)
        ax[2 * i + 1, j].imshow(n[xm, :, :], cmap="gray", vmin=0, vmax=1)
        ax[2 * i + 1, j].contour(r_head[xm, :, :], levels=[0.5], colors="#00b4d8", linewidths=0.7)
        ax[2 * i + 1, j].contour(shell[xm, :, :], levels=[0.5], colors="#ffb703", linewidths=0.5)
        ax[2 * i + 1, j].set_title(f"{key}, {name}, sagittal; yellow = skull cap shell used for the fit; "
                                   f"cap surface dist {rec[name + '_cap_surface_mm']:.2f} mm", fontsize=8)
    rows.append(rec); print(rec, flush=True)
for q in ax.ravel(): q.axis("off")
fig.tight_layout(); fig.savefig(out_png, dpi=75)
pd.DataFrame(rows).to_csv(Path(out_png).with_suffix(".tsv"), sep="\t", index=False, float_format="%.5f")
