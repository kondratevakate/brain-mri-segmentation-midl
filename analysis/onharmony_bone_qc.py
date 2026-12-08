"""QC sheets for the ON-Harmony skull-cap fits: best, median and worst cases of repeats and scanners.

Cases are ranked by the absolute table offset of the skull cap (repeats: from the person x scanner cell mean;
scanners: from the person mean over all scans), plus the fit with the largest seed range. Each case is drawn
as reference, difference after rigid alignment and difference after the similarity fit (sagittal and coronal).
The fit is repeated on the shell without its posterior third (head rest) to see how much the scale depends on it.

Usage: python -I onharmony_bone_qc.py <fastsurfer_out> <avatar_src> <skull_cap_all_scans.tsv> <new_out_dir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simon_bone_vs_brain as sb  # noqa: E402


def similarity(f, m, mask, T, seed=1):
    """sb.scale_fit, returning the whole transform instead of the scale only."""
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
    return sitk.Similarity3DTransform(out)


def pick(d):
    y = 100 * np.log(d["skull_cap"])
    cell = d["person"] + "|" + d["group"]
    d = d.assign(rep_off=(y - y.groupby(cell).transform("mean")).where(cell.map(cell.value_counts()) >= 2),
                 scan_off=y - y.groupby(d["person"]).transform("mean"))
    fits = d[d["key"] != d["reference"]]
    cases = []
    for kind, col in [("repeat", "rep_off"), ("scanner", "scan_off")]:
        s = fits.dropna(subset=[col]).sort_values(col, key=np.abs)
        for tag, row in [("best", s.iloc[0]), ("median", s.iloc[len(s) // 2]), ("worst", s.iloc[-1]), ("2nd worst", s.iloc[-2])]:
            cases.append((f"{kind} {tag}: offset {row[col]:+.2f}%", row))
    row = fits.sort_values("scale_range_3_seeds").iloc[-1]
    cases.append((f"largest seed range {row['scale_range_3_seeds']:.4f}", row))
    return cases


def main(files_dir, avatar_src, scans_tsv, out_dir):
    sys.path.insert(0, avatar_src)
    import ageing_delta as ad  # noqa: E402

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    cases = pick(pd.read_csv(scans_tsv, sep="\t"))
    fig, axes = plt.subplots(len(cases), 6, figsize=(19, 3.3 * len(cases)))
    rows = []
    for i, (title, row) in enumerate(cases):
        r_img, r_lab, r_vox = sb.load(files_dir, row["reference"])
        m_img, _, m_vox = sb.load(files_dir, row["key"])
        brain = r_lab > 0
        shell = sb.shell_mask(r_img, brain, r_vox)
        f, m = sb.to_sitk(r_img, r_vox), sb.to_sitk(m_img, m_vox)
        mask = sitk.Cast(sb.to_sitk(shell, r_vox), sitk.sitkUInt8)
        T, _ = ad.register(f, m, mask)
        S = similarity(f, m, mask, T)
        ap = np.nonzero(brain)[2]  # axis 2 runs posterior -> anterior
        front = shell.copy()
        front[:, :, : int(ap.min() + (ap.max() - ap.min()) / 3)] = False
        S_front = similarity(f, m, sitk.Cast(sb.to_sitk(front, r_vox), sitk.sitkUInt8), T)
        rec = {"case": title, "key": row["key"], "scale_table": row["skull_cap_scale"], "scale_refit": S.GetScale(),
               "scale_without_posterior_third": S_front.GetScale()}
        rows.append(rec)
        moved = [sitk.GetArrayFromImage(sitk.Resample(m, f, t, sitk.sitkLinear, 0.0)).transpose(2, 1, 0) for t in (T, S)]
        norm = lambda a: a / max(np.percentile(a, 99), 1e-6)
        ref_n = norm(r_img)
        i0 = int(np.mean(np.nonzero(brain)[0]))
        k2 = int(np.mean(ap))
        for j, sl in enumerate([lambda a: a[i0, :, :], lambda a: a[:, :, k2]]):
            ax = axes[i, 3 * j: 3 * j + 3]
            ax[0].imshow(sl(ref_n), cmap="gray", vmin=0, vmax=1)
            ax[0].contour(sl(shell), levels=[0.5], colors="#ffd60a", linewidths=0.6)
            for a, mv, name in zip(ax[1:], moved, ["scan - ref, rigid", "scan - ref, similarity"]):
                a.imshow(sl(norm(mv)) - sl(ref_n), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
                a.set_title(name, fontsize=8)
            ax[0].set_title(("sagittal (anterior right)" if j == 0 else "coronal") + ", reference + shell", fontsize=8)
        axes[i, 0].set_title(f"{title}\n{row['key']}\nscale {row['skull_cap_scale']:.4f}; without posterior third "
                             f"{S_front.GetScale():.4f}", fontsize=8)
        print(f"{i + 1}/{len(cases)} {rec}", flush=True)
    for a in axes.ravel():
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / "qc_skull_cases.png", dpi=100)
    pd.DataFrame(rows).to_csv(out_dir / "qc_skull_cases.tsv", sep="\t", index=False, float_format="%.5f")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
