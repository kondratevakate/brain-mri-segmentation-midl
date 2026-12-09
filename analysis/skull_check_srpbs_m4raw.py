"""Can the skull measure be computed for SRPBS and M4Raw? Coverage numbers and one-pair smoke fits. Read-only on data.

Subcommands (all arguments required, output folder must not exist):

  coverage  <dataset_tag> <files_dir> <out_tsv> <key> [<key> ...]
      For FastSurfer outputs (flat <key>[_T1w]_orig.mgz + _aparcDKT+aseg.mgz, or <key>/mri/), the numbers that
      decide whether a skull-cap shell can be fitted: does the head touch the top of the field of view, how much
      head lies above the brain, how large the shell of simon_bone_vs_brain.shell_mask is, and how much signal it
      holds relative to white matter. Writes a TSV only (no images: SRPBS is restricted to aggregate outputs in
      the agent's context).

  m4raw-coverage  <nifti_dir> <synthseg_dir> <out_dir> <tag> [<tag> ...]
      Same numbers for M4Raw rep1 volumes (NIfTI 0.94 x 0.94 x 6 mm, SynthSeg labels on their own 1 mm grid),
      plus a sheet of mid-sagittal, mid-coronal and top axial slices per person with the brain outline.

  m4raw-fit  <nifti_dir> <synthseg_dir> <avatar_src_dir> <out_dir> <tag> <ref_rep> <mov_rep>
      The ON-Harmony skull-cap estimator (simon_bone_vs_brain: shell of the reference, rigid start from
      ageing_delta.register, similarity Mattes-MI fit, median of three sampling seeds, range reported) on one
      M4Raw same-session pair, with wall time and a QC overlay. M4Raw volumes are reoriented to LIA so the
      shell's "above the brain centre" cut (array axis 1 = superior -> inferior) means the same as for FastSurfer.
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simon_bone_vs_brain as sb  # noqa: E402

WM_LABELS = (2, 41)


def coverage_numbers(img, lab, vox):
    """img, lab: LIA arrays (axis 1 runs superior -> inferior). Returns the coverage numbers of one scan."""
    brain = lab > 0
    if not brain.any():
        raise ValueError("no brain labels")
    head = sb.head_mask(img, vox)
    shell = sb.shell_mask(img, brain, vox)
    rows_head = np.nonzero(head.any(axis=(0, 2)))[0]
    rows_brain = np.nonzero(brain.any(axis=(0, 2)))[0]
    wm = np.isin(lab, WM_LABELS)
    wm_med = float(np.median(img[wm])) if wm.any() else float("nan")
    p99 = float(np.percentile(img, 99))
    return {
        "voxel_mm": "x".join(f"{v:.3g}" for v in vox),
        "shape": "x".join(str(s) for s in img.shape),
        # 0 means the head mask reaches the first (most superior) row: the top of the head is cut by the FOV
        "head_top_gap_mm": float(rows_head.min() * vox[1]),
        "head_above_brain_mm": float((rows_brain.min() - rows_head.min()) * vox[1]),
        "head_rows_touching_top": int(head[:, 0, :].sum()),
        "shell_ml": float(shell.sum() * np.prod(vox) / 1000.0),
        "head_ml": float(head.sum() * np.prod(vox) / 1000.0),
        "brain_ml": float(brain.sum() * np.prod(vox) / 1000.0),
        "shell_median_over_wm": float(np.median(img[shell]) / wm_med) if shell.any() else float("nan"),
        "shell_p90_over_wm": float(np.percentile(img[shell], 90) / wm_med) if shell.any() else float("nan"),
        "shell_frac_dark": float((img[shell] < 0.05 * p99).mean()) if shell.any() else float("nan"),
        "outside_head_median_over_wm": float(np.median(img[~head]) / wm_med),
    }


def cmd_coverage(tag, files_dir, out_tsv, keys):
    out_tsv = Path(out_tsv)
    if out_tsv.exists():
        raise SystemExit(f"{out_tsv} exists")
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, key in enumerate(keys):
        img, lab, vox = sb.load(files_dir, key)
        rows.append({"dataset": tag, "key": key, **coverage_numbers(img, lab, vox)})
        print(f"{tag} {i + 1}/{len(keys)}", flush=True)   # no keys printed: SRPBS IDs stay out of logs
    pd.DataFrame(rows).to_csv(out_tsv, sep="\t", index=False, float_format="%.4f")


def load_m4raw(nifti_dir, synthseg_dir, tag, rep):
    """M4Raw volume and SynthSeg labels on the volume's grid, both reoriented to LIA."""
    im = nib.load(Path(nifti_dir) / f"{tag}_{rep}.nii.gz")
    seg = nib.load(Path(synthseg_dir) / f"{tag}_{rep}_synthseg.nii.gz")
    seg_on_im = resample_from_to(seg, im, order=0)
    ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(im.affine),
                                           nib.orientations.axcodes2ornt("LIA"))
    im_l, seg_l = im.as_reoriented(ornt), seg_on_im.as_reoriented(ornt)
    if "".join(nib.aff2axcodes(im_l.affine)) != "LIA":
        raise ValueError(f"{tag} {rep}: reorientation to LIA failed")
    vox = [float(z) for z in im_l.header.get_zooms()[:3]]
    return (np.asarray(im_l.dataobj).astype(np.float32), np.asarray(seg_l.dataobj).astype(np.int32), vox)


def cmd_m4raw_coverage(nifti_dir, synthseg_dir, out_dir, tags):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    fig, ax = plt.subplots(len(tags), 3, figsize=(13, 4.2 * len(tags)), squeeze=False)
    for i, tag in enumerate(tags):
        img, lab, vox = load_m4raw(nifti_dir, synthseg_dir, tag, "rep1")
        rows.append({"dataset": "M4Raw", "key": f"{tag}_rep1", **coverage_numbers(img, lab, vox)})
        head, brain = sb.head_mask(img, vox), lab > 0
        n = img / np.percentile(img, 99.5)
        ci, ck = int(round(np.nonzero(brain)[0].mean())), int(round(np.nonzero(brain)[2].mean()))
        top = int(np.nonzero(head.any(axis=(0, 2)))[0].min())
        # sagittal: axis1 (S->I) vertical, axis2 (P->A) horizontal; true aspect from the voxel sizes
        views = [("mid-sagittal", n[ci].astype(float), brain[ci], head[ci], vox[2] / vox[1]),
                 ("mid-coronal", n[:, :, ck].T, brain[:, :, ck].T, head[:, :, ck].T, vox[0] / vox[1]),
                 (f"most superior slice with head (row {top} of {img.shape[1]})", np.rot90(n[:, top, :]),
                  np.rot90(brain[:, top, :]), np.rot90(head[:, top, :]), vox[2] / vox[0])]
        for j, (name, a, b, h, asp) in enumerate(views):
            x = ax[i, j]
            x.imshow(a, cmap="gray", vmin=0, vmax=1, aspect=1.0 / asp if j < 2 else 1.0, interpolation="nearest")
            if b.any():
                x.contour(b, levels=[0.5], colors="#ffd60a", linewidths=0.7)
            x.contour(h, levels=[0.5], colors="#00b4d8", linewidths=0.7)
            x.set_title(f"{tag} rep1 {name}", fontsize=9)
            x.axis("off")
        r = rows[-1]
        ax[i, 0].text(0, -0.03, f"voxel {r['voxel_mm']} mm; head above brain {r['head_above_brain_mm']:.0f} mm; "
                      f"top gap {r['head_top_gap_mm']:.0f} mm; shell {r['shell_ml']:.0f} ml",
                      transform=ax[i, 0].transAxes, fontsize=9, va="top")
    fig.suptitle("M4Raw T1 rep1 (0.3 T): yellow = SynthSeg brain resampled to the scan grid, blue = head mask "
                 "of the skull-cap estimator; vertical axis is superior (top) to inferior", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "m4raw_coverage.png", dpi=90)
    pd.DataFrame(rows).to_csv(out / "m4raw_coverage.tsv", sep="\t", index=False, float_format="%.4f")


def cmd_m4raw_fit(nifti_dir, synthseg_dir, avatar_src, out_dir, tag, ref_rep, mov_rep):
    import SimpleITK as sitk
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    r_img, r_lab, vox = load_m4raw(nifti_dir, synthseg_dir, tag, ref_rep)
    m_img, m_lab, m_vox = load_m4raw(nifti_dir, synthseg_dir, tag, mov_rep)
    shell = sb.shell_mask(r_img, r_lab > 0, vox)
    if not shell.any():
        raise SystemExit("empty skull-cap shell: the scan holds no head above the brain centre")
    f, m = sb.to_sitk(r_img, vox), sb.to_sitk(m_img, m_vox)
    mask = sitk.Cast(sb.to_sitk(shell, vox), sitk.sitkUInt8)
    T, metric = ad.register(f, m, mask)
    t_rigid = time.time() - t0
    fits = [sb.scale_fit(f, m, mask, T, seed) for seed in sb.SEEDS]
    scale = float(np.median(fits))
    rec = {"key": f"{tag}_{mov_rep}", "reference": f"{tag}_{ref_rep}", "voxel_mm": "x".join(f"{v:.4g}" for v in vox),
           "skull_cap_scale": scale, "scale_range_3_seeds": max(fits) - min(fits),
           "unstable": (max(fits) - min(fits)) > sb.UNSTABLE_RANGE, "skull_cap_scale_volume_pct": 100 * (scale ** 3 - 1),
           "seed_scales": " ".join(f"{s:.5f}" for s in fits), "registration_metric": metric,
           "registration_start": ad.register.last["start"], "shell_ml": float(shell.sum() * np.prod(vox) / 1000),
           "seconds_rigid": t_rigid, "seconds_total": time.time() - t0}
    pd.DataFrame([rec]).to_csv(out / "skull_fit.tsv", sep="\t", index=False, float_format="%.5f")
    print({k: rec[k] for k in ("skull_cap_scale", "scale_range_3_seeds", "skull_cap_scale_volume_pct",
                               "registration_metric", "seconds_total")}, flush=True)
    # QC: reference with shell, moving resampled by the rigid start, difference; sagittal and coronal
    moved = sitk.GetArrayFromImage(sitk.Resample(m, f, T, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
    head = sb.head_mask(r_img, vox)
    ci = int(round(np.nonzero(r_lab > 0)[0].mean()))
    ck = int(round(np.nonzero(shell)[2].mean()))
    n0, n1 = r_img / np.percentile(r_img, 99.5), moved / max(np.percentile(moved, 99.5), 1e-6)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))
    for row, (cut, asp, nm) in enumerate([(lambda a: a[ci], vox[1] / vox[2], "sagittal"),
                                          (lambda a: a[:, :, ck].T, vox[1] / vox[0], "coronal")]):
        ax[row, 0].imshow(cut(n0), cmap="gray", vmin=0, vmax=1, aspect=asp)
        ax[row, 0].contour(cut(shell), levels=[0.5], colors="#ffd60a", linewidths=0.8)
        ax[row, 0].set_title(f"reference {tag} {ref_rep} ({nm})\nyellow = skull cap shell used for the fit", fontsize=9)
        ax[row, 1].imshow(cut(n1), cmap="gray", vmin=0, vmax=1, aspect=asp)
        ax[row, 1].contour(cut(head), levels=[0.5], colors="#00b4d8", linewidths=0.8)
        ax[row, 1].set_title(f"{tag} {mov_rep} after the rigid start\nblue = skin outline of the reference", fontsize=9)
        ax[row, 2].imshow(cut(n1) - cut(n0), cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect=asp)
        ax[row, 2].set_title(f"difference; skull cap {rec['skull_cap_scale_volume_pct']:+.2f}% vol, seed range "
                             f"{rec['scale_range_3_seeds']:.4f}", fontsize=9)
        for a in ax[row]:
            a.axis("off")
    fig.suptitle(f"M4Raw skull-cap fit smoke, {tag} {mov_rep} vs {ref_rep}, voxel {rec['voxel_mm']} mm, "
                 f"{rec['seconds_total']:.0f} s", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "qc_skull_fit.png", dpi=90)


if __name__ == "__main__":
    cmds = {"coverage": (cmd_coverage, 4), "m4raw-coverage": (cmd_m4raw_coverage, 4), "m4raw-fit": (cmd_m4raw_fit, 7)}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds or len(sys.argv) - 2 < cmds[sys.argv[1]][1]:
        sys.exit(__doc__)
    fn, n = cmds[sys.argv[1]]
    if sys.argv[1] in ("coverage", "m4raw-coverage"):
        fn(*sys.argv[2:2 + n - 1], sys.argv[2 + n - 1:])
    else:
        fn(*sys.argv[2:2 + n])
