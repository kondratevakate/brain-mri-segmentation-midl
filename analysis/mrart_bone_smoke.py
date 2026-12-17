"""Smoke test: bone / scalp layer next to the brain layer for MR-ART motion vs still scans.

For each motion scan, the still scan of the same person is the reference. Layers:
  - skull cap shell (bone + scalp, no brain): rigid then similarity registration restricted to the
    shell of the still scan; the similarity scale is the bone measure (an adult skull cannot change
    within one session, so scale != 1 is an image or registration effect);
  - head cap (outer skin surface): volume of the thresholded head above the brain centre;
  - brain: FastSurfer brain mask volume and segmentation volumes (from change_long.tsv).

Usage (all arguments required):
    python -I mrart_bone_smoke.py <derived_dir> <change_long_tsv> <avatar_src_dir> <out_dir> <figure:yes|no> <sid_or_@listfile> [<sid> ...]

figure=no skips the QC sheet (full runs). Rows are appended to bone_vs_brain.tsv as they finish.
A single argument starting with @ is a text file with whitespace-separated scan ids.

Registration functions are imported unchanged from mri-face-avatar-benchmark/src/ageing_delta.py.
Conformed FastSurfer volumes (orig.mgz) are 1 mm isotropic, LIA: array axis 1 runs superior -> inferior.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

BRAIN_MARGIN_MM = 3      # shell starts this far outside the FastSurfer brain mask
SHELL_REACH_MM = 30      # and ends this far outside it (covers skull and scalp)


def find_dir(derived, sid):
    for sub in ("out", "out_nocc"):
        d = derived / sub / sid / "mri"
        if (d / "orig.mgz").exists():
            return d
    raise FileNotFoundError(sid)


def load(derived, sid):
    d = find_dir(derived, sid)
    img = np.asarray(nib.load(d / "orig.mgz").dataobj).astype(np.float32)
    brain = np.asarray(nib.load(d / "mask.mgz").dataobj) > 0
    return img, brain


def head_mask(img):
    # same threshold rule as ageing_delta.head_shape
    return ndi.binary_fill_holes(ndi.gaussian_filter(img, 1) > 0.15 * np.percentile(img, 99))


def cap_level(brain):
    return int(np.round(np.mean(np.nonzero(brain)[1])))  # superior-inferior index of the brain centre


def shell_mask(img, brain):
    dist = ndi.distance_transform_edt(~brain)
    shell = head_mask(img) & (dist > BRAIN_MARGIN_MM) & (dist <= SHELL_REACH_MM)
    shell[:, cap_level(brain):, :] = False  # keep only the cap above the brain centre
    return shell


def to_sitk(a):
    # SimpleITK is imported where it is used: shell_mask (shared with the Fig 2 render) must not need it,
    # because Windows Application Control blocks its DLL on some machines.
    import SimpleITK as sitk

    return sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)).astype(np.float32))


def main(derived, change_tsv, avatar_src, out_dir, figure, sids):
    if figure not in ("yes", "no"):
        raise ValueError("figure must be yes or no")
    draw = figure == "yes"
    if len(sids) == 1 and sids[0].startswith("@"):
        sids = Path(sids[0][1:]).read_text().split()
    derived, out_dir = Path(derived), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad  # noqa: E402
    import SimpleITK as sitk  # noqa: E402  (see to_sitk)

    ch = pd.read_csv(change_tsv, sep="\t")
    rows = []
    n_fig = len(sids) if draw else 1
    fig, axes = plt.subplots(n_fig, 3, figsize=(13, 4.3 * n_fig), squeeze=False)
    for i, sid in enumerate(sids):
        ax_row = axes[i if draw else 0]
        sub = sid.split("_acq-")[0]
        s_img, s_brain = load(derived, f"{sub}_acq-standard")
        m_img, m_brain = load(derived, sid)
        shell = shell_mask(s_img, s_brain)
        f, m = to_sitk(s_img), to_sitk(m_img)
        mask = sitk.Cast(to_sitk(shell), sitk.sitkUInt8)
        T, metric = ad.register(f, m, mask)
        scale = ad.cranium_scale(f, m, mask, T)
        moved = sitk.GetArrayFromImage(sitk.Resample(m, f, T, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)

        lv_s, lv_m = cap_level(s_brain), cap_level(m_brain)
        cap_s, cap_m = head_mask(s_img)[:, :lv_s, :].sum(), head_mask(m_img)[:, :lv_m, :].sum()
        g = ch[ch.sid == sid].set_index("structure").change_pct
        rec = {"sid": sid, "radiologist_score": int(ch[ch.sid == sid].score.iloc[0]),
               "skull_cap_scale": scale, "skull_cap_scale_volume_pct": 100 * (scale ** 3 - 1),
               "registration_metric": metric, "registration_start": ad.register.last["start"],
               "head_cap_volume_pct": 100 * (cap_m - cap_s) / cap_s,
               "brain_mask_pct": g["Brain mask"], "cortex_pct": g["Cerebral cortex (DKT sum)"],
               "white_matter_pct": g["Cerebral white matter"], "amygdala_pct": g["Amygdala"],
               "thalamus_pct": g["Thalamus"]}
        rows.append(rec)
        pd.DataFrame([rec]).to_csv(out_dir / "bone_vs_brain.tsv", sep="\t", index=False, float_format="%.4f",
                                   mode="a", header=(i == 0))
        print(f"{i + 1}/{len(sids)} {sid} scale {scale:.4f}", flush=True)
        if not draw:
            continue

        k = lv_s - 25  # axial slice 25 mm above the brain centre
        vmax = np.percentile(s_img, 99.5)
        a0, a1, sh = np.rot90(s_img[:, k, :]), np.rot90(moved[:, k, :]), np.rot90(shell[:, k, :])
        ax_row[0].imshow(a0, cmap="gray", vmin=0, vmax=vmax)
        ax_row[0].contour(sh, levels=[0.5], colors="#ffd60a", linewidths=0.7)
        ax_row[0].set_title("still scan, yellow = skull cap shell used for registration", fontsize=9)
        ax_row[1].imshow(a1, cmap="gray", vmin=0, vmax=vmax)
        ax_row[1].contour(head_mask(s_img)[:, k, :].T[::-1], levels=[0.5], colors="#00b4d8", linewidths=0.7)
        ax_row[1].set_title(f"{sid} (score {rec['radiologist_score']}) aligned on the shell\nblue = skin outline of the still scan", fontsize=9)
        ax_row[2].imshow(a1 - a0, cmap="RdBu_r", vmin=-0.4 * vmax, vmax=0.4 * vmax)
        ax_row[2].set_title(f"difference motion - still\nskull scale {scale:.4f} ({rec['skull_cap_scale_volume_pct']:+.2f}% vol), "
                            f"head cap {rec['head_cap_volume_pct']:+.1f}%, brain mask {rec['brain_mask_pct']:+.1f}%, "
                            f"cortex {rec['cortex_pct']:+.1f}%", fontsize=9)
        for ax in ax_row:
            ax.axis("off")
    if draw:
        fig.tight_layout()
        fig.savefig(out_dir / "qc_bone_alignment.png", dpi=95)


if __name__ == "__main__":
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
