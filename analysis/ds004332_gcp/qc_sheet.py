"""QC sheet for FastSurfer seg-only outputs: one row per scan, conformed image with the aseg+DKT labels.

Usage: python -I qc_sheet.py <out.png> <scan_dir> [<scan_dir> ...]
Each scan_dir holds mri/orig.mgz and mri/aparc.DKTatlas+aseg.deep.mgz. Panels per row: sagittal, coronal and
axial mid-brain slices with label outlines, then a coronal zoom through the hippocampus centre (red = left,
blue = right) with its volume from stats/aseg+DKT.stats when present.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HIPPO = {17: "red", 53: "deepskyblue"}


def stats_volumes(scan_dir: str) -> dict:
    # aseg+DKT.stats is a symlink to aseg+DKT.VINN.stats in FastSurfer 2.5.3; WSL symlinks are unreadable from
    # Windows Python, so read the link target directly.
    p = os.path.join(scan_dir, "stats", "aseg+DKT.VINN.stats")
    vols = {}
    if os.path.isfile(p):
        for line in open(p):
            parts = line.split()
            if not line.startswith("#") and len(parts) >= 5:
                vols[parts[4]] = float(parts[3])
    return vols


def hippo_label(vols: dict) -> str:
    # A zero volume is a real result (label lost), not missing stats; only an absent entry is "no stats".
    lv, rv = vols.get("Left-Hippocampus"), vols.get("Right-Hippocampus")
    return f"L {lv:.0f} / R {rv:.0f} mm3" if lv is not None and rv is not None else "no stats"


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    out, dirs = sys.argv[1], sys.argv[2:]
    fig, ax = plt.subplots(len(dirs), 4, figsize=(18, 4.6 * len(dirs)), squeeze=False)
    for i, d in enumerate(dirs):
        img = nib.load(os.path.join(d, "mri", "orig.mgz")).get_fdata()
        seg = np.asarray(nib.load(os.path.join(d, "mri", "aparc.DKTatlas+aseg.deep.mgz")).dataobj)
        brain = seg > 0
        c = [int(np.mean(np.where(brain.any(axis=tuple(a for a in range(3) if a != k)))[0])) for k in range(3)]
        views = [img[c[0], :, :], img[:, :, c[2]].T, img[:, c[1], :].T]
        segs = [seg[c[0], :, :], seg[:, :, c[2]].T, seg[:, c[1], :].T]
        names = ["sagittal", "coronal", "axial"]
        vmax = np.percentile(img[brain], 99.5)
        for j in range(3):
            a = ax[i, j]
            a.imshow(views[j], cmap="gray", vmin=0, vmax=vmax)
            a.contour(segs[j] > 0, levels=[0.5], colors="yellow", linewidths=0.6)
            a.contour(np.isin(segs[j], (2, 41)), levels=[0.5], colors="lime", linewidths=0.4)
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{os.path.basename(os.path.normpath(d))}  {names[j]}", fontsize=8)
        hip = np.isin(seg, list(HIPPO))
        a = ax[i, 3]
        if hip.any():
            z = int(np.median(np.where(hip.any(axis=(0, 1)))[0]))
            a.imshow(img[:, :, z].T, cmap="gray", vmin=0, vmax=vmax)
            for lab, col in HIPPO.items():
                a.contour((seg[:, :, z] == lab).T, levels=[0.5], colors=col, linewidths=0.9)
            cols = np.where(hip[:, :, z].any(axis=1))[0]; rws = np.where(hip[:, :, z].any(axis=0))[0]
            a.set_xlim(cols.min() - 30, cols.max() + 30); a.set_ylim(rws.max() + 30, rws.min() - 40)
        txt = hippo_label(stats_volumes(d))
        a.set_title(f"hippocampus coronal slice, {txt}", fontsize=8); a.set_xticks([]); a.set_yticks([])
    fig.suptitle("yellow = brain label outline, green = cerebral white matter, red/blue = left/right hippocampus",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
