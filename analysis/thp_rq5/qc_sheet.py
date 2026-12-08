"""QC sheets for the THP ds000206 FastSurfer segmentations (RQ5 held-out set), one page per person.

Usage (all arguments required):
    python -I qc_sheet.py <seg_dir> <out_dir>

<seg_dir> holds one FastSurfer subject folder per scan (<sid>/mri/orig.mgz and aparc.DKTatlas+aseg.deep.mgz).
Each row is one scan: coronal and sagittal slices through the centre of the left hippocampus (zoomed),
and an axial slice at hippocampus level (whole head). Contours: hippocampus red, amygdala orange,
white matter blue, cortex green, lateral ventricles yellow.
Writes qc_<person>.png per person and hippocampus_voxel_volumes.tsv (label voxel count x voxel volume,
for orientation on the sheet only; the RQ5 fit reads its own volumes).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

LABELS = {"hippocampus": (17, 53), "amygdala": (18, 54)}
CONTOURS = (  # (mask rule, colour)
    (lambda l: np.isin(l, [2, 41]), "#3a86ff"),
    (lambda l: l >= 1000, "#38b000"),
    (lambda l: np.isin(l, [4, 43]), "#ffd60a"),
    (lambda l: np.isin(l, [18, 54]), "#ff9f1c"),
    (lambda l: np.isin(l, [17, 53]), "#ff006e"),
)
HALF = 28  # mm, half width of the zoomed windows


def load(d):
    o = nib.load(d / "mri" / "orig.mgz")
    lab = np.asarray(nib.load(d / "mri" / "aparc.DKTatlas+aseg.deep.mgz").dataobj)
    return np.asarray(o.dataobj).astype(float), lab, float(np.prod(o.header.get_zooms()[:3])), float(o.header.get_zooms()[0])


def show(ax, img, lab, axis, idx, centre, half_vox, title, vmax):
    sl = [slice(None)] * 3
    sl[axis] = idx
    a, k = img[tuple(sl)], lab[tuple(sl)]
    if centre is not None:  # zoom: crop the two in-plane axes around the centre
        keep = [i for i in range(3) if i != axis]
        r0 = slice(max(centre[keep[0]] - half_vox, 0), centre[keep[0]] + half_vox)
        r1 = slice(max(centre[keep[1]] - half_vox, 0), centre[keep[1]] + half_vox)
        a, k = a[r0, r1], k[r0, r1]
    # conformed volumes are LIA (axis 0 -> left, 1 -> inferior, 2 -> anterior)
    if axis == 2:  # coronal: rows inferior-down, columns right-to-left of the patient (neurological view)
        a, k = a.T, k.T
    elif axis == 1:  # axial: anterior up
        a, k = np.flipud(a.T), np.flipud(k.T)
    # sagittal (axis 0): rows already inferior-down, columns anterior to the right
    ax.imshow(a, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    for rule, col in CONTOURS:
        m = rule(k)
        if m.any():
            ax.contour(m, levels=[0.5], colors=col, linewidths=0.7)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main(seg_dir, out_dir):
    seg_dir, out_dir = Path(seg_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    sids = sorted(p.name for p in seg_dir.iterdir() if (p / "mri" / "aparc.DKTatlas+aseg.deep.mgz").exists())
    if not sids:
        sys.exit(f"no segmentations in {seg_dir}")
    rows = []
    for person in sorted({s.split("_")[0] for s in sids}):
        mine = [s for s in sids if s.startswith(person + "_")]
        fig, axes = plt.subplots(len(mine), 3, figsize=(10.5, 3.3 * len(mine)), squeeze=False)
        for row, sid in zip(axes, mine):
            img, lab, vv, vx = load(seg_dir / sid)
            vol = {f"{n}_{side}": float((lab == v).sum() * vv) for n, (l_, r_) in LABELS.items()
                   for side, v in (("left", l_), ("right", r_))}
            rows.append({"sid": sid, "voxel_mm": vx, **vol})
            lh = np.argwhere(lab == 17)
            c = np.round(lh.mean(0)).astype(int) if len(lh) else np.array(lab.shape) // 2
            hv = int(round(HALF / vx))
            vmax = np.percentile(img[lab > 0], 99.5) if (lab > 0).any() else img.max()
            site = sid.split("_")[1].replace("ses-" + person.replace("sub-", ""), "")
            info = (f"{sid}\nsite {site}, voxel {vx:.2f} mm, hippocampus L {vol['hippocampus_left']:.0f} "
                    f"R {vol['hippocampus_right']:.0f} mm3")
            show(row[0], img, lab, 2, c[2], c, hv, info, vmax)
            show(row[1], img, lab, 0, c[0], c, hv, "sagittal, left hippocampus", vmax)
            show(row[2], img, lab, 1, c[1], None, hv, "axial at hippocampus level", vmax)
        fig.tight_layout()
        fig.savefig(out_dir / f"qc_{person}.png", dpi=80)
        plt.close(fig)
        print(person, len(mine), flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "hippocampus_voxel_volumes.tsv", sep="\t", index=False, float_format="%.1f")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
