"""QC sheet for MR-ART FastSurfer segmentations: still scan next to the motion scan of the same person.

Usage (all arguments required):
    python -I mrart_qc_sheet.py <derived_dir> <change_long_tsv> <out_png> <sid> [<sid> ...]

Each row is one motion scan: still axial, motion axial, still coronal, motion coronal.
Slices go through the centre of the brain mask of each scan. Colours: white matter blue,
cortex green, deep grey matter red, ventricles yellow.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

DEEP = [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]


def load(derived, sid):
    for sub in ("out", "out_nocc"):
        d = derived / sub / sid / "mri"
        if (d / "aparc.DKTatlas+aseg.deep.mgz").exists():
            img = np.asarray(nib.load(d / "orig.mgz").dataobj).astype(float)
            lab = np.asarray(nib.load(d / "aparc.DKTatlas+aseg.deep.mgz").dataobj)
            return img, lab
    raise FileNotFoundError(sid)


def classes(lab):
    out = np.zeros(lab.shape, np.uint8)
    out[np.isin(lab, [2, 41])] = 1
    out[lab >= 1000] = 2
    out[np.isin(lab, DEEP)] = 3
    out[np.isin(lab, [4, 5, 43, 44])] = 4
    return out


def panel(ax, img, cls, axis, title):
    c = [int(np.round(np.mean(ix))) for ix in np.nonzero(cls)] if cls.any() else [s // 2 for s in cls.shape]
    sl = [slice(None)] * 3
    sl[axis] = c[axis]
    a, k = np.rot90(img[tuple(sl)]), np.rot90(cls[tuple(sl)])
    if axis == 2:  # coronal slice: put superior at the top
        a, k = np.flipud(a), np.flipud(k)
    ax.imshow(a, cmap="gray", vmin=0, vmax=np.percentile(img, 99.5))
    for v, col in ((1, "#3a86ff"), (2, "#38b000"), (3, "#ff006e"), (4, "#ffd60a")):
        if (k == v).any():
            ax.contour(k == v, levels=[0.5], colors=col, linewidths=0.6)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main(derived, change_tsv, out_png, sids):
    derived = Path(derived)
    ch = pd.read_csv(change_tsv, sep="\t")
    fig, axes = plt.subplots(len(sids), 4, figsize=(15, 3.9 * len(sids)), squeeze=False)
    for row, sid in zip(axes, sids):
        g = ch[ch.sid == sid].set_index("structure")
        sub = sid.split("_acq-")[0]
        s_img, s_lab = load(derived, f"{sub}_acq-standard")
        m_img, m_lab = load(derived, sid)
        info = (f"{sid}, radiologist score {int(g.score.iloc[0])}\n"
                f"white matter {g.change_pct['Cerebral white matter']:+.0f}%, cortex {g.change_pct['Cerebral cortex (DKT sum)']:+.0f}%, "
                f"amygdala {g.change_pct['Amygdala']:+.0f}%, thalamus {g.change_pct['Thalamus']:+.0f}%")
        # conformed FastSurfer volumes are LIA: axis 1 = inferior-superior, axis 2 = posterior-anterior
        panel(row[0], s_img, classes(s_lab), 1, f"still scan (score {int(g.still_score.iloc[0])}), axial")
        panel(row[1], m_img, classes(m_lab), 1, info)
        panel(row[2], s_img, classes(s_lab), 2, "still scan, coronal")
        panel(row[3], m_img, classes(m_lab), 2, "motion scan, coronal")
    fig.tight_layout()
    fig.savefig(out_png, dpi=95)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
