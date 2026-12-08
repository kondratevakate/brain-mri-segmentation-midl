"""QC sheets: hippocampus contours of 3 fast segmenters on TTA copies t00/t03/t05, plus volumes and a
back-mapped Dice against t00 (checks that mirrored/rotated copies land on the same anatomy). ses-001 only.

Usage (all arguments required):
  python tta_qc.py <tta_run_dir> <labels_dir> <original_t1.nii.gz>
<tta_run_dir> holds inputs/ and out/<model>/<case>/; the two PNG sheets are written into it."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tta_augment import resample, rotation, world_transform  # noqa: E402

if len(sys.argv) != 4:
    print(__doc__, file=sys.stderr)
    sys.exit(2)
D, LABELS, ORIGINAL = (Path(p) for p in sys.argv[1:])
names = json.loads((LABELS / "brainchop_mindmap_colormap.json").read_text())["labels"]
print("mindmap label 14 =", names[14])
MODELS = {  # title: (folder, file pattern, labels, contour colour)
    "mindsnap": ("brainchop_mindsnap", "mindsnap.nii.gz", [77, 78], "#3fa0ff"),
    "mindmap": ("brainchop_mindmap", "mindmap.nii.gz", [14], "#ffb000"),
    "TigerBX": ("tigerbx", "*_tseg.nii.gz", [17, 53], "#ff4fd0"),
}
COPIES = ["t00", "t03", "t05"]
prm = pd.read_csv(D / "inputs/ses-001_params.tsv", sep="\t").set_index("copy")


def load(path):
    return nib.load(path)


def canon(arr, affine):
    return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(arr, affine)).dataobj)


img, msk, native = {}, {}, {}
for c in COPIES:
    i = load(D / f"inputs/ses-001_{c}.nii.gz")
    raw = np.asarray(i.dataobj, np.float32)
    img[c] = canon(raw, i.affine)
    for m, (folder, pat, labels, _) in MODELS.items():
        (f,) = list((D / "out" / folder / f"ses-001_{c}").glob(pat))
        s = load(f)
        assert s.shape == i.shape and np.allclose(s.affine, i.affine, atol=1e-3), f
        mm = np.isin(np.asarray(s.dataobj), labels)
        native[c, m] = (mm, i.affine, raw)
        msk[c, m] = canon(mm.astype(np.uint8), i.affine).astype(bool)

# back-map every copy to the original frame: output voxel v samples the copy at T(A v)
# the augmentation centre is the head centre of mass of the ORIGINAL image
o = load(ORIGINAL)
od = np.asarray(o.dataobj, np.float32)
head = od > 0.05 * np.percentile(od[od > 0], 99)
centre = (o.affine @ np.r_[np.array(ndimage.center_of_mass(head)), 1.0])[:3]
back = {}
for c in COPIES:
    p = prm.loc[c]
    t = world_transform(rotation(p.rx, p.ry, p.rz), np.array([p.tx, p.ty, p.tz]), bool(p.flip), centre)
    for m in MODELS:
        mm, aff, _ = native[c, m]
        back[c, m] = resample(mm.astype(np.float32), aff, np.linalg.inv(t)) > 0.5

print("copy  model     vol_ml  vs_t00_%  dice_backmapped_vs_t00")
for c in COPIES:
    for m in MODELS:
        v, v0 = msk[c, m].sum() / 1000, msk["t00", m].sum() / 1000
        a, b = back[c, m], back["t00", m]
        print(f"{c}  {m:9s} {v:6.3f}  {100 * (v / v0 - 1):+6.1f}  {2 * (a & b).sum() / (a.sum() + b.sum()):.3f}")


def centroid(c, side):
    u = np.any([msk[c, m] for m in MODELS], axis=0)
    lab, n = ndimage.label(u)
    sizes = ndimage.sum(u, lab, range(1, n + 1))
    xyz = np.array(np.nonzero(u))
    mid = xyz[0].mean()
    if side is None:
        return xyz.mean(axis=1).round().astype(int)
    keep = xyz[:, xyz[0] < mid] if side == "L" else xyz[:, xyz[0] > mid]
    return keep.mean(axis=1).round().astype(int)


def crop(a, ctr, half):
    return a[tuple(slice(max(c - h, 0), c + h) for c, h in zip(ctr, half))]


def sheet(rows, fname, title):
    fig, ax = plt.subplots(len(rows), 4, figsize=(13, rows[0][4] * len(rows) + 0.6), facecolor="white")
    for r, (label, c, plane, ctr, _) in enumerate(rows):
        def cut(a):
            if plane == "cor":
                s = a[:, ctr[1], :]
                return crop(s, (ctr[0], ctr[2]), (55, 30)).T
            s = a[ctr[0], :, :]
            return crop(s, (ctr[1], ctr[2]), (42, 30)).T
        g = cut(img[c])
        vmax = np.percentile(img[c][img[c] > 0], 99)
        for k, m in enumerate([None, *MODELS]):
            a = ax[r, k]
            a.imshow(g, cmap="gray", origin="lower", vmin=0, vmax=vmax, interpolation="bicubic")
            if m:
                s = ndimage.zoom(cut(msk[c, m]).astype(float), 6, order=0, grid_mode=True, mode="grid-constant")
                n, w = s.shape
                a.contour((np.arange(w) + 0.5) / 6 - 0.5, (np.arange(n) + 0.5) / 6 - 0.5, s, [0.5],
                          colors=[MODELS[m][3]], linewidths=1.3)
            a.set_xticks([]), a.set_yticks([])
            if r == 0:
                a.set_title("copy without contours" if m is None else m, fontsize=11)
            if k == 0:
                a.set_ylabel(label, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(D / fname, dpi=110)
    plt.close(fig)


LABEL = {"t00": "t00 control", "t03": "t03 mirrored", "t05": "t05 mirrored"}
sheet([(LABEL[c], c, "cor", centroid(c, None), 2.4) for c in COPIES], "qc_hippo_coronal.png",
      "SIMON ses-001, hippocampus, coronal (image left = low world x)")
sheet([(f"{LABEL[c]}\nimage {'left' if s == 'L' else 'right'}", c, "sag", centroid(c, s), 2.8)
       for c in COPIES for s in "LR"], "qc_hippo_sagittal.png",
      "SIMON ses-001, hippocampus, sagittal through each side (anterior to the right)")
