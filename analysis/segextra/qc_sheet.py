"""QC sheet for one extra segmenter: input T1w with the segmentation overlaid, three planes per case.

Rows = cases (given in the order passed, evenly spaced over the case list by the caller), columns = axial, coronal,
sagittal slices through the centre of mass of the labelled voxels. The segmentation is resampled to the input grid
with nearest neighbour (labels unchanged); the image is shown at its own resolution, intensity 0 to the 99.5th
percentile. Labels are coloured with a fixed qualitative map (colour = label id modulo 20) at alpha 0.45 and the
outer edge of the union of labels is drawn in yellow. Title: case id, labelled volume in ml (all labels > 0).

usage: python -I qc_sheet.py <model dir> <seg file glob inside a case dir> <cases.tsv> <out.png> <title> [case ...]
cases.tsv: lines "<case_id> <input path>" (WSL /mnt/c paths are mapped to C:/).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from nibabel.processing import resample_from_to
from scipy import ndimage

mdir, pattern, cases_tsv, out, title = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
want = sys.argv[6:]
inputs = {}
for line in Path(cases_tsv).read_text().splitlines():
    cid, p = line.split(maxsplit=1)
    inputs[cid] = p.replace("/mnt/c/", "C:/")
cases = want or sorted(inputs)
cmap = ListedColormap(plt.get_cmap("tab20").colors)

fig, axes = plt.subplots(len(cases), 3, figsize=(9, 3.1 * len(cases)), squeeze=False)
for r, cid in enumerate(cases):
    hits = sorted((mdir / cid).glob(pattern))
    if len(hits) != 1:
        for a in axes[r]:
            a.axis("off")
        axes[r, 0].set_title(f"{cid}: {len(hits)} files match {pattern}", fontsize=8, color="red")
        continue
    img = nib.as_closest_canonical(nib.load(inputs[cid]))
    seg_nii = nib.load(hits[0])
    seg_nii = nib.Nifti1Image(np.asarray(seg_nii.dataobj).astype(np.int32), seg_nii.affine)
    seg = np.asarray(resample_from_to(seg_nii, img, order=0).dataobj).astype(np.int32)
    vol_ml = (np.asarray(seg_nii.dataobj) > 0).sum() * np.prod(seg_nii.header.get_zooms()[:3]) / 1000
    im = img.get_fdata()
    vmax = np.percentile(im, 99.5)
    lab = seg > 0
    c = [int(round(x)) for x in ndimage.center_of_mass(lab)] if lab.any() else [s // 2 for s in im.shape]
    edge = lab ^ ndimage.binary_erosion(lab)
    views = [(im[:, :, c[2]], seg[:, :, c[2]], edge[:, :, c[2]], "axial"),
             (im[:, c[1], :], seg[:, c[1], :], edge[:, c[1], :], "coronal"),
             (im[c[0], :, :], seg[c[0], :, :], edge[c[0], :, :], "sagittal")]
    zooms = img.header.get_zooms()
    aspects = [zooms[1] / zooms[0], zooms[2] / zooms[0], zooms[2] / zooms[1]]
    for j, (sl, sg, ed, name) in enumerate(views):
        a = axes[r, j]
        a.imshow(sl.T, origin="lower", cmap="gray", vmin=0, vmax=vmax, aspect=aspects[j])
        a.imshow(np.ma.masked_where(sg.T == 0, sg.T % 20), origin="lower", cmap=cmap, vmin=0, vmax=19,
                 alpha=0.45, interpolation="nearest", aspect=aspects[j])
        a.imshow(np.ma.masked_where(~ed.T, ed.T), origin="lower", cmap=ListedColormap(["yellow"]),
                 interpolation="nearest", aspect=aspects[j])
        a.set_xticks([]), a.set_yticks([])
        a.set_title(f"{cid} {name}" + (f", labelled {vol_ml:.0f} ml" if j == 0 else ""), fontsize=8)
fig.suptitle(title, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))  # keep the suptitle clear of row 1
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=90)
print("wrote", out)
