"""QC sheet: hippocampus and amygdala outlines from FastSurfer and SynthSeg on the physics-simulation pilot.

Rows = conditions (original, shift05, noise2, noise5, bias20, distort2) for one pilot person, or M4Raw repetitions
(rep1, rep2, rep3, mean12, mean123) for one M4Raw person. Columns = coronal slices through the hippocampus.
Each panel: the image in the segmenter's output grid, hippocampus outline in one colour, amygdala in another;
the title gives the bilateral hippocampal volume and its change against the first row.
Labels (FreeSurfer LUT): 17/53 hippocampus, 18/54 amygdala.

usage: python -I pilot_seg_qc.py <seg dir with in/, out_fs/, out_ss/> <tag> <tool fs|ss> <out.png>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

base, tag, tool, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
if tag.startswith("pilot"):
    conds, sub = ["original", "shift05", "noise2", "noise5", "bias20", "distort2"], "mrart"
else:
    conds, sub = ["rep1", "rep2", "rep3", "mean12", "mean123"], "m4raw"


def load(cond):
    sid = f"{tag}_{cond}"
    if tool == "fs":
        seg = nib.load(base / "out_fs" / sid / "mri" / "aparc.DKTatlas+aseg.deep.mgz")
        img = nib.load(base / "out_fs" / sid / "mri" / "orig.mgz")
    else:
        seg = nib.load(base / "out_ss" / f"{sid}_synthseg.nii.gz")
        img = resample_from_to(nib.load(base / "in" / sub / f"{sid}.nii.gz"), seg, order=1)
    seg, img = nib.as_closest_canonical(seg), nib.as_closest_canonical(img)
    return np.asarray(seg.dataobj).astype(int), img.get_fdata(), np.prod(seg.header.get_zooms()[:3])


data = {c: load(c) for c in conds}
s0, _, vv = data[conds[0]]
hip = np.isin(s0, [17, 53])
ys = np.where(hip.any(axis=(0, 2)))[0]
slices = [int(np.percentile(ys, q)) for q in (25, 50, 75)]  # coronal (RAS axis 1) through the hippocampus
xs, zs = np.where(hip.any(axis=1))
pad = 25
box = (max(xs.min() - pad, 0), xs.max() + pad, max(zs.min() - pad, 0), zs.max() + pad)
v0 = np.isin(s0, [17, 53]).sum() * vv

fig, ax = plt.subplots(len(conds), len(slices), figsize=(3.2 * len(slices), 2.4 * len(conds)))
for r, c in enumerate(conds):
    seg, img, vox = data[c]
    vol = np.isin(seg, [17, 53]).sum() * vox
    for j, y in enumerate(slices):
        a = ax[r, j]
        im = img[box[0]:box[1], y, box[2]:box[3]].T
        a.imshow(im, origin="lower", cmap="gray", vmin=0, vmax=np.percentile(img, 99.5))
        for labs, col in (([17, 53], "#e8590c"), ([18, 54], "#1c7ed6")):
            m = np.isin(seg[box[0]:box[1], y, box[2]:box[3]], labs).T
            if m.any():
                a.contour(m, levels=[0.5], colors=col, linewidths=0.8)
        a.set_xticks([]); a.set_yticks([])
        if j == 0:
            a.set_ylabel(c, fontsize=9)
        if j == 1:
            a.set_title(f"hippocampus {vol / 1000:.2f} mL ({100 * np.log(vol / v0):+.1f}%)", fontsize=8)
fig.suptitle(f"{tag}, {'FastSurfer 2.5.3' if tool == 'fs' else 'SynthSeg robust (FS 7.4.1)'}: "
             "hippocampus orange, amygdala blue; % vs first row", fontsize=9)
fig.tight_layout()
fig.savefig(out, dpi=100)
print("saved", out)
