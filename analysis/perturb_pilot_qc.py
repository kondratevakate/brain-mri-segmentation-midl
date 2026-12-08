"""QC sheet for perturb_pilot.py: one pilot subject, each condition and its difference to the original.
Rows: coronal image, coronal difference, axial image, axial difference. Slices through the head centre
of mass (coronal) and 40% of head height (axial, temporal lobes). Differences share one colour scale.
usage: python -I perturb_pilot_qc.py <pilot dir> <tag> <out.png>
"""
import sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d, tag, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
names = ["original", "shift05", "noise2", "noise5", "bias20", "distort2"]
v = {n: nib.as_closest_canonical(nib.load(d / f"{tag}_{n}.nii.gz")).get_fdata(dtype=np.float32) for n in names}
o = v["original"]
head = o > np.percentile(o, 60)
c = np.round(ndimage.center_of_mass(head)).astype(int)
zs = np.where(head.any((0, 1)))[0]
z = int(zs.min() + 0.55 * (zs.max() - zs.min()))
vm = np.percentile(o[head], 99.5)
dm = 0.15 * vm
fig, ax = plt.subplots(4, len(names), figsize=(2.3 * len(names), 9.6))
for j, n in enumerate(names):
    cor, ax_ = v[n][:, c[1], :], v[n][:, :, z]
    dcor, dax = cor - o[:, c[1], :], ax_ - o[:, :, z]
    for i, (img, cm, lo, hi) in enumerate([(cor, "gray", 0, vm), (dcor, "RdBu_r", -dm, dm),
                                           (ax_, "gray", 0, vm), (dax, "RdBu_r", -dm, dm)]):
        a = ax[i, j]; a.imshow(np.rot90(img), cmap=cm, vmin=lo, vmax=hi); a.set_xticks([]); a.set_yticks([])
        if i == 0: a.set_title(n, fontsize=10)
for i, lab in enumerate(["coronal", "coronal: minus original", "axial", "axial: minus original"]):
    ax[i, 0].set_ylabel(lab, fontsize=9)
fig.suptitle(f"MR-ART still scan, {tag}: one error source at a time (difference scale +/-15% of bright tissue)", fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=95); print("saved", out)
