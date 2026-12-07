"""Expected volume change from the distort2 displacement field, as an anchor independent of any segmenter.

distort2 (perturb_pilot.py) moves image content outward by d(r) = a * min(r, 120)^3, a = 2 / 100^3 mm^-2, r from the
head centre of mass. For a radial map the local volume factor is (1 + d'(r)) * (1 + d(r)/r)^2, i.e.
(1 + 3 a r^2)(1 + a r^2)^2 for r < 120 mm and (1 + d/r)^2 beyond. Averaging it over the voxels of a structure in the
UNPERTURBED segmentation gives the change a perfect segmenter should report. Compared here with SynthSeg and
FastSurfer (v1 inputs and, if present, clipped v2 inputs).

usage: python -I pilot_distortion_expected.py <MR-ART raw root> <seg dir v1> <out tsv> [seg dir v2]
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

raw, seg1, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
seg2 = Path(sys.argv[4]) if len(sys.argv) > 4 else None
A = 2.0 / 100.0 ** 3
LABELS = {"hippocampus": [17, 53], "amygdala": [18, 54], "thalamus": [10, 49], "putamen": [12, 51],
          "lateral ventricles": [4, 43], "cerebral cortex": [3, 42], "cerebral white matter": [2, 41]}
files = sorted(raw.glob("sub-*/anat/*_acq-standard_T1w.nii.gz"))[::30][:5]  # same selection as perturb_pilot.py


def factor(r):
    rc = np.minimum(r, 120.0)
    d = A * rc ** 3
    radial = np.where(r < 120.0, 1 + 3 * A * r ** 2, 1.0)
    return radial * (1 + d / np.maximum(r, 1e-6)) ** 2


def vol(seg_img, labs):
    s = np.asarray(seg_img.dataobj)
    return np.isin(s, labs).sum() * np.prod(seg_img.header.get_zooms()[:3])


rows = []
for k, f in enumerate(files):
    tag = f"pilot{k + 1:02d}"
    im = nib.load(f)
    x = im.get_fdata(dtype=np.float32)
    head = x > np.percentile(x, 60)
    c_world = im.affine @ np.r_[ndimage.center_of_mass(head), 1.0]
    sref = nib.load(seg1 / "out_ss" / f"{tag}_original_synthseg.nii.gz")
    s = np.asarray(sref.dataobj)
    for name, labs in LABELS.items():
        idx = np.argwhere(np.isin(s, labs))
        w = (sref.affine @ np.c_[idx, np.ones(len(idx))].T)[:3].T
        r = np.linalg.norm(w - c_world[:3], axis=1)
        exp = 100 * np.log(factor(r).mean())
        row = {"tag": tag, "structure": name, "expected %": exp, "mean r mm": r.mean()}
        v0 = vol(sref, labs)
        row["SynthSeg v1 %"] = 100 * np.log(vol(nib.load(seg1 / "out_ss" / f"{tag}_distort2_synthseg.nii.gz"), labs) / v0)
        for lab, base in (("FastSurfer v1 %", seg1), ("FastSurfer v2 clip0 %", seg2)):
            if base is None:
                continue
            p_o = seg1 / "out_fs" / f"{tag}_original" / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
            p_d = base / "out_fs" / f"{tag}_distort2" / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
            if p_o.exists() and p_d.exists():
                fl = labs if name != "cerebral cortex" else list(range(1000, 1036)) + list(range(2000, 2036))
                row[lab] = 100 * np.log(vol(nib.load(p_d), fl) / vol(nib.load(p_o), fl))
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(out, sep="\t", index=False, float_format="%.3f")
print(df.groupby("structure").median(numeric_only=True).round(2).to_string())
