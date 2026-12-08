"""Convert M4Raw T1 repetitions (ISMRMRD h5, reconstruction_rss) to NIfTI for segmentation.

Per subject writes five volumes: rep1, rep2, rep3 (single acquisitions), mean12 and mean123 (magnitude mean of
the RSS images; complex averaging from k-space would avoid the noise-floor bias of magnitude averaging and is not
done here). Geometry from the ISMRMRD header: 240 mm FOV on a 256 matrix (0.9375 mm in plane), 5 mm slices with
6 mm spacing (1 mm gap), so the slice axis gets 6 mm voxels. The header has no patient position, so the in-plane
and slice directions (FLIPS below) were fixed by looking at the orientation QC sheet, not derived.
Subjects are written as m4raw01.. in sorted order; the tag-to-file key stays local in key_local.tsv.

usage: python -I m4raw_to_nifti.py <m4raw raw/multicoil_val> <out dir> [flip_row flip_col flip_slice, each 0/1]
"""
import re
import sys
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
FLIPS = [int(v) for v in sys.argv[3:6]] if len(sys.argv) > 5 else [0, 0, 0]
out.mkdir(parents=True, exist_ok=True)
studies = sorted({p.name.split("_")[0] for p in src.glob("*_T101.h5")})


def geometry(h5):
    h = re.sub(r"\s+", " ", h5["ismrmrd_header"][()].decode())
    rs = re.search(r"<ns0:reconSpace>(.*?)</ns0:reconSpace>", h).group(1)
    mx = [float(v) for v in re.findall(r"<ns0:[xy]>([\d.]+)</ns0:[xy]>", rs)]  # matrix x, y, fov x, y
    spacing = float(re.search(r"<ns0:spacingBetweenSlices>([\d.]+)<", h).group(1))
    return mx[2] / mx[0], mx[3] / mx[1], spacing


key = ["tag\tstudy"]
for k, s in enumerate(studies):
    tag = f"m4raw{k + 1:02d}"
    files = [h5py.File(src / f"{s}_T10{i}.h5", "r") for i in (1, 2, 3)]
    dx, dy, dz = geometry(files[0])
    reps = np.stack([f["reconstruction_rss"][()] for f in files]).astype(np.float32)  # (3, slice, row, col)
    vols = {"rep1": reps[0], "rep2": reps[1], "rep3": reps[2], "mean12": reps[:2].mean(0), "mean123": reps.mean(0)}
    for name, v in vols.items():
        a = np.transpose(v, (2, 1, 0))  # -> (col, row, slice)
        if FLIPS[1]:
            a = a[::-1]
        if FLIPS[0]:
            a = a[:, ::-1]
        if FLIPS[2]:
            a = a[:, :, ::-1]
        aff = np.diag([dx, dy, dz, 1.0])
        aff[:3, 3] = -np.array(a.shape) / 2 * np.array([dx, dy, dz])
        img = nib.Nifti1Image(np.ascontiguousarray(a), aff)
        img.header.set_xyzt_units("mm")
        nib.save(img, out / f"{tag}_{name}.nii.gz")
    key.append(f"{tag}\t{s}")
    print(f"{tag}: {reps.shape[1]} slices, voxel {dx:.4f} x {dy:.4f} x {dz:.1f} mm")
(out / "key_local.tsv").write_text("\n".join(key) + "\n")
