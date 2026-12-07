"""Physics-simulation pilot: perturb MR-ART still T1 scans one error source at a time.

Conditions (each applied alone to the original image):
  shift05      half-voxel shift on every axis through the same cubic interpolation (method floor control;
               physically a 0.87 mm translation, so any volume change is method, not anatomy)
  noise2       Rician noise, sigma = 2% of the 95th percentile of head intensity
  noise5       Rician noise, sigma = 5%
  bias20       smooth multiplicative field (linear + quadratic in x, y, z), range about +/-20%
  distort2     radial gradient-nonlinearity-like displacement d = 2 mm * (min(r, 120 mm) / 100 mm)^3, outward
Magnitudes are my assumptions for a pilot, not measured scanner values; calibrate later against phantom data
(Nanayakkara 2022 geometric phantom; NIST T1 phantom). Seeds fixed. Outputs NIfTI, same header as input.

usage: python -I perturb_pilot.py <MR-ART raw root> <out dir> [n_subjects=5] [clip0]
  clip0: set negative intensities to 0 before saving (v2, 2026-12-03). The cubic-spline resampling in shift05 and
  distort2 undershoots at sharp edges and produced values down to -205 (v1); a magnitude image from a scanner is
  never negative, and FastSurfer's intensity conform reacted to them (hippocampus +3.6 to +7.7% on the shift
  control). v1 stays as it was.
Subjects: every 30th sorted still scan, so the choice is fixed and not by image appearance.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
CLIP0 = len(sys.argv) > 4 and sys.argv[4] == "clip0"
files = sorted(raw.glob("sub-*/anat/*_acq-standard_T1w.nii.gz"))[::30][:n]
out.mkdir(parents=True, exist_ok=True)


def resample(img, disp_vox):
    grid = np.indices(img.shape, dtype=np.float32)
    coords = grid - disp_vox  # pull-back sampling
    return ndimage.map_coordinates(img, coords, order=3, mode="nearest")


for k, f in enumerate(files):
    im = nib.load(f)
    x = im.get_fdata(dtype=np.float32)
    zooms = np.array(im.header.get_zooms()[:3])
    head = x > np.percentile(x, 60)
    p95 = np.percentile(x[head], 95)
    c = np.array(ndimage.center_of_mass(head))
    rng = np.random.default_rng(1000 + k)
    tag = f"pilot{k+1:02d}"  # no participant id in output names
    conds = {}
    # interpolation control: half-voxel shift along every axis. A zero displacement was tried first and gave
    # an exact copy (cubic spline reproduces the grid), so it controlled nothing.
    conds["shift05"] = resample(x, np.full((3,) + x.shape, 0.5, np.float32))
    for s in (2, 5):
        sd = s / 100 * p95
        conds[f"noise{s}"] = np.sqrt((x + rng.normal(0, sd, x.shape)) ** 2 + rng.normal(0, sd, x.shape) ** 2)
    g = (np.indices(x.shape, dtype=np.float32) - c[:, None, None, None]) * zooms[:, None, None, None]  # mm
    u = g / 100.0
    field = 1 + 0.08 * u[0] - 0.06 * u[1] + 0.05 * u[2] + 0.06 * (u[0] ** 2 - u[2] ** 2)
    field = 1 + (field - 1) * (0.2 / np.abs(field[head] - 1).max())
    conds["bias20"] = x * field
    r = np.sqrt((g ** 2).sum(0)) + 1e-6
    # outward displacement in mm; saturates beyond 120 mm so the neck (inside the 256 mm FOV) is not
    # pushed by 12-16 mm, which the first run of this pilot did
    dmm = 2.0 * (np.minimum(r, 120.0) / 100.0) ** 3
    disp = dmm * g / r / zooms[:, None, None, None]
    conds["distort2"] = resample(x, disp.astype(np.float32))
    for name, arr in conds.items():
        if CLIP0:
            arr = np.maximum(arr, 0)
        nib.save(nib.Nifti1Image(arr.astype(np.float32), im.affine, im.header), out / f"{tag}_{name}.nii.gz")
    nib.save(nib.Nifti1Image(x, im.affine, im.header), out / f"{tag}_original.nii.gz")
    print(f"{tag}: done; max distortion inside head {dmm[head].max():.2f} mm; bias range "
          f"{100*(field[head].min()-1):.0f}% to {100*(field[head].max()-1):.0f}%")
# key file mapping pilot tags to source files stays local, not printed
(out / "pilot_key_local.tsv").write_text("tag\tsource\n" + "".join(
    f"pilot{k+1:02d}\t{f.name}\n" for k, f in enumerate(files)))
