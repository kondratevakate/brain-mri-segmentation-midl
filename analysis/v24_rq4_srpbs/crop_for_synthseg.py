"""Crop the air around the head before SynthSeg (memory), keeping voxel values and world coordinates.

Why: SynthSeg 2.0 --parc holds its posteriors on the whole 1 mm image. On SRPBS images up to 240 x 256 x 256 mm
it peaked above the 16 GB WSL cap and aborted with std::bad_alloc in the smoke test (2026-12-10, 8 and 4 threads);
the SIMON images (180 x 256 x 256) peaked at 12-15 GB. Cropping only removes background voxels: the box is the
bounding box of a head mask (Otsu threshold of the 2 mm-smoothed image, largest connected component), widened by
`margin_mm` on every side and clipped to the image. Voxel values are copied unchanged and the affine is shifted, so world coordinates and voxel
size are those of the original image (nibabel slicer). SynthSeg flags are unchanged.
The effect of the crop on SynthSeg volumes is measured on scans that fit uncropped (rq4_srpbs_result.md).

usage:
  python -I crop_for_synthseg.py crop <in.nii.gz> <out.nii.gz> <margin_mm>
  python -I crop_for_synthseg.py batch <cases.tsv> <out dir> <wsl prefix of out dir> <margin_mm>
       writes <out dir>/<case>.nii.gz for every case and <out dir>/cases_cropped.tsv (LF, same case ids)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def head_mask(data: np.ndarray, zooms) -> np.ndarray:
    """Largest connected component above the Otsu threshold of the image smoothed with a 2 mm Gaussian.
    (A plain intensity threshold kept the whole field of view at three sites: noise above 5-10 % of p99.)"""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(data.astype(np.float32), 2.0 / np.asarray(zooms, dtype=float))
    lab, n = ndi.label(s > threshold_otsu(s))
    if n == 0:
        raise ValueError("empty head mask")
    return lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def crop_box(data: np.ndarray, zooms, margin_mm: float) -> tuple[slice, ...]:
    if margin_mm < 0:
        raise ValueError("margin_mm >= 0")
    idx = np.argwhere(head_mask(data, zooms))
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    out = []
    for ax in range(3):
        m = int(np.ceil(margin_mm / float(zooms[ax])))
        out.append(slice(max(int(lo[ax]) - m, 0), min(int(hi[ax]) + m + 1, data.shape[ax])))
    return tuple(out)


def crop(src: Path, dst: Path, margin_mm: float) -> dict:
    img = nib.load(str(src))
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3:
        raise ValueError("expected a 3D image")
    box = crop_box(data, img.header.get_zooms()[:3], margin_mm)
    out = img.slicer[box]
    nib.save(out, str(dst))
    return {"shape_in": list(img.shape), "shape_out": list(out.shape),
            "voxel_fraction_kept": float(np.prod(out.shape) / np.prod(img.shape))}


def win_path(wsl: str) -> Path:
    if not wsl.startswith("/mnt/"):
        raise ValueError("expected a /mnt/<drive>/ path")
    return Path(f"{wsl[5].upper()}:/{wsl[7:]}")


def batch(cases: Path, out: Path, prefix: str, margin_mm: float) -> None:
    if not prefix.startswith("/") or ":" in prefix:
        raise ValueError("WSL prefix must be a POSIX path (under Git Bash set MSYS_NO_PATHCONV=1)")
    out.mkdir(parents=True, exist_ok=True)
    lines, kept = [], []
    for ln in cases.read_text().splitlines():
        if not ln.strip():
            continue
        cid, wsl = ln.split(" ", 1)
        dst = out / f"{cid}.nii.gz"
        info = crop(win_path(wsl), dst, margin_mm) if not dst.exists() else None
        if info:
            kept.append(info["voxel_fraction_kept"])
        lines.append(f"{cid} {prefix.rstrip('/')}/{cid}.nii.gz\n")
    with open(out / "cases_cropped.tsv", "w", newline="\n") as f:
        f.write("".join(lines))
    (out / "crop_summary.json").write_text(json.dumps(
        {"n": len(lines), "rule": "Otsu head mask, largest component, box + margin", "margin_mm": margin_mm,
         "voxel_fraction_kept_min_median_max": [float(np.min(kept)), float(np.median(kept)), float(np.max(kept))]
         if kept else None}, indent=1))
    print(f"{len(lines)} cases; kept fraction median {np.median(kept) if kept else 'n/a'}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "crop":
        print(json.dumps(crop(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))))
    elif len(sys.argv) == 6 and sys.argv[1] == "batch":
        batch(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], float(sys.argv[5]))
    else:
        sys.exit(__doc__)
