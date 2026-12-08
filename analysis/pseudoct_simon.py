"""Pseudo-CT skull from a single T1w (Yaakub et al. 2023, sitiny/mr-to-pct) and comparison with the TissUnet skull label.

Second, independent skull method for the SIMON check. The network class is imported unchanged from the cloned
repository (utils/netdef.py, Apache-2.0); the authors' preprocessing (ANTs N4 + Otsu head mask) and patch inference
are re-implemented here with SimpleITK and numpy, because ANTsPy is blocked on this machine and the authors' module
imports MONAI symbols removed after MONAI 1.1. Inference follows utils/infer_funcs.py: HistogramNormalize(256 bins,
0..255), scale to [-1, 1], pad or crop to 256^3 with the minimum, axial patches 256x256x32 with step 2, averaged.
Input is reoriented to RAS and resampled to 1 mm, as the README asks.

Usage (all arguments required):
    python -I pseudoct_simon.py run <repo_dir> <weights.pth> <weights_sha256> <tiss_dir> <out_dir> <key> [<key> ...]
    python -I pseudoct_simon.py compare <tiss_dir> <out_dir> <hu_list> <bet_dir>
run writes <out_dir>/<key>_pct.nii.gz (on the TissUnet input grid) and timing.tsv; out_dir must not exist.
compare writes <out_dir>/compare.tsv and <out_dir>/pct_vs_tissunet.png. TissUnet labels: 4 = skull, 1 = brain.
bet_dir holds <key>/<key>_outskull_mask.nii.gz and _inskull_mask.nii.gz from FSL `bet -A`; BET skull = outskull minus
inskull. Every mask is compared with the TissUnet skull (reference only by convention, no CT exists).
"""
import hashlib
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import SimpleITK as sitk

SKULL, BRAIN = 4, 1
PATCH_Z, STEP_Z, SIDE = 32, 2, 256


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_sitk(img):
    """nibabel image -> SimpleITK float image with the same physical grid (RAS -> LPS)."""
    a = np.asarray(img.dataobj, np.float32)
    s = sitk.GetImageFromArray(np.transpose(a, (2, 1, 0)))
    aff = img.affine.copy()
    lps = np.diag([-1, -1, 1]) @ aff[:3, :3]
    sp = np.linalg.norm(lps, axis=0)
    s.SetSpacing(sp.tolist())
    s.SetDirection((lps / sp).flatten().tolist())
    s.SetOrigin((np.diag([-1, -1, 1]) @ aff[:3, 3]).tolist())
    return s


def from_sitk(s):
    a = np.transpose(sitk.GetArrayFromImage(s), (2, 1, 0))
    sp, d, o = np.array(s.GetSpacing()), np.array(s.GetDirection()).reshape(3, 3), np.array(s.GetOrigin())
    aff = np.eye(4)
    aff[:3, :3] = np.diag([-1, -1, 1]) @ d * sp
    aff[:3, 3] = np.diag([-1, -1, 1]) @ o
    return a, aff


def prep(t1):
    """RAS 1 mm grid, N4, head mask (Otsu 3 classes, dilate 2, smooth 3, > 0.5, largest component, filled)."""
    can = nib.as_closest_canonical(t1)
    s = to_sitk(can)
    size = [int(round(n * sp)) for n, sp in zip(s.GetSize(), s.GetSpacing())]
    s = sitk.Resample(s, size, sitk.Transform(), sitk.sitkLinear, s.GetOrigin(), (1.0, 1.0, 1.0), s.GetDirection(), 0.0)
    s = sitk.Clamp(s, lowerBound=0.0)
    head0 = sitk.OtsuThreshold(s, 0, 1, 200)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    small = sitk.Shrink(s, [4] * 3)
    n4.Execute(small, sitk.Shrink(head0, [4] * 3))
    bias = n4.GetLogBiasFieldAsImage(s)
    c = s / sitk.Exp(bias)
    lab = sitk.OtsuMultipleThresholds(c, numberOfThresholds=2)
    m = sitk.BinaryDilate(lab > 0, [2] * 3)
    m = sitk.SmoothingRecursiveGaussian(sitk.Cast(m, sitk.sitkFloat32), 3.0) > 0.5
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(m), sortByObjectSize=True) == 1
    m = sitk.BinaryFillhole(cc)
    out = sitk.Mask(c, m)
    return out, m


def infer(net, x, torch):
    """Patch inference as in utils/infer_funcs.py do_inference_3D (dims already 256x256 here)."""
    pad_val = x[5, 5, 5]
    xp = np.pad(x, ((0, 0), (0, 0), (0, PATCH_Z * 2)), constant_values=pad_val)
    y = np.zeros_like(xp)
    k = np.zeros_like(xp)
    z = 0
    with torch.no_grad():
        while z + PATCH_Z < xp.shape[2]:
            o = net(torch.from_numpy(xp[None, None, :, :, z:z + PATCH_Z].copy()))
            y[:, :, z:z + PATCH_Z] += o[0, 0].numpy()
            k[:, :, z:z + PATCH_Z] += 1
            z += STEP_Z
    return (y / k)[:, :, :x.shape[2]]


def pad_crop(a, shape, fill):
    out = np.full(shape, fill, a.dtype)
    src, dst = [], []
    for n, m in zip(a.shape, shape):
        if n >= m:
            s0 = (n - m) // 2
            src.append(slice(s0, s0 + m)), dst.append(slice(0, m))
        else:
            d0 = (m - n) // 2
            src.append(slice(0, n)), dst.append(slice(d0, d0 + n))
    out[tuple(dst)] = a[tuple(src)]
    return out


def run(repo, weights, want_sha, tiss, out, *keys):
    import torch
    from monai.transforms import HistogramNormalize, ScaleIntensity
    sys.path.insert(0, repo)
    from utils.netdef import ShuffleUNet  # noqa: E402

    got = sha256(weights)
    if got != want_sha:
        raise ValueError(f"weights sha256 {got} != {want_sha}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    net = ShuffleUNet(dimensions=3, in_channels=1, out_channels=1, channels=(32, 64, 128, 256, 512),
                      strides=(2, 2, 2, 2), kernel_size=3, up_kernel_size=3, num_res_units=2)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    net.eval()
    rows = []
    for key in keys:
        t0 = time.time()
        t1 = nib.load(Path(tiss) / "in" / f"{key}_0000.nii.gz")
        s, m = prep(t1)
        a, aff = from_sitk(s)
        x = HistogramNormalize(num_bins=256, min=0, max=255)(a[None])
        x = np.asarray(ScaleIntensity(minv=-1.0, maxv=1.0)(x))[0].astype(np.float32)
        x = pad_crop(x, (SIDE,) * 3, x.min())
        t_prep = time.time() - t0
        y = pad_crop(infer(net, x, torch), a.shape, np.float32(-1000))  # ResizeWithPadOrCrop back
        pct = sitk.GetImageFromArray(np.transpose(y.astype(np.float32), (2, 1, 0)))
        pct.CopyInformation(s)
        ref = to_sitk(t1)  # TissUnet grid
        back = sitk.Resample(pct, ref, sitk.Transform(), sitk.sitkLinear, -1000.0)
        b, baff = from_sitk(back)
        if not np.allclose(baff, t1.affine, atol=1e-3):
            raise ValueError(f"{key}: grid round trip failed")
        nib.save(nib.Nifti1Image(b.astype(np.float32), t1.affine), out / f"{key}_pct.nii.gz")
        rows.append(dict(key=key, prep_s=t_prep, total_s=time.time() - t0, head_vox=int(sitk.GetArrayFromImage(m).sum()),
                         pct_min=float(y.min()), pct_p50_head=float(np.median(y[np.transpose(sitk.GetArrayFromImage(m), (2, 1, 0)) > 0])),
                         pct_max=float(y.max())))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "timing.tsv", sep="\t", index=False, float_format="%.2f")


def compare(tiss, out, hu_list, bet_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, tiss = Path(out), Path(tiss)
    hus = [float(v) for v in hu_list.split(",")]
    keys = sorted(p.name[:-11] for p in out.glob("*_pct.nii.gz"))
    rows = []
    fig, ax = plt.subplots(len(keys), 4, figsize=(28, 7 * len(keys)), squeeze=False)
    for r, key in enumerate(keys):
        t1 = nib.as_closest_canonical(nib.load(tiss / "in" / f"{key}_0000.nii.gz"))
        lab = np.asarray(nib.as_closest_canonical(nib.load(tiss / "out" / f"{key}.nii.gz")).dataobj)
        pct = np.asarray(nib.as_closest_canonical(nib.load(out / f"{key}_pct.nii.gz")).dataobj, np.float32)
        bm = lambda n: np.asarray(nib.as_closest_canonical(nib.load(Path(bet_dir) / key / f"{key}_{n}_mask.nii.gz")).dataobj) > 0
        bet = bm("outskull") & ~bm("inskull")
        h = np.array(t1.header.get_zooms()[:3])
        vml = np.prod(h) / 1000
        sk, br = lab == SKULL, lab == BRAIN
        zc = int(np.argwhere(br)[:, 2].mean())
        up = np.zeros(lab.shape, bool)
        up[:, :, zc:] = True
        for hu, b in [(hu, pct > hu) for hu in hus] + [(-1.0, bet)]:  # hu -1 marks the BET row
            for reg, R in (("whole", np.ones_like(up)), ("upper", up)):
                A, B = sk & R, b & R
                rows.append(dict(key=key, hu=hu, region=reg, tiss_ml=A.sum() * vml, pct_ml=B.sum() * vml,
                                 dice=2 * (A & B).sum() / max(A.sum() + B.sum(), 1),
                                 tiss_covered=(A & B).sum() / max(A.sum(), 1), pct_inside_tiss=(A & B).sum() / max(B.sum(), 1),
                                 pct_in_brain=(b & br & R).sum() / max(B.sum(), 1)))
        rows.append(dict(key=key, hu=np.nan, region="upper", tiss_ml=(sk & up).sum() * vml,
                         pct_p50_in_tiss_skull=float(np.median(pct[sk & up])), pct_p50_in_brain=float(np.median(pct[br]))))
        a = np.asarray(t1.dataobj, np.float32)
        a = a / np.percentile(a[br], 99)
        thr = hus[len(hus) // 2]
        c = np.argwhere(br).mean(0).round().astype(int)
        for j, (f, title) in enumerate(((lambda v: v[:, c[1]].T, "coronal"), (lambda v: v[c[0] + int(20 / h[0])].T, "sagittal +20 mm"))):
            q = ax[r, j]
            q.imshow(f(a), cmap="gray", origin="lower", vmin=0, vmax=1)
            q.contour(f(sk).astype(float), [.5], colors="#00e5ff", linewidths=1.5)
            q.contour(f(pct > thr).astype(float), [.5], colors="#ffb703", linewidths=1.5)
            q.contour(f(bet).astype(float), [.5], colors="#ff4fd8", linewidths=1.5)
            q.set_title(f"{key} T1, {title}: cyan TissUnet, orange pCT > {thr:.0f} HU, magenta BET", fontsize=14), q.axis("off")
            q = ax[r, j + 2]
            q.imshow(f(pct), cmap="gray", origin="lower", vmin=-200, vmax=1500)
            q.set_title(f"{key} pseudo-CT, {title} (window -200..1500 HU)", fontsize=14), q.axis("off")
    fig.tight_layout()
    fig.savefig(out / "pct_vs_tissunet.png", dpi=50)
    plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out / "compare.tsv", sep="\t", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "compare"):
        sys.exit(__doc__)
    if sys.argv[1] == "run" and len(sys.argv) >= 8:
        run(*sys.argv[2:])
    elif sys.argv[1] == "compare" and len(sys.argv) == 6:
        compare(*sys.argv[2:])
    else:
        sys.exit(__doc__)
