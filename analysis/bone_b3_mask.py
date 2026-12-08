"""B3 candidate bone mask: dark T1 band between the brain and the first bright layer, along outward rays.

T1 cannot separate cortical bone from CSF and dura (all dark), so the band is "dark layer", not bone proper.
Rays without a dark start or without a sustained bright outer layer are dropped and counted, never filled.

Usage (all arguments required):
    python -I bone_b3_mask.py <files_dir> <out_dir> <dark_rel> <bright_rel> <max_band_mm> <dilate_mm> <key> [<key> ...]
Intensities are relative to the brain median. Writes b3_stats.tsv, <key>_b3.npz and <key>_b3.png. out_dir must not exist.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi

STEP = 0.4  # mm along a ray


def load(files_dir, key):
    o = nib.as_closest_canonical(nib.load(Path(files_dir) / f"{key}_orig.mgz"))
    s = nib.as_closest_canonical(nib.load(Path(files_dir) / f"{key}_aparcDKT+aseg.mgz"))
    if o.shape != s.shape or not np.allclose(o.affine, s.affine, atol=1e-3):
        raise ValueError(f"{key}: grids differ")
    return np.asarray(o.dataobj, np.float32), np.asarray(s.dataobj) > 0, float(o.header.get_zooms()[0])  # RAS axes


def build(a, seg, h, dark, bright, max_band, dil):
    st = ndi.generate_binary_structure(3, 1)
    it = lambda mm: max(1, int(round(mm / h)))
    brain = ndi.binary_fill_holes(ndi.binary_closing(seg, st, iterations=it(5)))
    sm = a / np.median(a[seg])
    d = ndi.distance_transform_edt(~brain, sampling=h) - ndi.distance_transform_edt(brain, sampling=h)
    g = np.stack(np.gradient(ndi.gaussian_filter(d, 2 / h), h), -1)
    surf = brain & ~ndi.binary_erosion(brain, st)
    p = np.argwhere(surf)
    p = p[p[:, 2] > np.argwhere(brain)[:, 2].mean()]  # above the brain centre
    n = g[tuple(p.T)]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
    t = np.arange(0.4, max_band + 6, STEP)
    Q = p[:, None] + n[:, None] * t[None, :, None] / h
    P = np.moveaxis(Q, -1, 0)
    V = ndi.map_coordinates(sm, P, order=1, mode="constant")
    run = int(round(1.2 / STEP))
    D = ndi.minimum_filter1d((V < dark).astype(np.int8), run, axis=1, origin=-(run // 2)) > 0  # dark for 1.2 mm onwards
    has_d = D[:, t < 12].any(1)
    i0 = D.argmax(1)
    Br = ndi.minimum_filter1d((V > bright).astype(np.int8), run, axis=1, origin=-(run // 2)) > 0
    after = np.arange(len(t))[None] > i0[:, None]
    Bq = Br & after
    has_b = Bq.any(1)
    i1 = Bq.argmax(1)
    thick = t[i1] - t[i0]
    ok = has_d & has_b & (thick <= max_band)
    mask = np.zeros(a.shape, bool)
    inside = (np.arange(len(t))[None] >= i0[:, None]) & (np.arange(len(t))[None] < i1[:, None]) & ok[:, None]
    idx = np.round(Q[inside]).astype(int)
    idx = idx[((idx >= 0) & (idx < np.array(a.shape))).all(1)]
    mask[tuple(idx.T)] = True
    band = ndi.binary_closing(mask, st, iterations=1) & ~brain
    b3 = (ndi.distance_transform_edt(~band, sampling=h) <= dil) & ~brain
    rec = dict(voxel_mm=h, rays=len(p), no_dark=(~has_d).mean(), no_bright=(has_d & ~has_b).mean(),
               too_thick=(has_d & has_b & (thick > max_band)).mean(), valid=ok.mean(),
               start_p50=np.median(t[i0][ok]), thick_p5=np.percentile(thick[ok], 5), thick_p50=np.median(thick[ok]),
               thick_p95=np.percentile(thick[ok], 95), band_vox=int(band.sum()), b3_vox=int(b3.sum()))
    for nm, m in (("band", band), ("b3", b3)):
        v = sm[m]
        rec.update({nm + "_dark": (v < .3).mean(), nm + "_mid": ((v >= .3) & (v < .6)).mean(), nm + "_bright": (v >= .6).mean()})
    return brain, sm, band, b3, rec


def sheet(key, sm, brain, band, b3, h, rec, path):
    c = np.argwhere(brain).mean(0).round().astype(int)
    k = lambda mm: int(mm / h)
    e = np.argwhere(brain & (np.arange(brain.shape[2])[None, None] > c[2]))
    lo, hi = e.min(0), e.max(0)
    fig, ax = plt.subplots(2, 4, figsize=(34, 17))

    def draw(q, f, x, y, title):
        sl = lambda v: f(v).T
        q.imshow(sl(sm), cmap="gray", origin="lower", vmin=0, vmax=0.9, interpolation="nearest")
        for m, col in ((brain, "#70e000"), (band, "#ffb703"), (b3, "#00e5ff")):
            if sl(m).any():
                q.contour(sl(m).astype(float), [.5], colors=col, linewidths=2)
        q.set_xlim(*x), q.set_ylim(*y), q.axis("off"), q.set_title(title, fontsize=24)

    w = k(60)
    L, R, T = (lo[0] - k(22), lo[0] - k(22) + w), (hi[0] + k(22) - w, hi[0] + k(22)), (hi[2] + k(22) - w, hi[2] + k(22))
    Z = (c[2] - k(8), c[2] - k(8) + w)
    for j, mm in enumerate((-30, 30)):
        y = c[1] + k(mm)
        draw(ax[j, 0], lambda v, y=y: v[:, y], L, Z, f"left, coronal {mm:+d} mm")
        draw(ax[j, 1], lambda v, y=y: v[:, y], R, Z, f"right, coronal {mm:+d} mm")
    y = c[1]
    draw(ax[0, 2], lambda v: v[:, y], (c[0] - w // 2, c[0] + w // 2), T, "vertex, coronal 0")
    draw(ax[1, 2], lambda v: v[c[0] + k(20)], (hi[1] + k(22) - w, hi[1] + k(22)), Z, "front, sagittal +20 mm")
    draw(ax[0, 3], lambda v: v[c[0] + k(20)], (lo[1] - k(22), lo[1] - k(22) + w), Z, "back, sagittal +20 mm")
    draw(ax[1, 3], lambda v: v[:, :, c[2] + k(25)], (lo[0] - k(22), hi[0] + k(22)), (lo[1] - k(22), hi[1] + k(22)), "axial +25 mm")
    fig.suptitle(f"{key}: green brain, orange dark band, cyan B3 | valid rays {rec['valid']:.2f}, "
                 f"band p50 {rec['thick_p50']:.1f} mm, bright in B3 {rec['b3_bright']:.2f}", fontsize=24)
    fig.tight_layout()
    fig.savefig(path, dpi=45)
    plt.close(fig)


def main(files_dir, out, dark, bright, max_band, dil, *keys):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for key in keys:
        a, seg, h = load(files_dir, key)
        brain, sm, band, b3, rec = build(a, seg, h, float(dark), float(bright), float(max_band), float(dil))
        np.savez_compressed(out / f"{key}_b3.npz", band=band, b3=b3, brain=brain)
        sheet(key, sm, brain, band, b3, h, rec, out / f"{key}_b3.png")
        rows.append(dict(key=key, **rec))
        print({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "b3_stats.tsv", sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    if len(sys.argv) < 8:
        sys.exit(__doc__)
    main(*sys.argv[1:])
