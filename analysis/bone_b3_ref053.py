"""B3 reference mask v2 on one session: ray band kept only where neighboring rays agree; threshold sensitivity.

Rays are those of bone_b3_mask.py. A ray is kept when its band start and end are both within <tol_mm> of the
median of its valid neighbors within <radius_mm> on the brain surface, and at least half of the neighbors are valid.
Rejected rays are dropped, never filled.

Usage (all arguments required):
    python -I bone_b3_ref053.py <files_dir> <out_dir> <key> <dark_list> <bright> <max_band_mm> <dilate_mm> <radius_mm> <tol_mm>
dark_list is comma separated; its first value is the primary. Writes ref_stats.tsv, <key>_b3v2.npz, two QC sheets.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from bone_b3_mask import STEP, load  # noqa: E402


def geometry(a, seg, h, max_band):
    st = ndi.generate_binary_structure(3, 1)
    brain = ndi.binary_fill_holes(ndi.binary_closing(seg, st, iterations=max(1, round(5 / h))))
    sm = a / np.median(a[seg])
    d = ndi.distance_transform_edt(~brain, sampling=h) - ndi.distance_transform_edt(brain, sampling=h)
    g = np.stack(np.gradient(ndi.gaussian_filter(d, 2 / h), h), -1)
    p = np.argwhere(brain & ~ndi.binary_erosion(brain, st))
    p = p[p[:, 2] > np.argwhere(brain)[:, 2].mean()]
    n = g[tuple(p.T)]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
    t = np.arange(0.4, max_band + 6, STEP)
    Q = p[:, None] + n[:, None] * t[None, :, None] / h
    V = ndi.map_coordinates(sm, np.moveaxis(Q, -1, 0), order=1, mode="constant")
    return brain, sm, p, t, Q, V


def band_rays(V, t, dark, bright, max_band):
    run = int(round(1.2 / STEP))
    f = lambda x: ndi.minimum_filter1d(x.astype(np.int8), run, axis=1, origin=-(run // 2)) > 0
    D, B = f(V < dark), f(V > bright)
    i0 = D.argmax(1)
    B &= np.arange(len(t))[None] > i0[:, None]
    i1 = B.argmax(1)
    ok = D[:, t < 12].any(1) & B.any(1) & (t[i1] - t[i0] <= max_band)
    return i0, i1, ok


def consistent(p, h, s, e, ok, radius, tol):
    keep = np.zeros(len(p), bool)
    for i, nb in enumerate(cKDTree(p * h).query_ball_point(p * h, radius)):
        if ok[i]:
            nb = np.asarray(nb)
            v = nb[ok[nb]]
            if len(v) >= len(nb) / 2:
                keep[i] = abs(s[i] - np.median(s[v])) <= tol and abs(e[i] - np.median(e[v])) <= tol
    return keep


def rasterise(shape, Q, i0, i1, keep, brain, h, dil):
    m = np.zeros(shape, bool)
    k = np.arange(Q.shape[1])[None]
    idx = np.round(Q[(k >= i0[:, None]) & (k < i1[:, None]) & keep[:, None]]).astype(int)
    idx = idx[((idx >= 0) & (idx < np.array(shape))).all(1)]
    m[tuple(idx.T)] = True
    band = ndi.binary_closing(m, ndi.generate_binary_structure(3, 1), iterations=1) & ~brain
    return band, (ndi.distance_transform_edt(~band, sampling=h) <= dil) & ~brain


def sheets(key, sm, brain, band, b3, h, out):
    up = np.argwhere(brain)[:, 2].mean()
    e = np.argwhere(brain & (np.arange(brain.shape[2])[None, None] > up))
    lo, hi = e.min(0) - int(22 / h), e.max(0) + int(22 / h)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, np.array(sm.shape) - 1)

    def panel(q, f, x, y, title):
        sl = lambda v: f(v).T
        q.imshow(sl(sm), cmap="gray", origin="lower", vmin=0, vmax=0.9, interpolation="nearest")
        for m, c in ((brain, "#70e000"), (band, "#ffb703"), (b3, "#00e5ff")):
            if sl(m).any():
                q.contour(sl(m).astype(float), [.5], colors=c, linewidths=1.5)
        q.set_xlim(*x), q.set_ylim(*y), q.axis("off"), q.set_title(title, fontsize=18)

    fig, ax = plt.subplots(3, 4, figsize=(34, 21))
    for q, y in zip(ax.flat, np.linspace(lo[1] + 28 / h, hi[1] - 28 / h, 12).astype(int)):
        panel(q, lambda v: v[:, y], (lo[0], hi[0]), (up - 10, hi[2]), f"{key} coronal slice {y}")
    fig.tight_layout(), fig.savefig(out / f"{key}_coronal.png", dpi=48), plt.close(fig)
    fig, ax = plt.subplots(2, 4, figsize=(34, 18))
    for q, x in zip(ax[0], np.linspace(lo[0] + 40 / h, hi[0] - 40 / h, 4).astype(int)):
        panel(q, lambda v: v[x], (lo[1], hi[1]), (up - 10, hi[2]), f"sagittal slice {x}")
    for q, z in zip(ax[1], np.linspace(up + 8 / h, hi[2] - 34 / h, 4).astype(int)):
        panel(q, lambda v: v[:, :, z], (lo[0], hi[0]), (lo[1], hi[1]), f"axial slice {z}")
    fig.tight_layout(), fig.savefig(out / f"{key}_sagittal_axial.png", dpi=48), plt.close(fig)


def main(files_dir, out, key, darks, bright, max_band, dil, radius, tol):
    bright, max_band, dil, radius, tol = map(float, (bright, max_band, dil, radius, tol))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    a, seg, h = load(files_dir, key)
    brain, sm, p, t, Q, V = geometry(a, seg, h, max_band)
    rows, first = [], None
    for dark in map(float, darks.split(",")):
        i0, i1, ok = band_rays(V, t, dark, bright, max_band)
        keep = consistent(p, h, t[i0], t[i1], ok, radius, tol)
        band, b3 = rasterise(a.shape, Q, i0, i1, keep, brain, h, dil)
        lab, n = ndi.label(band)
        big = np.bincount(lab.ravel())[1:].max() / band.sum()
        rel = (p - p.mean(0)) * h
        front, top = rel[:, 1] > 35, p[:, 2] > np.percentile(p[:, 2], 85)
        v = sm[b3]
        rec = dict(dark=dark, rays=len(p), found=ok.mean(), kept=keep.mean(), kept_front=keep[front].mean(), kept_top=keep[top].mean(),
                   kept_left=keep[rel[:, 0] < -40].mean(), kept_right=keep[rel[:, 0] > 40].mean(), kept_back=keep[rel[:, 1] < -50].mean(),
                   start_p50=np.median(t[i0][keep]), thick_p50=np.median((t[i1] - t[i0])[keep]), components=n, largest=big,
                   b3_vox=int(b3.sum()), b3_dark=(v < .3).mean(), b3_mid=((v >= .3) & (v < .6)).mean(), b3_bright=(v >= .6).mean(), dice_to_primary=1.0)
        if first is None:
            first = b3
            np.savez_compressed(out / f"{key}_b3v2.npz", band=band, b3=b3, brain=brain)
            sheets(key, sm, brain, band, b3, h, out)
        else:
            rec["dice_to_primary"] = 2 * (b3 & first).sum() / (b3.sum() + first.sum())
        rows.append(rec)
        print({k: round(float(x), 3) for k, x in rec.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "ref_stats.tsv", sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    if len(sys.argv) != 10:
        sys.exit(__doc__)
    main(*sys.argv[1:])
