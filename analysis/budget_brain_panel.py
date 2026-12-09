"""Brain panel of the budget main figure: per-region error heatmap on one person's segmentation (exploratory).

The brain is the FastSurfer DKT label map of ON-Harmony sub-03286, last session (no MNI template exists in the
pipeline). Each hemisphere surface is one smoothed mesh (mesh code from extension_render_budget3d_v6); every
face takes the DKT cortical label nearest to it, so region borders are those of this one person. Faces more
than MEDIAL_MM from any cortical label (medial wall cut, corpus callosum) are drawn neutral gray. Deep
structures are separate meshes. Color = median over datasets of the per-dataset within-person SD
(budget_region_sd.py); regions without a value are gray.

Imported by budget_main_figure.py (--mode full); not run on its own.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from numba import njit
from scipy import ndimage as ndi

from extension_render_budget3d_v6 import camera, downsample, mesh, phong, vertex_normals

# One hue (violet), light to dark: magnitude. Violet is not used by any error source in the bar panels.
# v0.7 (2026-12-09, Kate): back to the violet of 3b6d450 (the blue-grey of 6ae2632 is withdrawn); the 3D render
# (extension_render_budget3d_v7) imports this map, so the brain strip and the render share one colour scale hue.
CMAP = LinearSegmentedColormap.from_list("violet", ["#ece8fc", "#bcaff3", "#8a74ea", "#5a3fc9", "#2c1c6e"])
NODATA = np.array([0.80, 0.80, 0.80])
WALL = np.array([0.93, 0.93, 0.93])
MEDIAL_MM = 3.0
HEMI = {"lh": dict(wm=2, ctx=range(1002, 1036), sub=[4, 5, 10, 11, 12, 13, 17, 18, 26, 28, 31], name="Left"),
        "rh": dict(wm=41, ctx=range(2002, 2036), sub=[43, 44, 49, 50, 51, 52, 53, 54, 58, 60, 63], name="Right")}
DEEP = {  # left-hemisphere deep structures drawn in the deep view: label id -> region name in the SD table
    10: "Left-Thalamus", 11: "Left-Caudate", 12: "Left-Putamen", 13: "Left-Pallidum",
    17: "Left-Hippocampus", 18: "Left-Amygdala", 4: "Left-Lateral-Ventricle"}
DEEP_SHORT = {10: "Thal", 11: "Caud", 12: "Put", 13: "Pall", 17: "Hipp", 18: "Amyg", 4: "LV"}
# Label offsets (fraction of the cropped deep view: dx of width, dy of height) for structures whose projected
# centroids sit too close to a neighbour's (putamen and pallidum overlap in this view; LV sits on the thalamus).
# An offset label gets a thin leader line to its centroid.
DEEP_LABEL_OFFSET = {12: (-0.17, -0.06), 13: (-0.17, 0.08), 4: (0.07, -0.10)}
# Print-size strip (paper=True): 7 pt labels are larger relative to the view, so amygdala and hippocampus are
# pulled apart as well.
DEEP_LABEL_OFFSET_PAPER = {**DEEP_LABEL_OFFSET, 18: (-0.13, 0.10), 17: (0.12, 0.10), 11: (-0.03, -0.12),
                           4: (0.12, -0.12)}


@njit(cache=True)
def _raster_id(xy, z, nrm, faces, zbuf, nbuf, fbuf):
    """Z-buffer one mesh; keeps the nearest face id and its interpolated normal."""
    h, w = zbuf.shape
    for t in range(faces.shape[0]):
        a, b, c = faces[t, 0], faces[t, 1], faces[t, 2]
        x0, y0, x1, y1, x2, y2 = xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1], xy[c, 0], xy[c, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        xmin = max(int(np.floor(min(x0, x1, x2))), 0)
        xmax = min(int(np.ceil(max(x0, x1, x2))), w - 1)
        ymin = max(int(np.floor(min(y0, y1, y2))), 0)
        ymax = min(int(np.ceil(max(y0, y1, y2))), h - 1)
        for py in range(ymin, ymax + 1):
            for px in range(xmin, xmax + 1):
                sx, sy = px + 0.5, py + 0.5
                w0 = ((x1 - sx) * (y2 - sy) - (x2 - sx) * (y1 - sy)) / area
                w1 = ((x2 - sx) * (y0 - sy) - (x0 - sx) * (y2 - sy)) / area
                w2 = 1.0 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                d = w0 * z[a] + w1 * z[b] + w2 * z[c]
                if d > zbuf[py, px]:
                    zbuf[py, px] = d
                    fbuf[py, px] = t
                    for k in range(3):
                        nbuf[py, px, k] = w0 * nrm[a, k] + w1 * nrm[b, k] + w2 * nrm[c, k]


def raster_id(verts, faces, rot, centre, scale, shape):
    h, w = shape
    cam = (verts - centre) @ rot.T
    xy = np.c_[cam[:, 0] * scale + w / 2, h / 2 - cam[:, 1] * scale]
    nrm = vertex_normals(verts, faces) @ rot.T
    zbuf = np.full((h, w), -np.inf)
    nbuf = np.zeros((h, w, 3))
    fbuf = np.full((h, w), -1, dtype=np.int64)
    _raster_id(xy, cam[:, 2].copy(), nrm, faces.astype(np.int64), zbuf, nbuf, fbuf)
    n = nbuf / np.maximum(np.linalg.norm(nbuf, axis=2, keepdims=True), 1e-12)
    n *= np.where(n[..., 2:3] < 0, -1.0, 1.0)
    return zbuf, n, fbuf


def face_labels(verts_ras, faces, labels, affine, ctx_ids):
    """Nearest cortical label per face (by face centroid); -1 where farther than MEDIAL_MM."""
    ctx = np.isin(labels, list(ctx_ids))
    dist, (ii, jj, kk) = ndi.distance_transform_edt(~ctx, return_indices=True)
    cen = verts_ras[faces].mean(axis=1)
    vox = np.rint((cen - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T).astype(int)
    vox = np.clip(vox, 0, np.array(labels.shape) - 1)
    i, j, k = vox.T
    lab = labels[ii[i, j, k], jj[i, j, k], kk[i, j, k]]
    voxmm = float(np.abs(np.linalg.det(affine[:3, :3]))) ** (1 / 3)
    return np.where(dist[i, j, k] * voxmm <= MEDIAL_MM, lab, -1)


def build(brain_dir: Path):
    img = nib.load(str(brain_dir / "aparc.DKTatlas+aseg.deep.mgz"))
    labels = np.asarray(img.dataobj).astype(np.int32)
    aff = img.affine
    out = {}
    for h, spec in HEMI.items():
        m = np.isin(labels, [spec["wm"], *spec["ctx"], *spec["sub"]])
        m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=2))
        v, f = mesh(m, aff, 1, 1.0, 1, 15)
        out[h] = (v, f, face_labels(v, f, labels, aff, spec["ctx"]))
    for lid in DEEP:
        v, f = mesh(labels == lid, aff, 2, 1.2, 1, 20)
        out[f"deep{lid}"] = (v, f, np.full(len(f), lid))
    return out, labels


def region_color(name, med, heat_max):
    v = med.get(name, np.nan)
    if not np.isfinite(v):
        return NODATA
    return np.array(CMAP(min(v / heat_max, 1.0))[:3])


def lut_for(ids, h, names, med, heat_max):
    """Colors for cortical label ids of one hemisphere; key -1 = medial wall."""
    lut = {-1: WALL}
    for lid in ids:
        lut[lid] = region_color(names.get(lid, ""), med, heat_max)
    return lut


def render_view(parts, rot, size, ss, centre, scale_px):
    shape = (size * ss, size * ss)
    rgb = np.ones(shape + (3,))
    depth = np.full(shape, -np.inf)
    for verts, faces, flab, lut in parts:
        z, n, fb = raster_id(verts, faces, rot, centre, scale_px * ss, shape)
        hit = z > depth
        base = np.ones(shape + (3,))
        lab = np.where(fb >= 0, flab[np.maximum(fb, 0)], -2)
        for key, col in lut.items():
            base[lab == key] = col
        sh = phong(n, base)
        rgb[hit] = sh[hit]
        depth[hit] = z[hit]
    return downsample(rgb, ss)


def make_brain_fn(region_sd: Path, brain_dir: Path, heat_max: float, out: Path):
    summ = pd.read_csv(region_sd, sep="\t", index_col=0)
    med = summ["median_sd_pct"].to_dict()
    nds = summ["n_datasets"].to_dict()
    names = {}
    stats = brain_dir.parent / "stats" / "aseg+DKT.stats"
    for line in stats.read_text().splitlines():
        if not line.startswith("#") and line.strip():
            f = line.split()
            names[int(f[1])] = f[4]
    meshes, _ = build(brain_dir)
    size, ss = 520, 2
    allv = np.concatenate([meshes["lh"][0], meshes["rh"][0]])
    ext = (allv.max(0) - allv.min(0)).max()
    scale_px = 0.94 * size / ext
    views = {}
    for h, spec in HEMI.items():
        v, f, fl = meshes[h]
        lut = lut_for(spec["ctx"], h, names, med, heat_max)
        c = (v.min(0) + v.max(0)) / 2
        lateral = camera(0, 180 if h == "lh" else 0)
        medial = camera(0, 0 if h == "lh" else 180)
        views[f"{h}_lat"] = render_view([(v, f, fl, lut)], lateral, size, ss, c, scale_px)
        views[f"{h}_med"] = render_view([(v, f, fl, lut)], medial, size, ss, c, scale_px)
    deep_parts = []
    dv = np.concatenate([meshes[f"deep{k}"][0] for k in DEEP])
    for lid, name in DEEP.items():
        v, f, fl = meshes[f"deep{lid}"]
        deep_parts.append((v, f, fl, {lid: region_color(name, med, heat_max)}))
    dc = (dv.min(0) + dv.max(0)) / 2
    dscale = 0.9 * size / (dv.max(0) - dv.min(0)).max()
    deep_rot = camera(20, 200)
    views["deep"] = render_view(deep_parts, deep_rot, size, ss, dc, dscale)
    # label anchors for deep structures: projected centroid
    anchors = {}
    for lid in DEEP:
        v = meshes[f"deep{lid}"][0]
        cam = (v.mean(0) - dc) @ deep_rot.T
        anchors[lid] = (cam[0] * dscale + size / 2, size / 2 - cam[1] * dscale)
    np.savez_compressed(out / "brain_views.npz", **views)
    ctx_names = [n for n in summ.index if n.startswith("ctx-")]
    deep_names = list(DEEP.values())
    shown = ctx_names + deep_names
    n_min = int(min(nds.get(n, 0) for n in shown))
    n_max = int(max(nds.get(n, 0) for n in shown))

    def draw(fig, ax, paper=False):
        """One horizontal strip: left lateral, left medial, left deep, right medial, right lateral, colour bar.
        paper=True: print-size text (7 pt) and a short colour-bar label, for --layout paper (6.3 in wide)."""
        fs = 7 if paper else 12
        ax.axis("off")
        strip = [("lh_lat", "left, lateral"), ("lh_med", "left, medial"), ("deep", "left deep structures"),
                 ("rh_med", "right, medial"), ("rh_lat", "right, lateral")]
        w, step, top = (0.172, 0.181, 0.86) if paper else (0.178, 0.186, 0.9)
        for i, (key, title) in enumerate(strip):
            sub = ax.inset_axes([i * step, 0.0, w, top])
            img = views[key]
            m = (img < 0.995).any(axis=2)
            rr, cc = np.where(m)
            sub.imshow(img[rr.min():rr.max() + 1, cc.min():cc.max() + 1])
            if paper:
                sub.set_anchor("N")  # views hang from the top, right under their titles
            if key == "deep":
                hh, ww = rr.max() + 1 - rr.min(), cc.max() + 1 - cc.min()
                offsets = DEEP_LABEL_OFFSET_PAPER if paper else DEEP_LABEL_OFFSET
                for lid, (x, y) in anchors.items():
                    xy = (x - cc.min(), y - rr.min())
                    dx, dy = offsets.get(lid, (0.0, 0.0))
                    sub.annotate(DEEP_SHORT[lid], xy, xytext=(xy[0] + dx * ww, xy[1] + dy * hh), fontsize=fs,
                                 color="#191919", ha="center", va="center", annotation_clip=False,
                                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                                 arrowprops=(dict(arrowstyle="-", color="#191919", lw=0.8 * fs / 12, shrinkA=0,
                                                  shrinkB=2)
                                             if lid in offsets else None))
            sub.set_title(title, fontsize=fs, color="#666666", pad=2)
            sub.axis("off")
        cax = ax.inset_axes([0.935, 0.18, 0.014, 0.62] if not paper else [0.93, 0.30, 0.014, 0.55])
        sm = matplotlib_cm(heat_max)
        cb = fig.colorbar(sm, cax=cax, extend="max")
        cb.set_label("SD, %" if paper else "within-person SD, %", fontsize=fs, labelpad=2 if paper else None)
        cb.ax.tick_params(labelsize=fs, length=2 if paper else 3.5, pad=1.5 if paper else 3.5)
        cb.outline.set_visible(False)
        if paper:  # figure-level text, drawn above the image axes
            fig.text(*ax.transAxes.transform((1.0, 0.0)) / fig.dpi / fig.get_size_inches(), "gray = no data",
                     fontsize=fs, color="#666666", va="bottom", ha="right", zorder=5)
        else:
            ax.text(0.925, 0.02, "gray = no data", transform=ax.transAxes, fontsize=fs, color="#666666",
                    va="bottom")
    return draw


def matplotlib_cm(heat_max):
    import matplotlib.cm as cm  # noqa: PLC0415
    sm = cm.ScalarMappable(norm=Normalize(0, heat_max), cmap=CMAP)
    sm.set_array([])
    return sm
