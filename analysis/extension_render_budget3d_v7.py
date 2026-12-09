"""Smooth 3D error-budget figure (v7): v6 with the skull cap colored in all three columns.

Repeat and scanner values of the skull cap come from ON-Harmony (onharmony_bone_summary.py), the motion value
from MR-ART. The brain values of the scanner column are SRPBS: its skull-cap fits were unstable, so the
skull value of that column is from ON-Harmony and is labeled so. v5 and v6 outputs are kept unchanged.
v0.15: with the optional SOURCES_LONG_TSV (budget_sources_v2.py with --skull-srpbs) the scanner column's skull
value is the SRPBS skull scanner offset (reference ATTd1), so every value in that column is SRPBS.

Usage: python extension_render_budget3d_v7.py SUBJECT_MRI_DIR BONE_STATS_TSV SKULL_SPREADS_TSV OUT_DIR LAYOUT
           [SOURCES_LONG_TSV]

LAYOUT is full (13.2 x 5 in, the v7 figure) or paper (6.3 in wide, every text >= 7 pt; v0.9). It has no default.

SUBJECT_MRI_DIR holds orig.mgz, mask.mgz and aparc.DKTatlas+aseg.deep.mgz of one person
(ON-Harmony sub-03286, last session). A color is the spread of a whole structure's volume
(a table value from extension_render_figures.SOURCES), not a voxelwise map. The skull-cap value is
the spread of scale**3 from a similarity registration of the shell, not a segmented volume.
Vessels and choroid plexus have no measured value and are not drawn.

pyvista/vtk are blocked on this workstation (Application Control), and matplotlib Poly3DCollection
took over 10 minutes for ~450k faces, so the render is a small numba z-buffer rasterizer:
orthographic camera, per-pixel interpolated normals (Phong shading), 2x supersampling. Deep
structures are opaque; the cortex and skull-cap shells are drawn as their front surface with a
rim-weighted alpha (glass look).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from numba import njit
from scipy import ndimage as ndi
from scipy import sparse
from skimage.measure import marching_cubes

from budget_brain_panel import CMAP  # violet, shared with the Fig 1 brain strip (v0.7; was the blue map)
from extension_render_figures import NORM, ORDER, SOURCES, STRUCTURES
from mrart_bone_smoke import shell_mask

DEEP = ["Hippocampus", "Amygdala", "Thalamus", "Lateral ventricles"]
# Deep structures are drawn for the left hemisphere only (both sides overlap in any side view);
# their color is the bilateral table value.
LEFT = {"Hippocampus": [17], "Amygdala": [18], "Thalamus": [10], "Lateral ventricles": [4, 5]}
SHELL_GRAY = np.array([0.62, 0.62, 0.62])
VIEW = dict(elev=15, azim=160)  # from the left and slightly front, a little above
ASPECT = 0.72  # panel height / width
CODES = {"Hippocampus": "H", "Amygdala": "A", "Thalamus": "T", "Cortex": "C",
         "White matter": "W", "Lateral ventricles": "V", "Skull cap": "S"}  # W is not drawn
LABELS = {  # first panel: label position (axes fraction) and alignment
    "Skull cap": ((0.02, 0.97), "left"),
    "Cortex": ((0.02, 0.55), "left"),
    "Lateral ventricles": ((0.98, 0.79), "right"),
    "Thalamus": ((0.98, 0.60), "right"),
    "Hippocampus": ((0.98, 0.10), "right"),
    "Amygdala": ((0.02, 0.12), "left"),
}
SKULL_ROW = ("all scans", "radiologist bad", "Skull cap (bone + scalp)")


def skull_value(bone_tsv):
    """Median |change| of the skull cap measure in MR-ART score-3 scans; checks the motion column."""
    t = pd.read_csv(bone_tsv, sep="\t")
    sel = t[(t["sample"] == SKULL_ROW[0]) & (t["group"] == SKULL_ROW[1])].set_index("measure")
    motion = dict(zip(ORDER, SOURCES[2][2]))
    for name in ["Amygdala", "Thalamus", "Cortex", "White matter"]:  # same table, same rounding
        got = round(float(sel.loc[name, "median_abs_pct"]), 2)
        if abs(got - motion[name]) > 0.011:
            raise SystemExit(f"motion column {name}={motion[name]} but bone_stats says {got}")
    return float(sel.loc[SKULL_ROW[2], "median_abs_pct"])


def skull_values(bone_tsv, spreads_tsv):
    """Skull cap per column: ON-Harmony repeat SD, ON-Harmony scanner SD (all scanners), MR-ART median change."""
    t = pd.read_csv(spreads_tsv, sep="\t", index_col=0)
    row = t[(t["definition"] == "table formulas") & (t["scans"] == "all")]
    if list(row.index) != ["skull_cap"]:
        raise SystemExit(f"{spreads_tsv}: expected one skull_cap row, got {list(row.index)}")
    return [float(row["repeat SD, median over cells"].iloc[0]), float(row["scanner SD, all scanners"].iloc[0]),
            skull_value(bone_tsv)]


def srpbs_skull(sources_tsv):
    """SRPBS skull-cap scanner offset (%) from sources_long.tsv (one 'SRPBS / skull / scanner' row)."""
    t = pd.read_csv(sources_tsv, sep="\t")
    r = t[(t["dataset"] == "SRPBS") & (t["structure"] == "skull") & (t["source"] == "scanner")]
    if len(r) != 1:
        raise SystemExit(f"{sources_tsv}: {len(r)} SRPBS skull scanner rows, expected 1")
    return float(r["sd_pct"].iloc[0])


def taubin(verts, faces, n_iter=20, lam=0.5, mu=-0.53):
    n = len(verts)
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    adj = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    w = sparse.diags(1.0 / np.maximum(deg, 1)) @ adj
    v = verts.copy()
    for _ in range(n_iter):
        v = v + lam * (w @ v - v)
        v = v + mu * (w @ v - v)
    return v


def vertex_normals(verts, faces):
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def mesh(mask, affine, upsample, sigma, step, smooth_iter):
    """Marching cubes on a lightly smoothed (optionally upsampled) mask; vertices in RAS mm."""
    idx = np.argwhere(mask)
    lo, hi = np.maximum(idx.min(0) - 4, 0), np.minimum(idx.max(0) + 5, mask.shape)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    if upsample > 1:
        sub = ndi.zoom(sub, upsample, order=1)
    sub = ndi.gaussian_filter(sub, sigma)
    verts, faces, _, _ = marching_cubes(sub, 0.5, step_size=step)
    verts = verts / upsample + lo  # back to original voxel indices
    verts = taubin(verts, faces, smooth_iter)
    ras = verts @ affine[:3, :3].T + affine[:3, 3]
    if np.linalg.det(affine[:3, :3]) < 0:  # keep outward winding after a mirror
        faces = faces[:, ::-1]
    return ras, faces


def build(mri_dir):
    lab_img = nib.load(str(Path(mri_dir) / "aparc.DKTatlas+aseg.deep.mgz"))
    labels = np.asarray(lab_img.dataobj)
    affine = lab_img.affine
    img = np.asarray(nib.load(str(Path(mri_dir) / "orig.mgz")).dataobj).astype(np.float32)
    brain = np.asarray(nib.load(str(Path(mri_dir) / "mask.mgz")).dataobj) > 0
    meshes = {}
    for name in DEEP:
        meshes[name] = mesh(np.isin(labels, LEFT[name]), affine, 2, 1.2, 1, 20)
    cerebrum = ndi.binary_fill_holes(np.isin(labels, STRUCTURES["Cortex"] + STRUCTURES["White matter"]))
    meshes["Cortex"] = mesh(cerebrum, affine, 1, 1.2, 2, 15)
    meshes["Skull cap"] = mesh(shell_mask(img, brain), affine, 1, 1.5, 2, 15)
    return meshes


@njit(cache=True)
def _raster(xy, z, nrm, faces, zbuf, nbuf):
    """Z-buffer one mesh: keeps the nearest surface and its interpolated normal (Phong)."""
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
                    for k in range(3):
                        nbuf[py, px, k] = w0 * nrm[a, k] + w1 * nrm[b, k] + w2 * nrm[c, k]


def camera(elev, azim):
    """Orthographic camera; eye direction as in matplotlib (x=R, y=A, z=S)."""
    e, a = np.radians(elev), np.radians(azim)
    eye = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    return np.stack([right, up, eye])  # rows: screen x, screen y, depth toward viewer


def raster(verts, faces, rot, centre, scale, shape):
    h, w = shape
    cam = (verts - centre) @ rot.T
    xy = np.c_[cam[:, 0] * scale + w / 2, h / 2 - cam[:, 1] * scale]
    nrm = vertex_normals(verts, faces) @ rot.T
    zbuf = np.full((h, w), -np.inf)
    nbuf = np.zeros((h, w, 3))
    _raster(xy, cam[:, 2].copy(), nrm, faces.astype(np.int64), zbuf, nbuf)
    n = nbuf / np.maximum(np.linalg.norm(nbuf, axis=2, keepdims=True), 1e-12)
    n *= np.where(n[..., 2:3] < 0, -1.0, 1.0)  # two-sided
    return zbuf, n


def phong(n, base):
    light = np.array([-0.35, 0.55, 0.76])
    light /= np.linalg.norm(light)
    half = light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    diff = np.clip(n @ light, 0, 1)
    spec = np.clip(n @ half, 0, 1) ** 36
    return np.clip(base * (0.36 + 0.64 * diff[..., None]) + 0.25 * spec[..., None], 0, 1)


def downsample(img, k):
    h, w = img.shape[:2]
    return img.reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))


IDS = DEEP + ["Skull cap", "Cortex"]


def render_panel(meshes, rot, centre, scale, shape, colors, skull_color):
    """Opaque deep structures, then the cortex and skull-cap front surfaces as glass (rim-weighted alpha)."""
    rgb = np.ones(shape + (3,))
    depth = np.full(shape, -np.inf)
    ids = np.full(shape, -1)
    for k, name in enumerate(DEEP):
        z, n = raster(*meshes[name], rot, centre, scale, shape)
        hit = z > depth
        rgb[hit] = phong(n, colors[name])[hit]
        depth[hit] = z[hit]
        ids[hit] = k
    for name, base, a0, a1 in [("Cortex", SHELL_GRAY, 0.07, 0.55), ("Skull cap", skull_color, 0.10, 0.60)]:
        z, n = raster(*meshes[name], rot, centre, scale, shape)
        hit = (z > depth) | (np.isinf(depth) & np.isfinite(z))
        hit &= np.isfinite(z)
        alpha = a0 + (a1 - a0) * (1 - np.abs(n[..., 2])) ** 3
        layer = phong(n, base)
        rgb[hit] = (1 - alpha[hit, None]) * rgb[hit] + alpha[hit, None] * layer[hit]
        ids[hit & (ids < 0)] = IDS.index(name)  # shell pixels with nothing opaque behind
    return rgb, ids


def render_images(meshes, skull, view=VIEW, size=1500, ss=2):
    """One supersampled image per column of SOURCES (downsampled) and the structure-id map of the first one."""
    rot = camera(**view)
    allv = np.concatenate([meshes["Skull cap"][0], meshes["Cortex"][0]])
    cam = allv @ rot.T
    centre_cam = (cam.min(0) + cam.max(0)) / 2
    centre = centre_cam @ rot  # back to RAS
    shape = (int(size * ASPECT) * ss, size * ss)
    ext = np.ptp(cam[:, :2], axis=0)
    scale = 0.96 * min(shape[1] / ext[0], shape[0] / ext[1])
    imgs = []
    for c, (_, _, values) in enumerate(SOURCES):
        value = dict(zip(ORDER, values))
        colors = {k: np.array(CMAP(NORM(value[k]))[:3]) for k in DEEP}
        skull_color = np.array(CMAP(NORM(skull[c]))[:3])
        img, ids = render_panel(meshes, rot, centre, scale, shape, colors, skull_color)
        imgs.append(downsample(img, ss))
        if c == 0:
            first_ids = ids
        else:
            assert (ids == first_ids).all(), "geometry differs between panels"
    return imgs, first_ids


def _anchor(first_ids, k, ss):
    """The visible pixel deepest inside the structure's visible region, in image pixels."""
    seen = first_ids == k
    if not seen.any():
        raise SystemExit(f"{IDS[k]} is not visible in this view")
    p = np.array(np.unravel_index(np.argmax(ndi.distance_transform_edt(seen)), seen.shape)) / ss
    return p[1], p[0]


def render(meshes, skull, out_png, view=VIEW, size=1500, ss=2, scanner_from_onh=True):
    """Full-size layout (13.2 x 5 in), unchanged since v7."""
    imgs, first_ids = render_images(meshes, skull, view, size, ss)
    fig = plt.figure(figsize=(13.2, 5.0))
    panels = []
    for c, (title, _, _) in enumerate(SOURCES):
        ax = fig.add_axes([0.005 + c * 0.333, 0.27, 0.323, 0.62])
        ax.imshow(imgs[c], interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, fontsize=12)
        note = f"skull cap: {skull[c]:.2f}%" + (" (ON-Harmony, not SRPBS)" if c == 1 and scanner_from_onh else "")
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#444444")
        panels.append(ax)
    # letter code on every structure in every panel; full names once, in the first panel
    marker = dict(boxstyle="circle,pad=0.22", fc="white", ec="#333333", lw=0.8, alpha=0.95)
    for name, (xy, ha) in LABELS.items():
        at = _anchor(first_ids, IDS.index(name), ss)
        panels[0].annotate(f"{CODES[name]}  {name}", at, xytext=xy, textcoords="axes fraction",
                           fontsize=10, ha=ha, va="center",
                           arrowprops=dict(arrowstyle="-", lw=0.8, color="#333333", shrinkA=2, shrinkB=8))
        for ax in panels:
            ax.text(*at, CODES[name], fontsize=8.5, fontweight="bold", ha="center", va="center",
                    color="#1a1a1a", bbox=marker, zorder=5)
    bar = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=fig.add_axes([0.3, 0.155, 0.4, 0.028]),
                       orientation="horizontal")
    bar.set_label("Spread of the whole-structure volume (%); gray = context, not colored by a value", fontsize=11)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ---- print-size layout (v0.9, 2026-12-09): the same three columns at 6.3 in, every text >= 7 pt -------------------
PAPER_W, PAPER_H = 6.3, 2.75  # in
PAPER_FONT = 7.0  # pt, the smallest text size allowed at print size
PAPER_TITLE_FONT = 8.0
PAPER_LABELS = {  # first panel: full names at the panel edges, as in the full layout
    # v0.10: the ventricle label moved to the left edge (at the right edge it sat under the S marker, next to its
    # own leader line); the cortex label moved up so its text no longer touches the C marker
    "Skull cap": ((0.01, 0.99), "left"),
    "Cortex": ((0.01, 0.64), "left"),
    "Lateral ventricles": ((0.01, 0.78), "left"),
    "Thalamus": ((0.99, 0.64), "right"),
    "Hippocampus": ((0.99, 0.06), "right"),
    "Amygdala": ((0.01, 0.10), "left"),
}


def draw_paper(imgs, first_ids, skull, ss, out_png, scanner_from_onh=True):
    """Three render columns at print width: titles, skull-cap value under each column, letter codes on every
    structure, full names once in the first column, and the colour bar."""
    fig = plt.figure(figsize=(PAPER_W, PAPER_H), dpi=300)
    panels = []
    for c, (title, _, _) in enumerate(SOURCES):
        ax = fig.add_axes([0.004 + c * 0.333, 0.30, 0.325, 0.56])
        ax.imshow(imgs[c], interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, fontsize=PAPER_TITLE_FONT, pad=3)
        note = f"skull cap: {skull[c]:.2f}%" + ("\n(from ON-Harmony, not SRPBS)" if c == 1 and scanner_from_onh else "")
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=PAPER_FONT,
                color="#444444")
        panels.append(ax)
    marker = dict(boxstyle="circle,pad=0.18", fc="white", ec="#333333", lw=0.5, alpha=0.95)
    for name, (xy, ha) in PAPER_LABELS.items():
        at = _anchor(first_ids, IDS.index(name), ss)
        panels[0].annotate(f"{CODES[name]} {name}", at, xytext=xy, textcoords="axes fraction",
                           fontsize=PAPER_FONT, ha=ha, va="center",
                           bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.7),
                           arrowprops=dict(arrowstyle="-", lw=0.5, color="#333333", shrinkA=1, shrinkB=5,
                                           relpos=(0.0, 0.5) if ha == "right" else (1.0, 0.5)))
        for ax in panels:
            ax.text(*at, CODES[name], fontsize=PAPER_FONT, fontweight="bold", ha="center", va="center",
                    color="#1a1a1a", bbox=marker, zorder=5)
    bar = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=fig.add_axes([0.25, 0.115, 0.5, 0.035]),
                       orientation="horizontal")
    bar.ax.tick_params(labelsize=PAPER_FONT, length=2, pad=1)
    bar.set_label("Spread of the whole-structure volume (%); gray = context, not colored by a value",
                  fontsize=PAPER_FONT, labelpad=2)
    fig.savefig(out_png, dpi=300)
    fig.savefig(Path(out_png).with_suffix(".pdf"))
    plt.close(fig)


LAYOUTS = ("full", "paper")


def main(mri_dir, bone_tsv, spreads_tsv, out_dir, layout, sources_tsv=None):  # noqa: D103
    if layout not in LAYOUTS:
        raise SystemExit(f"layout must be one of {LAYOUTS}, got {layout!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    skull = skull_values(bone_tsv, spreads_tsv)
    onh = sources_tsv is None
    if not onh:
        skull[1] = srpbs_skull(sources_tsv)
    meshes = build(mri_dir)
    for name, (v, f) in meshes.items():
        print(f"{name}: {len(v)} vertices, {len(f)} faces")
    if layout == "full":
        render(meshes, skull, out_dir / "fig_budget_3d.png", scanner_from_onh=onh)
    else:
        imgs, first_ids = render_images(meshes, skull)
        draw_paper(imgs, first_ids, skull, 2, out_dir / "fig_budget_3d_paper.png", scanner_from_onh=onh)


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        sys.exit(__doc__)
    main(*sys.argv[1:])
