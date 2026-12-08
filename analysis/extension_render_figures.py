"""Segmentation overlay figure and 3D error-budget render for the journal extension.

Usage: python extension_render_figures.py FASTSURFER_OUT_DIR VOLUMES_TSV SUBJECT OUT_DIR

The 3D render is a plain numpy ray cast of one person's label volume. A color is the
spread of a whole structure's volume (a table value), not a voxelwise map.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from scipy import ndimage

STRUCTURES = {  # name: FreeSurfer label ids
    "Hippocampus": [17, 53],
    "Amygdala": [18, 54],
    "Thalamus": [10, 49],
    "Lateral ventricles": [4, 43, 5, 44],
    "Cortex": [3, 42, *range(1000, 1036), *range(2000, 2036)],
    "White matter": [2, 41],
}
# Values copied from the budget table in extension_draft.tex (tested for equality), in percent.
ORDER = ["Hippocampus", "Amygdala", "Thalamus", "Cortex", "White matter", "Lateral ventricles"]
SOURCES = [
    ("Repeat scan, same scanner\nON-Harmony, SD", "ON-Harmony, median of 9 sets",
     [0.90, 1.46, 0.84, 0.64, 0.48, 1.44]),
    ("Another scanner\nSRPBS, SD of scanner means", "SRPBS, 11 sites",
     [2.23, 3.76, 4.85, 3.45, 2.60, 6.16]),
    ("Strong head motion\nMR-ART, median change", "Score 3, bad",
     [1.20, 5.05, 2.34, 3.27, 1.93, 0.89]),
]
# One hue, light to dark: magnitude.
CMAP = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])
NORM = Normalize(0, 6.5)
CONTOURS = {"Hippocampus": "#eda100", "Thalamus": "#1baa7d",
            "Lateral ventricles": "#4a9ff5"}  # the amygdala is not in this coronal slice


def load_ras(path):
    return np.asanyarray(nib.as_closest_canonical(nib.load(str(path))).dataobj)


def structure_ids(labels):
    out = np.zeros(labels.shape, np.uint8)
    for i, name in enumerate(ORDER, start=1):
        out[np.isin(labels, STRUCTURES[name])] = i
    return out


def raycast(ids, keep, azimuth):
    """First-hit render of the structures in `keep`. Returns (id image, shade image)."""
    vol = np.where(np.isin(ids, [ORDER.index(k) + 1 for k in keep]), ids, 0)
    vol = np.pad(vol, 40)
    vol = ndimage.rotate(vol, azimuth, axes=(0, 1), order=0, reshape=False)
    solid = ndimage.gaussian_filter((vol > 0).astype(np.float32), 1.2)
    grad = np.gradient(solid)
    hit = vol > 0
    first = hit.argmax(axis=0)  # the viewer looks along +x, from the left side
    x, z = np.indices(first.shape)[0], np.indices(first.shape)[1]
    img = np.where(hit.any(axis=0), vol[first, x, z], 0)
    normal = np.stack([-g[first, x, z] for g in grad], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    light = np.array([-0.85, 0.3, 0.45])
    shade = 0.45 + 0.55 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    # (y, z) -> image rows from top = superior; anterior on the left.
    return img.T[::-1, ::-1], shade.T[::-1, ::-1]


def colorize(img, shade, values):
    rgb = np.ones((*img.shape, 3))
    for i, value in enumerate(values, start=1):
        mask = img == i
        rgb[mask] = np.array(CMAP(NORM(value))[:3]) * shade[mask][:, None]
    return rgb


def crop(arrays, mask, margin=4):
    rows, cols = np.where(mask)
    sl = (slice(max(rows.min() - margin, 0), rows.max() + margin),
          slice(max(cols.min() - margin, 0), cols.max() + margin))
    return [a[sl] for a in arrays]


def render_budget(labels_path, out_png):
    ids = structure_ids(load_ras(labels_path))
    views = [
        ("Cortex\nsurface", raycast(ids, ["Cortex"], 0)),
        ("Deep\nstructures", raycast(ids, ["Hippocampus", "Amygdala", "Thalamus",
                                           "Lateral ventricles"], -35)),
    ]
    hip = np.argwhere(ids == ORDER.index("Hippocampus") + 1)
    coronal = ids[:, int(np.median(hip[:, 1])), :].T[::-1, :]
    views.append(("Coronal\ncut", (coronal, np.ones(coronal.shape))))

    fig, axes = plt.subplots(3, 3, figsize=(10, 9.6))
    for r, (row_name, (img, shade)) in enumerate(views):
        img, shade = crop([img, shade], img > 0)
        for c, (title, _, values) in enumerate(SOURCES):
            ax = axes[r, c]
            ax.imshow(colorize(img, shade, values), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=12)
            if c == 0:
                ax.set_ylabel(row_name, fontsize=12)
            if r == 1 and c == 0:  # name the deep structures once, labels outside the shape
                spots = {"Lateral ventricles": (0.55, 1.08), "Thalamus": (0.12, 1.08),
                         "Hippocampus": (0.8, -0.1), "Amygdala": (0.05, -0.1)}
                for name, xy in spots.items():
                    pix = np.argwhere(img == ORDER.index(name) + 1)
                    if len(pix):
                        rr, cc = np.median(pix, axis=0)
                        ax.annotate(name, (cc, rr), xytext=xy, textcoords="axes fraction",
                                    fontsize=10, ha="center", va="center",
                                    arrowprops=dict(arrowstyle="-", lw=0.8, color="#333333"))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.11, wspace=0.04, hspace=0.04)
    bar = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=fig.add_axes([0.25, 0.065, 0.5, 0.018]),
                       orientation="horizontal")
    bar.set_label("Spread of the whole-structure volume (%)", fontsize=12)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def segmentation_panel(out_dir, volumes, subject, out_png):
    rows = volumes[volumes.img.str.contains(subject) & (volumes.rep == 1)]
    if rows.empty:
        raise SystemExit(f"no scans of {subject} in the volume table")
    mean = rows.hippocampus_ml.mean()
    names = {"NOT1ACH": "Philips Achieva", "NOT2ING": "Philips Ingenia",
             "NOT3GEM": "GE MR750", "NOT4GEP": "GE Signa Premier (A)",
             "OXF1PRI": "Siemens Prisma 1", "OXF2PRI": "Siemens Prisma 2",
             "OXF3TRI": "Siemens TrioTim", "OXF4GEP": "GE Signa Premier (B)"}
    n = len(rows)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 5.3), squeeze=False)
    for c, row in enumerate(rows.itertuples()):
        mri = Path(out_dir) / f"{subject}_ses-{row.group}001" / "mri"
        image = load_ras(mri / "orig.mgz")
        labels = load_ras(mri / "aparc.DKTatlas+aseg.deep.mgz")
        hip = np.isin(labels, STRUCTURES["Hippocampus"])
        y = int(np.median(np.argwhere(hip)[:, 1]))
        cx, _, cz = np.argwhere(hip).mean(axis=0).astype(int)
        centre_x = image.shape[0] // 2
        for r, (xs, zs) in enumerate([
            (slice(centre_x - 75, centre_x + 75), slice(cz - 55, cz + 95)),
            (slice(centre_x - 50, centre_x + 50), slice(cz - 25, cz + 40)),
        ]):
            ax = axes[r, c]
            slab = image[xs, y, zs].T[::-1, :]
            ax.imshow(slab, cmap="gray", vmin=0, vmax=np.percentile(image[labels > 0], 99.5))
            for name, color in CONTOURS.items():
                mask = np.isin(labels[xs, y, zs], STRUCTURES[name]).T[::-1, :]
                if mask.any():
                    ax.contour(mask.astype(float), [0.5], colors=color, linewidths=1.1)
            ax.set_xticks([]), ax.set_yticks([])
        diff = 100 * (row.hippocampus_ml / mean - 1)
        axes[0, c].set_title(f"{names[row.group]}\nhippocampus {diff:+.1f}%", fontsize=11)
    fig.legend(handles=[Line2D([], [], color=v, lw=2.5, label=k) for k, v in CONTOURS.items()],
               loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.09, wspace=0.03, hspace=0.03)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main(fs_out, tsv, subject, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    volumes = pd.read_csv(tsv, sep="\t")
    segmentation_panel(fs_out, volumes, subject, out_dir / "fig_segmentations.png")
    first = sorted(Path(fs_out).glob(f"{subject}_ses-*"))
    render_budget(first[-1] / "mri" / "aparc.DKTatlas+aseg.deep.mgz", out_dir / "fig_budget_3d.png")


if __name__ == "__main__":
    main(*sys.argv[1:5])
