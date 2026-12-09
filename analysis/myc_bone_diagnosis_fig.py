"""Figure for the MyConnectome skull-cap diagnosis: each volume measure against the head position in the scanner.

Panels (one axis each): deep and superficial parts of the skull-cap shell (split 7 mm below the skin), the whole shell (published measure), brain
image (similarity fit on the brain region), FastSurfer brain-label volume, FastSurfer hippocampus. x = superior-
inferior position of the brain centre in scanner coordinates (mm; DICOM patient frame, from the orig.mgz affine).
y = % volume difference from the reference session. Marker shape = voxel size (protocol). Line = least squares.

Usage (all arguments required):
    python myc_bone_diagnosis_fig.py <diagnosis_dir> <out_png>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

INK, MUTED, GRID, POINT = "#1f2328", "#59636e", "#d8dee4", "#2a6fdb"
MARKERS = {0.7: ("D", "0.7 mm"), 0.8: ("o", "0.8 mm"), 0.9: ("s", "0.9 mm"), 1.0: ("^", "1.0 mm")}
PANELS = [("inner_vol", "Deep part of the shell (>7 mm\nbelow the skin; 9% of its voxels)"),
          ("outer_vol", "Superficial part of the shell\n(<=7 mm: scalp and most bone)"),
          ("shell_vol", "Whole shell\n(measure in the error budget)"),
          ("brain_vol", "Brain image\n(similarity fit, no skull)"),
          ("brain_labels_pct", "FastSurfer brain labels\n(voxel count)"),
          ("hippocampus_pct", "FastSurfer hippocampus\n(voxel count)")]
LABEL = {"sub-01_ses-049": "049", "sub-01_ses-052": "052", "sub-01_ses-107": "107", "sub-01_ses-012": "ref 012"}


def main(ddir, out_png):
    ddir = Path(ddir)
    if Path(out_png).exists():
        raise FileExistsError(out_png)
    s = pd.read_csv(ddir / "scales_ref_012_joined.tsv", sep="\t").set_index("key")
    p = pd.read_csv(ddir / "head_position_scanner.tsv", sep="\t").set_index("key")
    cols = [c for c, _ in PANELS]
    ref = pd.DataFrame({c: [0.0] for c in cols}, index=["sub-01_ses-012"])
    ref["voxel_mm"] = 0.8
    m = pd.concat([s[cols + ["voxel_mm"]], ref]).join(p[["cz"]])
    fig, axes = plt.subplots(1, len(PANELS), figsize=(18, 3.9), sharex=True)
    lo, hi = min(m[cols].min().min(), -1), m[cols].max().max() + 0.6
    for ax, (c, title) in zip(axes, PANELS):
        for vox, (mk, _) in MARKERS.items():
            g = m[np.isclose(m.voxel_mm, vox)]
            ax.scatter(g.cz, g[c], marker=mk, s=46, color=POINT, edgecolor="white", linewidth=1.2, zorder=3)
        fit = stats.linregress(m.cz, m[c])
        xx = np.array([m.cz.min() - 2, m.cz.max() + 2])
        ax.plot(xx, fit.intercept + fit.slope * xx, color=MUTED, lw=1.2, zorder=2)
        res = m[c] - (fit.intercept + fit.slope * m.cz)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.text(0.03, 0.04, f"SD {m[c].std(ddof=1):.2f}%  ->  {res.std(ddof=2):.2f}% after position\n"
                f"r = {fit.rvalue:+.2f}", transform=ax.transAxes, fontsize=8.3, color=INK)
        for k, t in LABEL.items():
            if k in m.index:
                ax.annotate(t, (m.loc[k, "cz"], m.loc[k, c]), xytext=(4, 3), textcoords="offset points",
                            fontsize=7.5, color=MUTED)
        ax.set_ylim(lo, hi)
        ax.axhline(0, color=GRID, lw=1, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlabel("brain centre, superior-inferior\nposition in the scanner (mm)", fontsize=8.5, color=MUTED)
    axes[0].set_ylabel("volume difference from ses-012 (%)", fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], marker=mk, ls="", color=POINT, markeredgecolor="white", markersize=7, label=lab)
               for mk, lab in MARKERS.values()]
    fig.legend(handles=handles, title="voxel size", loc="upper right", ncol=4, fontsize=8, title_fontsize=8,
               frameon=False, bbox_to_anchor=(0.995, 1.02))
    fig.suptitle("MyConnectome, 20 Skyra sessions: the skull-cap and brain scale follow the head position; "
                 "the hippocampus does not", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_png, dpi=130)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
