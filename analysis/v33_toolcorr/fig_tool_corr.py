"""Appendix figure: tool x tool median Pearson r of tool-specific scanner deviations (paper style of Figure 3).

Input: pair_r_pooled.csv of rq4_tool_corr_v1.py (column median_r_resid = median over the dataset x structure cells of
the Pearson r between two tools' per-scanner deviations after the per-scanner mean over all tools is removed).
Tools on both axes in the Figure 3 order (release date of the version run, oldest first; RELEASE of
fig_rq4_regions_by_motion_v32.py) with the Figure 3 tool labels. Diverging colormap centred at 0, value in each cell,
diagonal left blank, no title in the image (the caption carries the description).

Size: drawn at the print width (0.6 x 6.5 in = 3.9 in), so font sizes are print sizes; all text >= 6 pt.
The script asserts that every text artist lies inside the figure canvas (no clipping).

    python -I fig_tool_corr.py --pooled DATA/rq4_tool_corr_v2_<stamp>/pair_r_pooled.csv --png-stem midl2027/fig_tool_corr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "v27"))
sys.path.insert(0, str(HERE.parents[0] / "v24_p1"))
sys.path.insert(0, str(HERE.parents[0] / "v23_rq4"))
import fig_rq4_regions_by_motion_v32 as f3  # noqa: E402  (tool list, labels, release dates of Figure 3)

PRINT_W = 0.6 * 6.5            # in; \includegraphics[width=0.6\linewidth] with a 6.5 in linewidth
FIG_W, FIG_H = PRINT_W, 4.12   # in, drawn 1:1 at print size
FS_LAB, FS_VAL, MIN_PT = 6.5, 6.0, 6.0
AX = {"left": 1.02, "right": 0.06, "top": 0.06}   # in; the matrix is square, below it tick labels and colorbar


def order() -> list[str]:
    return sorted(f3.TOOLS, key=lambda t: (f3.RELEASE[t][0], f3.TOOLS.index(t)))


def matrix(pooled: Path, tools: list[str]) -> tuple[pd.DataFrame, int]:
    p = pd.read_csv(pooled)
    need = {"tool_a", "tool_b", "median_r_resid", "n_cells"}
    if not need <= set(p.columns):
        raise SystemExit(f"{pooled}: columns {sorted(need - set(p.columns))} missing")
    if len(p) != len(tools) * (len(tools) - 1) // 2 or p.median_r_resid.isna().any():
        raise SystemExit(f"{pooled}: expected {len(tools) * (len(tools) - 1) // 2} complete pairs, got {len(p)}")
    if p.n_cells.nunique() != 1:
        raise SystemExit(f"{pooled}: pairs pooled over different numbers of cells: {sorted(p.n_cells.unique())}")
    m = pd.DataFrame(np.nan, index=tools, columns=tools)
    for _, r in p.iterrows():
        m.at[r.tool_a, r.tool_b] = m.at[r.tool_b, r.tool_a] = float(r.median_r_resid)
    off = ~np.eye(len(tools), dtype=bool)
    if np.isnan(m.to_numpy()[off]).any():
        raise SystemExit("pairs missing from the matrix")
    return m, int(p.n_cells.iloc[0])


def draw(m: pd.DataFrame, stem: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.size": FS_LAB, "font.family": "DejaVu Sans", "text.color": f3.mx.INK,
                         "axes.edgecolor": f3.mx.INK2, "xtick.color": f3.mx.INK, "ytick.color": f3.mx.INK})
    tools = list(m.index)
    n = len(tools)
    side = FIG_W - AX["left"] - AX["right"]
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([AX["left"] / FIG_W, (FIG_H - AX["top"] - side) / FIG_H, side / FIG_W, side / FIG_H])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#f2f2f2")
    im = ax.imshow(m.to_numpy(float), cmap=cmap, norm=norm, aspect="equal")
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = m.iat[i, j]
            ax.text(j, i, f"{0.0 if abs(v) < 0.005 else v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=FS_VAL,
                    color="white" if abs(v) > 0.55 else f3.mx.INK)
    lab = [f3.LABEL[t] for t in tools]
    ax.set_xticks(range(n), lab, rotation=50, ha="right", rotation_mode="anchor", fontsize=FS_LAB)
    ax.set_yticks(range(n), lab, fontsize=FS_LAB)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # horizontal colorbar under the rotated tool labels, aligned with the matrix
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    lab_bottom = min(t.get_window_extent(rend).y0 for t in ax.get_xticklabels()) / fig.dpi   # in
    cb_h, cb_gap = 0.08, 0.08
    cax = fig.add_axes([AX["left"] / FIG_W, (lab_bottom - cb_gap - cb_h) / FIG_H, side / FIG_W, cb_h / FIG_H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    cb.set_label("median Pearson r", fontsize=FS_LAB, labelpad=1)
    cb.ax.tick_params(labelsize=FS_LAB, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.canvas.draw()
    # checks: every text at >= MIN_PT at print size and inside the canvas
    W, H = fig.bbox.width, fig.bbox.height
    bad, n_text = [], 0
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        n_text += 1
        bb = t.get_window_extent(rend)
        if t.get_fontsize() * FIG_W / PRINT_W < MIN_PT - 1e-9:
            bad.append(f"font {t.get_fontsize()} pt: {t.get_text()!r}")
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W or bb.y1 > H:
            bad.append(f"outside canvas: {t.get_text()!r} {bb}")
    if bad:
        raise SystemExit("layout check failed:\n" + "\n".join(bad))
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    return {"texts_checked": n_text, "colorbar_bottom_in": lab_bottom - cb_gap - cb_h}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", type=Path, required=True, help="pair_r_pooled.csv of rq4_tool_corr_v1.py")
    ap.add_argument("--png-stem", type=Path, required=True, help="output path without suffix (.png and .pdf)")
    a = ap.parse_args()
    tools = order()
    m, n_cells = matrix(a.pooled, tools)
    info = draw(m, a.png_stem)
    print(json.dumps({"pooled": str(a.pooled), "tools": [f3.LABEL[t] for t in tools], "n_cells_per_pair": n_cells,
                      "width_in": FIG_W, "height_in": FIG_H, "print_width_in": PRINT_W, **info}, indent=1))


if __name__ == "__main__":
    main()
