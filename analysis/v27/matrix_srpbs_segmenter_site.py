"""SRPBS segmenter x site matrix of hippocampal residuals (RQ4), drawn in the style of the SIMON panel of
fig_matrix_by_contrast (matrix_order.draw_side): same colour map, same colour cap, sites ordered by the cortex to
white matter intensity ratio with the ratio printed under each site.

Data: the 5-segmenter SRPBS set behind the main-text sentence "FastSurfer, FreeSurfer 8, TigerBX, mindmap and
mindsnap shared 27% ... of the between-site hippocampal variance" (rq4_srpbs.py analyze, set c5):
  --matrix-run   v24_p1/matrix.py run on matrix_input_c5_common_cells.tsv (cells.tsv, residuals.tsv, per_tool.tsv,
                 per_scanner.tsv, summary.json; site-level aggregates only)
  --shared       shared_fraction.tsv of that rq4_srpbs.py analyze run (to tie the figure to the 27%)
  --properties   properties_srpbs_site_aggregates.tsv of matrix_order.py (gm_wm per site, the ordering of the
                 existing SRPBS panel)
Cell = two-way interaction residual of the person-centred site means of 100 ln(volume) (matrix.interaction).
SRPBS is credentialed: this script reads and writes site-level aggregates only (no images, subject or session IDs).

    python -I matrix_srpbs_segmenter_site.py --matrix-run DIR --shared TSV --properties TSV --out NEW_DIR
        [--structure hippocampus] [--vmax 6] [--tool-set c5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "v24_p1"))
sys.path.insert(0, str(HERE.parents[0] / "v24_rq4_srpbs"))
import matrix as mx  # noqa: E402
import matrix_order as mo  # noqa: E402
import rq4_srpbs as rs  # noqa: E402


def row_order(tool_set: str) -> list:
    """Rows follow the SIMON panel (rq4_confound_plots.RQ4_METHODS) restricted to the tools of the rq4_srpbs set."""
    return [t for t in mx.SIMON_TOOLS if t in set(rs.SETS[tool_set])]


# Default: the 5-tool set behind the main-text 27% (set c5).
ROW_ORDER = row_order("c5")
TOL = 1e-3


def check_against_cells(ds: dict, cells: pd.DataFrame, structure: str, tools: list, sites: list) -> float:
    """Recompute residuals from the cell table and return the max |difference| to residuals.tsv."""
    m = cells[cells.structure == structure].pivot(index="tool", columns="scanner", values="y").loc[tools, sites]
    r, _, _ = mx.interaction(m)
    stored = ds["res"][ds["res"].structure == structure].pivot(index="tool", columns="scanner",
                                                               values="residual").loc[tools, sites]
    return float(np.abs(r.to_numpy() - stored.to_numpy()).max())


def draw(v: pd.DataFrame, gm_wm: pd.Series, n_people: pd.Series, title: str, path: Path, vmax: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK})
    n_rows, n_cols = v.shape
    # cell size as in the SIMON panel of draw_side (8.6 in wide figure, ~0.47 in per column, 0.24 in per row)
    fig = plt.figure(figsize=(6.4, 0.24 * n_rows + 1.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.24 * n_rows, 0.42], width_ratios=[1.0, 0.035], hspace=0.55,
                          wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    a = v.to_numpy()
    im = ax.imshow(a, cmap=mx._cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            ax.text(j, i, f"{a[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                    color="#ffffff" if abs(a[i, j]) > 0.6 * vmax else mx.INK)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([mx.TOOL_LABEL.get(t, t) for t in v.index], fontsize=6.5)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"{s}\n{gm_wm[s]:.2f}\nn={n_people[s]}" for s in v.columns], fontsize=5.6)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=7.5)
    holder = fig.add_subplot(gs[1, 0])
    holder.axis("off")
    cax = holder.inset_axes([0.18, 0.40, 0.64, 0.26])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("tool-specific residual (log %)", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("matrix-run", "shared", "properties", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--structure", default="hippocampus")
    ap.add_argument("--tool-set", default="c5", choices=sorted(rs.SETS),
                    help="rq4_srpbs.py analyze set of the matrix run (row of shared_fraction.tsv); default c5")
    ap.add_argument("--vmax", type=float, default=mx.VMAX_CAP, help="colour cap; the SIMON figure uses 6.0")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    ds = mo.load_run(a.matrix_run)
    cells = pd.read_csv(a.matrix_run / "cells.tsv", sep="\t", dtype={"scanner": str})
    tools = ds["meta"]["tool_order"]
    rows = row_order(a.tool_set)
    if sorted(tools) != sorted(rows):
        raise SystemExit(f"matrix run has tools {tools}, expected {rows}")
    props = pd.read_csv(a.properties, sep="\t", index_col=0)
    run_sites = set(ds["meta"]["scanner_order"])
    if not run_sites <= set(props.index):
        raise SystemExit("matrix run has sites missing from the properties table")
    # sites left out of the run (e.g. UTO in set c7) are dropped from the ordering, never added
    sites = [s for s in props.sort_values("gm_wm").index if s in run_sites]
    st = a.structure
    dev = check_against_cells(ds, cells, st, rows, sites)
    if dev > TOL:
        raise SystemExit(f"residuals.tsv does not match cells.tsv: max diff {dev}")
    v = ds["res"][ds["res"].structure == st].pivot(index="tool", columns="scanner",
                                                   values="residual").loc[rows, sites]
    n = cells[(cells.structure == st)].groupby("scanner")["n_scans"].agg(["min", "max"]).loc[sites]
    if (n["min"] != n["max"]).any():
        raise SystemExit("people per site differ between segmenters; common cells expected")
    n_people = n["min"].astype(int)
    sh = pd.read_csv(a.shared, sep="\t")
    sh = sh[(sh.dataset == "srpbs") & (sh.tool_set == a.tool_set) & (sh.structure == st)].iloc[0]
    inter_sd = ds["overall"][st]["interaction_sd"]
    if abs(inter_sd - sh.interaction_sd) > TOL:
        raise SystemExit(f"interaction SD {inter_sd} differs from shared_fraction.tsv {sh.interaction_sd}")
    title = (f"SRPBS, {mx.TITLES[st].lower()}, {len(sites)} sites, {len(rows)} tools; interaction SD {inter_sd:.2f}%, "
             f"shared {100 * sh.shared_fraction:.0f}% (95% interval {100 * sh.frac_ci_lo:.0f} to "
             f"{100 * sh.frac_ci_hi:.0f}%)")
    a.out.mkdir(parents=True)
    stem = a.out / "fig_matrix_srpbs_segmenter_site"
    draw(v, props["gm_wm"], n_people, title, stem, a.vmax)
    out = v.copy()
    out.index = [mx.TOOL_LABEL.get(t, t) for t in out.index]
    out.index.name = "tool"
    out.loc["shared site effect"] = ds["per_scanner"][ds["per_scanner"].structure == st].set_index(
        "scanner").loc[sites, "session_effect"]
    out.loc["gm_wm ratio"] = props.loc[sites, "gm_wm"]
    out.loc["people per site"] = n_people
    out.to_csv(stem.with_suffix(".csv"), float_format="%.4f")
    (a.out / "config.json").write_text(json.dumps({"inputs": {k: str(x) for k, x in vars(a).items()},
                                                   "site_order": sites, "rows": rows, "tool_set": a.tool_set,
                                                   "residual_check_max_diff": dev, "interaction_sd": inter_sd,
                                                   "shared_fraction": float(sh.shared_fraction),
                                                   "vmax": a.vmax, "command": sys.argv}, indent=1))
    print(out.round(2).to_string())
    print(f"max |residual| {np.abs(v.to_numpy()).max():.2f}; check vs cells {dev:.2e}")


if __name__ == "__main__":
    main()
