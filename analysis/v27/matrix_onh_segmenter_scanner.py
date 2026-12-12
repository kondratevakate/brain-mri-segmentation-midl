"""ON-Harmony segmenter x scanner matrix of hippocampal residuals (RQ4), the ON-Harmony sibling of
matrix_srpbs_segmenter_site.py: same colour map, colour cap (+-6 log %), cell text and layout.

Data: the RQ4 ON-Harmony run behind the main-text sentence "six segmenters (FastSurfer, SAMSEG, SynthSeg, TigerBX,
mindmap, mindsnap) shared 55% of the hippocampal scanner variance (95% interval 38 to 73%)" and "The
segmenter-specific part of the hippocampus (SD 1.22%)": rq4_onh.py analyze, tool set all6, folder --run:
  scanner_offsets_all6.tsv      8 scanners x 6 segmenters table of scanner offsets (additive person + scanner fit
                                on rep-1 scans), the table whose decomposition gives the main-text numbers
  matrix_input_all6_rep1.tsv    the rep-1 scans common to all six segmenters (people per scanner, recomputation)
  matrix_v24p1/                 v24_p1/matrix.py run on that input (person-centred scanner means, sensitivity)
  shared_fraction.tsv           shared fraction and 95% interval per estimator

--estimator (required, no default) picks the cell definition:
  additive        cell = additive-fit scanner offset (rq4_onh.scanner_offsets); matches the main text
  person_centred  cell = person-centred scanner mean (matrix.person_centred_cells), the SRPBS-figure definition;
                  ON-Harmony is unbalanced (each person on 6 of 8 scanners), so the two differ slightly
Residual = cell minus segmenter mean minus scanner mean plus grand mean (matrix.interaction). The script asserts
that the interaction SD and shared fraction of the drawn cells equal the run's shared_fraction.tsv row.
Scanner order: scanner code order (NOT1ACH ... OXF4GEP), the order of rq4_onh.SCANNERS and of the scanner legend of
the ON-Harmony contrast figure (contrast_offset_multi.SCANNERS). ON-Harmony is open (CC0); outputs hold aggregates.

    python -I matrix_onh_segmenter_scanner.py --run DIR --estimator additive --out NEW_DIR [--vmax 6]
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
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE.parents[0] / "v24_p1"))
sys.path.insert(0, str(HERE.parents[0] / "v24_rq4_onh"))
import fig2_decomposition_v3 as f2  # noqa: E402
import matrix as mx  # noqa: E402
import rq4_onh as ro  # noqa: E402

STRUCTURE = "hippocampus"
ROW_ORDER = [t for t in mx.SIMON_TOOLS if t in set(ro.ALL6)]
SCANNER_ORDER = list(ro.SCANNERS)
# Model names from the ON-Harmony T1w sidecars (contrast_offset_multi.SCANNERS), shortened; second line = site.
SCANNER_TICK = {"NOT1ACH": "Achieva", "NOT2ING": "Ingenia", "NOT3GEM": "MR750", "NOT4GEP": "Premier",
                "OXF1PRI": "Prisma 1", "OXF2PRI": "Prisma 2", "OXF3TRI": "TrioTim", "OXF4GEP": "Premier"}
ESTIMATOR_TSV = {"additive": "additive", "person_centred": "person_centred_cells"}
TOL = 1e-3


def cell_matrix(run: Path, estimator: str) -> tuple[pd.DataFrame, float]:
    """Segmenters x scanners table of cells and the max |difference| to a recomputation from the rep-1 input."""
    d = pd.read_csv(run / "matrix_input_all6_rep1.tsv", sep="\t").assign(rep=1)
    if estimator == "additive":
        o = pd.read_csv(run / "scanner_offsets_all6.tsv", sep="\t")
        m = o[o.structure == STRUCTURE].pivot(index="tool", columns="scanner", values="offset_logpct")
        again = ro.scanner_offsets(d, ro.ALL6, STRUCTURE).T
    elif estimator == "person_centred":
        c = pd.read_csv(run / "matrix_v24p1" / "cells.tsv", sep="\t", dtype={"scanner": str})
        m = c[c.structure == STRUCTURE].pivot(index="tool", columns="scanner", values="y")
        again = ro.centred_cell_matrix(d, ro.ALL6, STRUCTURE).T
    else:
        raise ValueError(f"unknown estimator {estimator!r}")
    m, again = m.loc[ROW_ORDER, SCANNER_ORDER], again.loc[ROW_ORDER, SCANNER_ORDER]
    return m, float(np.abs(m.to_numpy() - again.to_numpy()).max())


def people_per_scanner(run: Path) -> pd.Series:
    d = pd.read_csv(run / "matrix_input_all6_rep1.tsv", sep="\t")
    n = d[d.structure == STRUCTURE].groupby(["scanner", "tool"]).person.nunique().unstack()
    if (n.min(axis=1) != n.max(axis=1)).any():
        raise SystemExit("people per scanner differ between segmenters; common scans expected")
    return n.min(axis=1).loc[SCANNER_ORDER].astype(int)


def draw(v: pd.DataFrame, ticks: list, title: str, path: Path, vmax: float, width_in: float = 6.0) -> None:
    """One heatmap in the style of matrix_srpbs_segmenter_site.draw; width 6.0 in = MIDL \linewidth, so the
    fonts print at their nominal size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK})
    n_rows, n_cols = v.shape
    fig = plt.figure(figsize=(width_in, 0.24 * n_rows + 1.25))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.24 * n_rows, 0.42], hspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    a = v.to_numpy()
    im = ax.imshow(a, cmap=mx._cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            ax.text(j, i, f"{a[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if abs(a[i, j]) > 0.6 * vmax else mx.INK)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([mx.TOOL_LABEL.get(t, t) for t in v.index], fontsize=7)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(ticks, fontsize=6.5)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=7.5)
    holder = fig.add_subplot(gs[1, 0])
    holder.axis("off")
    cax = holder.inset_axes([0.18, 0.40, 0.64, 0.26])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("segmenter-specific residual (log %)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--estimator", required=True, choices=sorted(ESTIMATOR_TSV))
    ap.add_argument("--vmax", type=float, default=mx.VMAX_CAP, help="colour cap; the SIMON figure uses 6.0")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    m, dev = cell_matrix(a.run, a.estimator)
    if dev > 5e-3:          # offsets are stored at 3 decimals
        raise SystemExit(f"stored cells do not match the recomputation from the rep-1 input: max diff {dev}")
    v, b, _ = mx.interaction(m)
    shared_sd, inter_sd, _ = f2.decompose(m.T.to_numpy())
    frac = shared_sd ** 2 / (shared_sd ** 2 + inter_sd ** 2)
    sh = pd.read_csv(a.run / "shared_fraction.tsv", sep="\t")
    sh = sh[(sh.dataset == "onharmony") & (sh.estimator == ESTIMATOR_TSV[a.estimator]) & (sh.tool_set == "all6")
            & (sh.structure == STRUCTURE)]
    if len(sh) != 1:
        raise SystemExit(f"expected one shared_fraction.tsv row, got {len(sh)}")
    sh = sh.iloc[0]
    for name, mine, theirs in (("interaction SD", inter_sd, sh.interaction_sd), ("shared SD", shared_sd, sh.shared_sd),
                               ("shared fraction", frac, sh.shared_fraction)):
        if abs(mine - theirs) > TOL:
            raise SystemExit(f"{name} {mine} differs from shared_fraction.tsv {theirs}")
    resid_sd = float(np.sqrt((v.to_numpy() ** 2).sum() / ((v.shape[0] - 1) * (v.shape[1] - 1))))
    if abs(resid_sd - inter_sd) > 1e-9:
        raise SystemExit("drawn residuals do not give the interaction SD")
    n_people = people_per_scanner(a.run)
    title = (f"ON-Harmony, {mx.TITLES[STRUCTURE].lower()}, 8 scanners, 6 segmenters;\n"
             "interaction SD "
             f"{inter_sd:.2f}%, shared {100 * frac:.0f}% (95% interval {100 * sh.frac_ci_lo:.0f} to "
             f"{100 * sh.frac_ci_hi:.0f}%)")
    site = pd.Series({s: s[:3] for s in SCANNER_ORDER})
    ticks = [f"{SCANNER_TICK[s]}\n{site[s]}\nn={n_people[s]}" for s in SCANNER_ORDER]
    a.out.mkdir(parents=True)
    stem = a.out / "fig_matrix_onh_segmenter_scanner"
    draw(v, ticks, title, stem, a.vmax)
    out = v.copy()
    out.index = [mx.TOOL_LABEL.get(t, t) for t in out.index]
    out.index.name = "segmenter"
    out.loc["shared scanner effect"] = b.loc[SCANNER_ORDER]
    out.loc["people per scanner"] = n_people
    out.to_csv(stem.with_suffix(".csv"), float_format="%.4f")
    (a.out / "config.json").write_text(json.dumps({
        "inputs": {k: str(x) for k, x in vars(a).items()}, "estimator": a.estimator, "structure": STRUCTURE,
        "scanner_order": SCANNER_ORDER, "scanner_order_source": "scanner code order (rq4_onh.SCANNERS, "
        "legend of the ON-Harmony contrast figure)", "scanner_tick": SCANNER_TICK, "rows": ROW_ORDER,
        "cells_recompute_max_diff": dev, "interaction_sd": inter_sd, "shared_sd": shared_sd,
        "shared_fraction": frac, "frac_ci_lo": float(sh.frac_ci_lo), "frac_ci_hi": float(sh.frac_ci_hi),
        "title": title, "vmax": a.vmax, "command": sys.argv}, indent=1))
    print(title)
    print(out.round(2).to_string())
    print(f"max |residual| {np.abs(v.to_numpy()).max():.2f}; cells vs recomputation {dev:.2e}")


if __name__ == "__main__":
    main()
