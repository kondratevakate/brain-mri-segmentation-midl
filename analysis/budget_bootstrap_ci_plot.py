"""One combined figure of the bootstrap 95% intervals on the total bars of the budget main figure.

Rows = datasets (as in the main figure), inside each row one line per structure. Per structure: the drawn figure
total (grey diamond), the people-only interval (people resampled, scanners fixed) and, for SRPBS and ON-Harmony, the
people+scanners interval (people and scanners resampled), each with its re-derived point estimate. One-person
datasets (SIMON, MyConnectome) show the drawn total only. Inputs are the folders written by budget_bootstrap_ci.py
(--level people -> bootstrap_<structure>, --level people_scanners -> bootstrap2_<structure>).

    python -I budget_bootstrap_ci_plot.py --root DIR --out PNG
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_main_figure_v2 import ROWS  # noqa: E402

STRUCTURES = ["hippocampus", "amygdala", "thalamus", "cortex"]
DATASETS = [r for r in ROWS if r[0] in ("simon", "srpbs", "onh", "myc", "mrart", "m4raw")]  # main-figure labels
PEOPLE, BOTH, DRAWN = "#257de0", "#f47230", "#7a7a7a"  # reference palette slots 1-2 (all-pairs valid), grey
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"


def load(root: Path) -> pd.DataFrame:
    rows = []
    for st in STRUCTURES:
        for sub, level in ((f"bootstrap_{st}", "people"), (f"bootstrap2_{st}", "people_scanners")):
            f = root / sub / f"bootstrap_ci_{st}.tsv"
            if not f.exists():
                raise SystemExit(f"missing {f}")
            d = pd.read_csv(f, sep="\t")
            d["run"] = level
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    if "level" not in d:
        d["level"] = np.nan
    d["level"] = d["level"].fillna(d["run"])
    return d


def table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset x structure: drawn, people-only and people+scanners intervals."""
    out = []
    for key, _, _ in DATASETS:
        for st in STRUCTURES:
            a = d[(d.dataset == key) & (d.structure == st) & (d.run == "people")].iloc[0]
            b = d[(d.dataset == key) & (d.structure == st) & (d.run == "people_scanners")].iloc[0]
            r = dict(dataset=key, structure=st, drawn_pct=a.drawn_pct, rederived_pct=a.rederived_pct,
                     people_lo=a.ci_lo, people_hi=a.ci_hi)
            if b.level == "people_scanners":
                r.update(both_lo=b.ci_lo, both_hi=b.ci_hi, both_nonfinite=b.n_nonfinite,
                         both_rederived=b.rederived_pct)
            out.append(r)
    return pd.DataFrame(out)


W = 13  # fixed text-column width (monospace), so header and values align


def fmt(lo, hi):
    return f"{lo:5.2f}–{hi:.2f}".ljust(W) if np.isfinite(lo) else ""


def plot(t: pd.DataFrame, png: Path) -> None:
    gap, step = 0.9, 1.0
    ys, y = {}, 0.0
    heads = []
    for key, name, sub in DATASETS:
        heads.append((y, name, sub))
        y += 1.15
        for st in STRUCTURES:
            ys[(key, st)] = y
            y += step
        y += gap
    fig, ax = plt.subplots(figsize=(10.5, 13.0), dpi=150)
    xmax = np.nanmax(t[["drawn_pct", "people_hi", "both_hi"]].to_numpy(float)) * 1.04
    for _, r in t.iterrows():
        yy = ys[(r.dataset, r.structure)]
        ax.text(-0.25, yy, r.structure, ha="right", va="center", fontsize=9.5, color=TEXT)
        has_p, has_b = np.isfinite(r.people_lo), np.isfinite(r.get("both_lo", np.nan))
        if has_p:
            yp = yy - 0.17 if has_b else yy
            ax.plot([r.people_lo, r.people_hi], [yp, yp], color=PEOPLE, lw=2.2, solid_capstyle="round")
            ax.plot(r.rederived_pct, yp, "o", color=PEOPLE, ms=5.5, mec="white", mew=1.2)
        if has_b:
            yb = yy + 0.17
            ax.plot([r.both_lo, r.both_hi], [yb, yb], color=BOTH, lw=2.2, solid_capstyle="round")
            ax.plot(r.both_rederived, yb, "o", color=BOTH, ms=5.5, mec="white", mew=1.2)
        ax.plot(r.drawn_pct, yy, "D", color=DRAWN, ms=6.5, mec="white", mew=1.2, zorder=4)
        txt = f"{r.drawn_pct:5.2f}".ljust(8)
        if has_p:
            txt += fmt(r.people_lo, r.people_hi) + "  "
        if has_b:
            txt += fmt(r.both_lo, r.both_hi)
        if not has_p:
            txt += "one person: no interval"
        ax.text(xmax + 0.4, yy, txt, ha="left", va="center", fontsize=9, color=TEXT if has_p else TEXT2,
                family="DejaVu Sans Mono")
    for y0, name, sub in heads:
        ax.text(-5.6, y0, name, ha="left", va="center", fontsize=11, weight="bold", color=TEXT)
        ax.text(-5.6, y0 + 0.42, sub, ha="left", va="center", fontsize=8.5, color=TEXT2)
        ax.axhline(y0 - 0.45, color=GRID, lw=0.8, zorder=0) if y0 > 0 else None
    for yh, a, b, c in ((-1.6, "drawn", "95% interval", "95% interval"),
                        (-1.1, "total", "people only", "people+scanners")):
        ax.text(xmax + 0.4, yh, a.ljust(8) + b.ljust(W + 2) + c, ha="left", va="center", fontsize=9,
                color=TEXT2, family="DejaVu Sans Mono")
    ax.set_ylim(y - gap + 0.2, -2.0)
    ax.set_xlim(0, xmax)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, xmax, 2))
    ax.tick_params(axis="x", colors=TEXT2, labelsize=9, labeltop=True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("total SD, % of structure volume (100 × ln volume)", color=TEXT, fontsize=10)
    h = [plt.Line2D([], [], marker="D", ls="", color=DRAWN, mec="white", ms=7, label="drawn total (main figure)"),
         plt.Line2D([], [], marker="o", color=PEOPLE, lw=2.2, mec="white", ms=6,
                    label="95% interval, people resampled, scanners fixed"),
         plt.Line2D([], [], marker="o", color=BOTH, lw=2.2, mec="white", ms=6,
                    label="95% interval, people and scanners resampled")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=1, frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.33, right=0.62, top=0.95, bottom=0.1)
    fig.savefig(png, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results are never overwritten")
    t = table(load(a.root))
    t.to_csv(a.out.with_suffix(".tsv"), sep="\t", index=False, float_format="%.4f")
    plot(t, a.out)


if __name__ == "__main__":
    main()
