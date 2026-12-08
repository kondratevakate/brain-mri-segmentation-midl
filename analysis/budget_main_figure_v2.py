"""Main figure v2 of the error-budget paper: what the volume error is made of, per dataset (exploratory).

Panels A (skull measure), B (cortex) and C (hippocampus, amygdala, thalamus) share ONE percent scale: every
column has the same length per percent, so 3% is equally long everywhere. Each row is a dataset; its bar
length is the total SD of the measured sources, sqrt(sum of SD^2), and each coloured part has a length
proportional to that source's share of the variance. Adding variances assumes independent sources, which is
NOT tested here. A source that was not measured is not drawn (never a zero); "n.m." marks an empty cell and
the coverage grid says which sources each dataset measures. The image-rotation test (SIMON: the same image rotated
by 0, 1, 3 and 5 degrees and segmented again; per session the SD of the 4 copies around their mean, pooled over 10
sessions) is drawn as a pale-blue bar of its own under the SIMON bar on the same scale and is NOT part of the
total. Rounding (voxel discretization, exploratory: label-count against partial-volume volume of FastSurfer,
budget_sources_v2.py) is part of what a label-count repeat measures, so it is drawn as a thin dotted bar under
the total of ON-Harmony (same-scanner SD) and MyConnectome (within one voxel size), never added. Column ranges are
fitted to their bars and labels (fit_xlim) with the same length per percent in every column. ON-Harmony's scanner part is the SD over all 8 scanners (the GE MR750 is not split off; it dominates that SD
in the deep structures). Next to each total the volume
equivalent in ml uses the mean volume of the structure measured in ON-Harmony (165 scans).

Values: Table tab:budget and claims C2/C4 of extension_draft.tex (copied, 2026-12-07) and sources_long.tsv
(budget_sources_v2.py: MR-ART motion SDs, SIMON image rotation, skull measure).

D: per-region within-person SD, median over datasets (budget_region_sd.py), on one ON-Harmony brain.

    python -I budget_main_figure_v2.py --mode mockup|full --out DIR --sources TSV
        [--region-sd TSV --brain-dir MRI_DIR --heat-max FLOAT]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

TEXT, TEXT2, GRID, BLANK = "#191919", "#666666", "#d9d9d9", "#f2f2f2"
# Categorical slots of the dataviz reference palette. Stack order puts green next to blue only: the pairs
# that touch in a bar (green|blue, blue|orange, orange|aqua) pass the validator in light mode.
ROT_COL = "#a9cdf2"  # pale blue: image rotation, drawn apart, not in the total
ROT_LABEL = "Image rotation, 4 copies (0, 1, 3, 5 degrees; not in total)"
SRC = {  # key: (legend label, colour, text colour inside the part)
    "repeat": ("Same-scanner repeat", "#257de0", "white"),
    # aqua next to blue passes the validator (violet did not); used only in the MyConnectome skull bar
    "geometry": ("Association with head position (MyConnectome skull; empirical, post hoc)", "#00b894", TEXT),
    "scanner": ("Scanner offset", "#f47230", TEXT),
    "protocol": ("Protocol change by voxel size (MyConnectome)", "#f2a600", TEXT),
    "motion": ("Head motion (MR-ART, worst score)", "#ee7fac", TEXT),
}
STACK = list(SRC)
GRID_SRC = ["repeat", "scanner", "protocol", "geometry", "motion", "rotation", "rounding"]  # only sources drawn in A-C
GRID_HEAD = {"repeat": "Repeat", "scanner": "Scanner", "protocol": "Protocol", "geometry": "Head position",
             "motion": "Motion",
             "rotation": "Image rotation", "rounding": "Rounding"}
GRID_COL = {"repeat": "#257de0", "scanner": "#f47230", "protocol": "#f2a600", "geometry": "#00b894",
            "motion": "#ee7fac",
            "rotation": ROT_COL, "rounding": "#257de0"}
ROUND_HATCH = "..."

COLS = ["skull", "cortex", "hippocampus", "amygdala", "thalamus"]
COL_TITLE = {"skull": "Skull measure", "cortex": "Cortex", "hippocampus": "Hippocampus", "amygdala": "Amygdala",
             "thalamus": "Thalamus"}
ML = {"cortex": 489.89, "hippocampus": 9.08, "amygdala": 3.69, "thalamus": 16.40}  # ON-Harmony means, 165 scans
# Rows grouped by kind of experiment (Kate's decision 2026-12-08); a group header takes HEADER_H of a row.
GROUPS = [
    ("Same people on different scanners", [
        ("simon", "SIMON", "1 person, 8 scanners"),
        ("srpbs", "SRPBS", "9 people, 11 sites, no repeats"),
        ("onh", "ON-Harmony", "20 people, 8 scanners"),
    ]),
    ("One scanner, repeated scans", [
        ("myc", "MyConnectome", "1 person, 20 sessions"),
        ("m4raw", "M4Raw", "0.3 T, 30 people, SynthSeg"),
    ]),
    ("Head motion", [
        ("mrart", "MR-ART", "125 people, worst motion score"),
    ]),
    ("Not yet in the budget", [
        ("maclaren", "Maclaren", "not segmented yet"),
        ("thp", "Traveling Human Phantom", "held out, not read"),
    ]),
]
HEADER_H = 0.6


def _layout():
    rows, ys, heads, y = [], [], [], -0.5
    for title, members in GROUPS:
        heads.append((title, y + HEADER_H / 2 + 0.05))
        y += HEADER_H
        for m in members:
            rows.append(m)
            ys.append(y + 0.5)
            y += 1.0
    return rows, ys, heads, y


ROWS, ROW_Y, GROUP_HEADS, Y_MAX = _layout()
STRUCT_I = {"hippocampus": 0, "amygdala": 1, "thalamus": 2, "cortex": 3}
# Table tab:budget (columns hippocampus, amygdala, thalamus, cortex)
T_ONH_REP = [0.90, 1.46, 0.84, 0.64]
T_ONH_SCAN = [2.91, 3.17, 1.59, 1.58]
T_ONH_NO750 = [0.82, 0.97, 1.01, 1.46]  # only for the caption: scanner SD without the MR750
T_MYC_REP = [1.11, 2.47, 1.51, 1.10]
T_SIMON_SCAN = [1.79, 3.31, 3.89, 2.15]
T_SRPBS_SCAN = [2.23, 3.76, 4.85, 3.45]


MYC_SKULL = ("protocol_split", "position_adjusted")


def values(src: pd.DataFrame, myc_skull: str) -> tuple[dict, dict, dict]:
    """parts[(row, col)] = {source: SD %} stacked into the total; rot[(row, col)] = image-rotation SD %, not in it;
    rnd[(row, col)] = rounding SD %, drawn dotted inside the repeat part.

    myc_skull (no default): "protocol_split" draws the MyConnectome skull as within / between voxel sizes;
    "position_adjusted" (Kate's variant B, 2026-12-09, post hoc) draws the SD after the head-position fit as the
    repeat and the head-position part as its own source; their quadrature total equals the raw SD (checked)."""
    if myc_skull not in MYC_SKULL:
        raise SystemExit(f"myc_skull must be one of {MYC_SKULL}, got {myc_skull!r}")
    def s(ds, st, so):
        r = src[(src.dataset == ds) & (src.structure == st) & (src.source == so)]
        if len(r) != 1:
            raise SystemExit(f"sources_long.tsv: {len(r)} rows for {ds}/{st}/{so}")
        return float(r.sd_pct.iloc[0])

    parts, rot, rnd = {}, {}, {}
    for st, i in STRUCT_I.items():
        # Image rotation: same image rotated and segmented again, 4 copies; drawn apart, never in the quadrature sum.
        rot[("simon", st)] = s("SIMON", st, "rotation")
        p = {"scanner": T_SIMON_SCAN[i]}
        if st == "hippocampus":
            # Kate's decision 2026-12-08 (post hoc): same-session repeat on the 7 sessions that pass the skull fit,
            # computed in budget_sources_v2.py and anchored there to claim C2; other structures not drawn
            p["repeat"] = s("SIMON", st, "repeat_skull_ok")
        parts[("simon", st)] = p
        parts[("srpbs", st)] = {"scanner": T_SRPBS_SCAN[i]}
        # ON-Harmony: scanner offset = SD over all 8 scanners (Table tab:budget); the MR750 is not split off
        parts[("onh", st)] = {"repeat": T_ONH_REP[i], "scanner": T_ONH_SCAN[i]}
        parts[("myc", st)] = {"repeat": s("MyConnectome", st, "repeat_within_protocol"),
                              "protocol": s("MyConnectome", st, "protocol")}
        total = np.hypot(*parts[("myc", st)].values())
        if abs(total - T_MYC_REP[i]) > 0.01:
            raise SystemExit(f"anchor: MyConnectome {st} split total {total:.3f} vs table {T_MYC_REP[i]}")
        # rounding inside the repeat: same-scanner SD for ON-Harmony, within one voxel size for MyConnectome
        rnd[("onh", st)] = s("ON-Harmony", st, "rounding_same_scanner")
        rnd[("myc", st)] = s("MyConnectome", st, "rounding_within_protocol")
        parts[("mrart", st)] = {"motion": s("MR-ART score 3", st, "motion")}
    for st in STRUCT_I:
        parts[("m4raw", st)] = {"repeat": s("M4Raw", st, "repeat")}
    parts[("onh", "skull")] = {"repeat": s("ON-Harmony", "skull", "repeat"),
                               "scanner": s("ON-Harmony", "skull", "scanner")}
    if ((src.dataset == "MyConnectome") & (src.structure == "skull")).any():
        if myc_skull == "protocol_split":
            parts[("myc", "skull")] = {"repeat": s("MyConnectome", "skull", "repeat_within_protocol"),
                                       "protocol": s("MyConnectome", "skull", "protocol")}
        else:
            parts[("myc", "skull")] = {"repeat": s("MyConnectome", "skull", "repeat_position_adjusted"),
                                       "geometry": s("MyConnectome", "skull", "head_position")}
            raw = s("MyConnectome", "skull", "repeat")
            if abs(np.hypot(*parts[("myc", "skull")].values()) - raw) > 0.001:
                raise SystemExit(f"MyConnectome skull: position split does not add up to the raw SD {raw:.3f}")
    elif myc_skull == "position_adjusted":
        raise SystemExit("position_adjusted needs MyConnectome skull rows in sources_long.tsv")
    parts[("simon", "skull")] = {"repeat": s("SIMON", "skull", "repeat"), "scanner": s("SIMON", "skull", "scanner")}
    parts[("mrart", "skull")] = {"motion": s("MR-ART score 3", "skull", "motion")}
    return parts, rot, rnd


# coverage: bar | inside (dotted, part of the repeat) | apart (own bar, not in total) | none | noseg | held
COVER = {
    "simon": dict(rounding="none", repeat="bar", scanner="bar", protocol="none", motion="none", rotation="apart"),
    "srpbs": dict(rounding="none", repeat="none", scanner="bar", protocol="none", motion="none", rotation="none"),
    "onh": dict(rounding="inside", repeat="bar", scanner="bar", protocol="none", motion="none", rotation="none"),
    "myc": dict(rounding="inside", repeat="bar", scanner="none", protocol="bar", motion="none", rotation="none"),
    "mrart": dict(rounding="none", repeat="none", scanner="none", protocol="none", motion="bar", rotation="none"),
    "m4raw": dict(rounding="none", repeat="bar", scanner="none", protocol="none", motion="none", rotation="none"),
    "maclaren": {k: "noseg" for k in GRID_SRC},
    "thp": {k: "held" for k in GRID_SRC},
}
for _c in COVER.values():
    _c.setdefault("geometry", "none")  # set to "bar" for MyConnectome by figure() in the position_adjusted mode

plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT, "hatch.linewidth": 1.0})
BAR_H = 0.42
SUB_H = 0.30  # sub-bar under the total: image rotation (SIMON) or rounding (ON-Harmony, MyConnectome)
ROUND_EDGE = "#257de0"
INSIDE_MIN = 6.0  # a single-part bar at least this long carries its total label inside (keeps columns narrow)
ML_DEC = {"cortex": 1, "hippocampus": 2, "amygdala": 2, "thalamus": 2}  # one ml precision per column
SUB_NOTE = {"rotation": "image rotation, not in total", "rounding": "rounding, part of the repeat"}
NOTE_COL = "cortex"  # the sub-bar's meaning is written once, in the first column that has the sub-bar


def fmt_pct(v: float) -> str:
    return f"{v:.2f}%" if v < 1 else f"{v:.1f}%"


def fmt_ml(tot: float, col: str) -> str:
    return f"≈ {tot * ML[col] / 100:.{ML_DEC[col]}f} ml"


def sub_bars(rot: dict, rnd: dict) -> dict:
    """(row, col) -> (kind, SD %) for the thin bar drawn under the stacked total."""
    out = {k: ("rotation", v) for k, v in rot.items()}
    out.update({k: ("rounding", v) for k, v in rnd.items()})
    return out


def draw_column(ax, col, parts, sub, xlim):
    """Draw one column; return the text artists whose right edge must fit inside xlim."""
    ax.set_xlim(0, xlim)
    ax.set_ylim(Y_MAX, -0.5)
    fit = []
    for r, (key, _, _) in zip(ROW_Y, ROWS):
        p = parts.get((key, col))
        if not p:
            if key not in ("maclaren", "thp"):
                ax.text(0.05, r - 0.1, "n.m.", va="center", ha="left", color=TEXT2, fontsize=12, style="italic")
            continue
        sb = sub.get((key, col))
        yc = r - 0.17 if sb else r - 0.1  # the total's line; a sub-bar row keeps its second line for the sub-bar
        var = sum(v * v for v in p.values())
        tot = np.sqrt(var)
        x = 0.0
        for s in STACK:
            if s not in p:
                continue
            w = p[s] ** 2 / var * tot
            gap = 0.04 if x > 0 else 0.0
            ax.add_patch(Rectangle((x + gap, yc - BAR_H / 2), max(w - gap, 0.0), BAR_H, color=SRC[s][1], lw=0))
            if len(p) > 1 and w >= 1.3:  # part values only in stacked bars; one part = the total label
                ax.text(x + gap + 0.12, yc, f"{p[s]:.1f}", va="center", ha="left", color=SRC[s][2], fontsize=12,
                        fontweight="bold")
            x += w
        ml = fmt_ml(tot, col) if col in ML else None
        if len(p) == 1 and tot >= INSIDE_MIN:  # long single-part bar: total and ml inside its right end
            anchor = ax.text(tot - 0.2, yc, ml or "", va="center", ha="right", color=TEXT, fontsize=12)
            ax.annotate(fmt_pct(tot), xy=(0, 0.5), xycoords=anchor, xytext=(-7, 0), textcoords="offset points",
                        va="center", ha="right", color=TEXT, fontsize=12, fontweight="bold")
        else:
            t = ax.text(x + 0.15, yc, fmt_pct(tot), va="center", ha="left", color=TEXT, fontsize=12,
                        fontweight="bold")
            fit.append(t)
            if ml:
                fit.append(ax.annotate(ml, xy=(1, 0.5), xycoords=t, xytext=(7, 0), textcoords="offset points",
                                       va="center", ha="left", color=TEXT2, fontsize=12))
        if sb:
            kind, v = sb
            ys = r + 0.25
            if kind == "rotation":
                ax.add_patch(Rectangle((0, ys - SUB_H / 2), v, SUB_H, color=ROT_COL, lw=0))
            else:
                ax.add_patch(Rectangle((0, ys - SUB_H / 2), v, SUB_H, facecolor="white", edgecolor=ROUND_EDGE,
                                       hatch=ROUND_HATCH, lw=0.9))
            t = ax.text(v + 0.15, ys, fmt_pct(v), va="center", ha="left", color=TEXT, fontsize=12)
            fit.append(t)
            if col == NOTE_COL:
                fit.append(ax.annotate(SUB_NOTE[kind], xy=(1, 0.5), xycoords=t, xytext=(7, 0),
                                       textcoords="offset points", va="center", ha="left", color=TEXT2,
                                       fontsize=12, style="italic"))
    # last tick at least 1% before the column edge, so it never runs into the next column's "0" (e.g. "40")
    ax.set_xticks(np.arange(0, xlim - 1.0 + 1e-9, 2))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([])
    title = COL_TITLE[col] + (f"\nmean {ML[col]:.3g} ml" if col in ML else "\nscale, no ml")
    fit.append(ax.set_title(title, loc="left", fontsize=12, color=TEXT))  # the column must also fit its title
    return fit


def draw_grid(ax, cover):
    ax.set_xlim(-0.5, len(GRID_SRC) - 0.5)
    ax.set_ylim(Y_MAX, -0.5)
    ax.axis("off")
    for j, s in enumerate(GRID_SRC):
        ax.text(j - 0.1, -0.55, GRID_HEAD[s], ha="left", va="bottom", fontsize=12, color=TEXT, rotation=40,
                rotation_mode="anchor")
    for r, (key, _, _) in zip(ROW_Y, ROWS):
        c = cover[key]
        if key in ("maclaren", "thp"):
            ax.text((len(GRID_SRC) - 1) / 2, r, "not segmented yet" if key == "maclaren" else "held out for RQ5",
                    ha="center", va="center", color=TEXT2, fontsize=12, style="italic")
            continue
        for j, s in enumerate(GRID_SRC):
            col, kind = GRID_COL[s], c[s]
            box = (j - 0.34, r - 0.27)
            if kind in ("bar", "apart"):
                ax.add_patch(Rectangle(box, 0.68, 0.54, color=col, lw=0))
            elif kind == "inside":
                ax.add_patch(Rectangle(box, 0.68, 0.54, facecolor="white", edgecolor=ROUND_EDGE, hatch=ROUND_HATCH,
                                       lw=0.9))
            else:
                ax.add_patch(Rectangle(box, 0.68, 0.54, facecolor=BLANK, edgecolor=GRID, lw=0.8))


def brain_placeholder(ax):
    ax.axis("off")
    ax.text(0.5, 0.5, "D  brain heatmap (rendered in the full figure)", ha="center", va="center", fontsize=13,
            color=TEXT2, transform=ax.transAxes)


COL_GAP = 1.2  # % units of empty room after the widest label of a column, before the next column's zero


def _top_axes(fig, xlim):
    widths = [xlim[c] for c in COLS]
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.5], left=0.115, right=0.975, top=0.845, bottom=0.02,
                             hspace=0.36)
    top = outer[0].subgridspec(1, 2, width_ratios=[sum(widths), 15.5], wspace=0.05)
    cols = top[0].subgridspec(1, len(COLS), width_ratios=widths, wspace=0.0)
    return outer, top, {c: fig.add_subplot(cols[0, i]) for i, c in enumerate(COLS)}


def fit_xlim(parts, sub, iters=6):
    """Column ranges in % units: each column is as wide as its bars and labels need, and every column keeps the
    same length per percent (width ratios = ranges). Text has a fixed size in pixels, so the ranges are found by
    drawing, measuring the right edge of every label in data units, and repeating until they stop changing."""
    xlim = {c: 8.0 for c in COLS}
    for _ in range(iters):
        fig = plt.figure(figsize=(24, 14), dpi=150)
        _, _, axes = _top_axes(fig, xlim)
        fits = {c: draw_column(axes[c], c, parts, sub, xlim[c]) for c in COLS}
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        new = {}
        for c in COLS:
            inv = axes[c].transData.inverted()
            right = max([inv.transform((t.get_window_extent(rend).x1, 0))[0] for t in fits[c]] + [0.0])
            bars = max(np.sqrt(sum(v * v for v in p.values())) for (k, cc), p in parts.items() if cc == c)
            new[c] = max(right, bars, 2.0) + COL_GAP
        plt.close(fig)
        if all(abs(new[c] - xlim[c]) < 0.02 for c in COLS):
            break
        xlim = new
    return new


def myc_position_footnote(raw, parts, regression_tsv):
    """Footnote lines of the position-adjusted MyConnectome skull bar. The wording is empirical (an association,
    no mechanism). Correlations come from position_regression.tsv (block "all 20 Skyra"); the two bar parts
    combine in quadrature. The statement on the other datasets is from bone_headpos_v1 (2026-12-08)."""
    t = pd.read_csv(regression_tsv, sep="	")
    t = t[t.block == "all 20 Skyra"].set_index("measure")["r"]
    r = {m: float(t.loc[m]) for m in ("shell_vol", "brain_labels_pct", "cortex_pct", "hippocampus_pct")}
    return [
        "MyConnectome skull (empirical, post hoc, exploratory): the skull-cap scale is associated with the head's "
        f"up-down position in the scanner (r = {r['shell_vol']:.2f}). Bar: SD {parts['repeat']:.2f}% after a linear "
        f"adjustment for position and {parts['geometry']:.2f}% position part;",
        f"they combine in quadrature, sqrt({parts['repeat']:.2f}² + {parts['geometry']:.2f}²) = {raw:.2f}%, the raw "
        f"SD of 20 sessions. Total brain label volume is associated too (r = {r['brain_labels_pct']:.2f}), cortex "
        f"weakly (r = {r['cortex_pct']:.2f}), hippocampus not (r = {r['hippocampus_pct']:.2f}); brain bars are not "
        "adjusted.",
        "No negative association within scanner model (SIMON), within person (ON-Harmony) or motion vs still "
        "(MR-ART). In MyConnectome, position and protocol are confounded; the cause is not established.",
    ]


def figure(mode, out, sources, myc_skull, brain_fn=None, position_regression=None):
    if myc_skull == "position_adjusted" and position_regression is None:
        raise SystemExit("position_adjusted needs position_regression.tsv for the footnote")
    src = pd.read_csv(sources, sep="\t")
    parts, rot, rnd = values(src, myc_skull)
    cover = {k: dict(v) for k, v in COVER.items()}
    if myc_skull == "position_adjusted":
        cover["myc"]["geometry"] = "bar"
    sub = sub_bars(rot, rnd)
    xlim = fit_xlim(parts, sub)
    fig = plt.figure(figsize=(24, 14), dpi=150)
    outer, top, axes = _top_axes(fig, xlim)
    for c in COLS:
        draw_column(axes[c], c, parts, sub, xlim[c])
    a0 = axes["skull"]
    for title, yh in GROUP_HEADS:
        a0.text(0.004, yh, title, transform=blended_transform_factory(fig.transFigure, a0.transData), ha="left",
                va="center", fontsize=13, color=TEXT, style="italic")
        for c in COLS:
            axes[c].axhline(yh + 0.22, color="#cfcfcf", lw=0.8, zorder=0)
    for r, (key, name, subl) in zip(ROW_Y, ROWS):
        a0.text(-0.06, r - 0.13, name, transform=a0.get_yaxis_transform(), ha="right", va="center", fontsize=12,
                color=TEXT, fontweight="bold")
        a0.text(-0.06, r + 0.22, subl, transform=a0.get_yaxis_transform(), ha="right", va="center", fontsize=12,
                color=TEXT2)
    for c, letter, label in (("skull", "A", "Bone"), ("cortex", "B", "Cortex"),
                             ("hippocampus", "C", "Deep structures")):
        axes[c].annotate(f"{letter}  {label}", (0, 1.13), xycoords="axes fraction", fontsize=15,
                         fontweight="bold", color=TEXT)
    adj = myc_skull == "position_adjusted"
    y_cap = axes["skull"].get_position().y0 - (0.034 if adj else 0.04)
    step = 0.0145 if adj else 0.018  # seven footnote lines have to stay above the panel D title
    fig.text(axes["skull"].get_position().x0, y_cap, "total SD in % of the structure volume, same scale in every column "
             "(sqrt of the sum of squared SDs; parts proportional to the share of variance)",
             fontsize=12, color=TEXT2)
    fig.text(axes["skull"].get_position().x0, y_cap - 1 * step, "SRPBS: the files that looked like repeats on one scanner "
             "are copies of one image (removed), so its bar holds the scanner offset only. M4Raw was segmented with SynthSeg (cortex = cerebral cortex), all others with "
             "FastSurfer.", fontsize=12, color=TEXT2)
    brain_only = " (brain structures)" if myc_skull == "position_adjusted" else ""
    fig.text(axes["skull"].get_position().x0, y_cap - 2 * step, f"MyConnectome{brain_only}: variance of 20 sessions split "
             "within / between voxel sizes (0.9 mm n=4, 0.8 mm n=14, 0.7 and 1.0 mm n=1). TR, TI, water excitation "
             "and the period change too.", fontsize=12, color=TEXT2)
    fig.text(axes["skull"].get_position().x0, y_cap - 3 * step, "ON-Harmony: the scanner offset is the SD over all 8 "
             "scanners; the GE MR750 dominates it in the deep structures (hippocampus scanner SD "
             f"{T_ONH_SCAN[0]:.1f}% with the MR750, {T_ONH_NO750[0]:.1f}% without; amygdala {T_ONH_SCAN[1]:.1f}% and "
             f"{T_ONH_NO750[1]:.1f}%).", fontsize=12, color=TEXT2)
    if adj:
        raw = float(src[(src.dataset == "MyConnectome") & (src.structure == "skull") & (src.source == "repeat")]
                    .sd_pct.iloc[0])
        for k, line in enumerate(myc_position_footnote(raw, parts[("myc", "skull")], position_regression), 4):
            fig.text(axes["skull"].get_position().x0, y_cap - k * step, line, fontsize=12, color=TEXT2)
    axg = fig.add_subplot(top[1])
    draw_grid(axg, cover)
    axg.annotate("Sources measured per dataset", (0, 1.2), xycoords="axes fraction", fontsize=15,
                 fontweight="bold", color=TEXT)
    axb = fig.add_subplot(outer[1])
    if brain_fn is None:
        brain_placeholder(axb)
    else:
        brain_fn(fig, axb)
        axb.annotate("D  Within-person SD by region, median over 4 datasets (all sources together)", (0, 0.93 if adj else 0.96),
                     xycoords="axes fraction", fontsize=15, fontweight="bold", color=TEXT)
    handles = [Patch(color=SRC[s][1], label=SRC[s][0]) for s in STACK]
    handles += [Patch(color=ROT_COL, label=ROT_LABEL),
                Patch(facecolor="white", edgecolor=ROUND_EDGE, hatch=ROUND_HATCH, lw=0.9,
                      label="Rounding (voxel discretization, exploratory; part of the repeat, not added)"),
                Patch(facecolor=BLANK, edgecolor=GRID, label="not measured (n.m.)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=4, frameon=False,
               fontsize=12, handlelength=1.6, columnspacing=1.4)
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"budget_main_figure_v2_{mode}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    pd.DataFrame([dict(dataset=k, structure=c, source=s, sd_pct=v) for (k, c), p in parts.items()
                  for s, v in p.items()] + [dict(dataset=k, structure=c, source="rotation_apart", sd_pct=v)
                                            for (k, c), v in rot.items()]
                 + [dict(dataset=k, structure=c, source="rounding_inside_repeat", sd_pct=v) for (k, c), v in rnd.items()]).to_csv(out / f"figure_values_{mode}.tsv", sep="\t", index=False,
                                                 float_format="%.3f")
    return png


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["mockup", "full"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sources", required=True, type=Path)
    p.add_argument("--region-sd", type=Path)
    p.add_argument("--brain-dir", type=Path)
    p.add_argument("--heat-max", type=float)
    p.add_argument("--myc-skull", required=True, choices=MYC_SKULL,
                   help="MyConnectome skull bar: protocol split (before 2026-12-09) or position-adjusted (variant B)")
    p.add_argument("--position-regression", type=Path,
                   help="position_regression.tsv; required with --myc-skull position_adjusted")
    a = p.parse_args()
    if a.myc_skull == "position_adjusted" and not a.position_regression:
        p.error("--myc-skull position_adjusted needs --position-regression")
    brain_fn = None
    a.out.mkdir(parents=True, exist_ok=True)  # the brain panel writes brain_views.npz before the figure is saved
    if a.region_sd or a.mode == "full":
        if not (a.region_sd and a.brain_dir and a.heat_max):
            p.error("the brain panel needs --region-sd, --brain-dir and --heat-max")
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
        from budget_brain_panel import make_brain_fn  # noqa: PLC0415
        brain_fn = make_brain_fn(a.region_sd, a.brain_dir, a.heat_max, a.out)
    png = figure(a.mode, a.out, a.sources, a.myc_skull, brain_fn, a.position_regression)
    (a.out / f"run_config_{a.mode}.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(png)


if __name__ == "__main__":
    main()
