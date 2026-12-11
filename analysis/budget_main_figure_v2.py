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
GRID_SRC = ["repeat", "scanner", "protocol", "geometry", "motion", "rotation", "rounding"]  # only sources drawn in the bar panels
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
        ("simon", "SIMON", "1 person, 8 scanner models"),
        ("srpbs", "SRPBS", "9 people, 11 sites, no repeats"),
        ("onh", "ON-Harmony", "20 people, 8 scanners"),
    ]),
    ("One scanner, repeated scans", [
        ("myc", "MyConnectome", "1 person, 20 sessions"),
        ("m4raw", "M4Raw", "0.3 T, 30 people, SynthSeg"),
    ]),
    ("Head motion", [
        ("mrart", "MR-ART", "125 people, worst motion score"),
        # v0.21: paper layout draws the nod / PMC off / wore cell from motion_by_cell.tsv (--ds004332-motion)
        ("ds004332", "ds004332", "head nodding and shaking"),
    ]),
    ("Not yet in the budget", [
        ("maclaren", "Maclaren", "not segmented yet"),
        ("thp", "Traveling Human Phantom", "held out, not read"),
    ]),
]
HEADER_H = 0.6
PENDING_KEYS = ("maclaren", "thp")  # rows kept as "pending" while they have no numbers (GOALS G2); v0.21: ds004332 drawn


def _layout(groups=GROUPS):
    rows, ys, heads, y = [], [], [], -0.5
    for title, members in groups:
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
    # v0.15: SRPBS skull (scanner offset, reference ATTd1) and M4Raw skull (repeat, side walls only) when
    # budget_sources_v2.py wrote their rows; Maclaren and THP skull cells (v0.18) below
    if ((src.dataset == "SRPBS") & (src.structure == "skull") & (src.source == "scanner")).any():
        parts[("srpbs", "skull")] = {"scanner": s("SRPBS", "skull", "scanner")}
    if ((src.dataset == "M4Raw") & (src.structure == "skull")).any():
        parts[("m4raw", "skull")] = {"repeat": s("M4Raw", "skull", "repeat")}
    # v0.14: Maclaren (repeat) and the held-out THP (RQ5 model: residual as repeat, site with person-by-site as
    # scanner) are drawn when budget_sources_v2.py wrote their rows; without rows they stay pending rows
    if ((src.dataset == "Maclaren") & (src.structure != "skull")).any():
        for st in STRUCT_I:
            parts[("maclaren", st)] = {"repeat": s("Maclaren", st, "repeat")}
    if ((src.dataset == "Maclaren") & (src.structure == "skull")).any():
        parts[("maclaren", "skull")] = {"repeat": s("Maclaren", "skull", "repeat")}
    if ((src.dataset == "THP") & (src.structure != "skull")).any():
        for st in STRUCT_I:
            parts[("thp", st)] = {"repeat": s("THP", st, "repeat"), "scanner": s("THP", st, "scanner")}
    # v0.18: THP skull (exploratory, post hoc) draws the scanner offset only, as SRPBS; the all-scans value
    # (scanner_all_scans) is in the caption, not drawn
    if ((src.dataset == "THP") & (src.structure == "skull") & (src.source == "scanner")).any():
        parts[("thp", "skull")] = {"scanner": s("THP", "skull", "scanner")}
    return parts, rot, rnd


def has_data(parts, key) -> bool:
    """A row is drawn with bars when it has a value in at least one column; otherwise it is a pending row."""
    return any((key, c) in parts for c in COLS)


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
    "ds004332": {k: "none" for k in GRID_SRC},  # paper layout: motion "bar" once its row has numbers (v0.21)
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


# Style of the original 24 x 14 in layout; PAPER_STYLE (below) is the print-size layout of --layout paper.
FULL_STYLE = dict(fs=12, bar_h=BAR_H, sub_h=SUB_H, part_min=1.3, inside_min=INSIDE_MIN, ml=True, notes=True,
                  pad=0.15, part_pad=0.12, gap=0.04, tick_step=2, grid_lw=0.8, title_fn=None)


def draw_column(ax, col, parts, sub, xlim, lay=None, st=None):
    """Draw one column; return the text artists whose right edge must fit inside xlim.

    lay = (rows, row_y, y_max) of the row layout (default: all GROUPS); st = style dict (default FULL_STYLE)."""
    rows, row_y, y_max = lay or (ROWS, ROW_Y, Y_MAX)
    st = st or FULL_STYLE
    fs = st["fs"]
    ax.set_xlim(0, xlim)
    ax.set_ylim(y_max, -0.5)
    fit = []
    for r, (key, _, _) in zip(row_y, rows):
        p = parts.get((key, col))
        if not p:
            if key not in PENDING_KEYS or has_data(parts, key):
                ax.text(0.05, r - 0.1, "n.m.", va="center", ha="left", color=TEXT2, fontsize=fs, style="italic")
            continue
        sb = sub.get((key, col))
        yc = r - 0.17 if sb else r - 0.1  # the total's line; a sub-bar row keeps its second line for the sub-bar
        var = sum(v * v for v in p.values())
        tot = np.sqrt(var)
        x = 0.0
        bar_h, pad = st["bar_h"], st["pad"]
        for s in STACK:
            if s not in p:
                continue
            w = p[s] ** 2 / var * tot
            gap = st["gap"] if x > 0 else 0.0
            ax.add_patch(Rectangle((x + gap, yc - bar_h / 2), max(w - gap, 0.0), bar_h, color=SRC[s][1], lw=0))
            if len(p) > 1 and w >= st["part_min"]:  # part values only in stacked bars; one part = the total label
                ax.text(x + gap + st["part_pad"], yc, f"{p[s]:.1f}", va="center", ha="left", color=SRC[s][2],
                        fontsize=fs, fontweight="bold")
            x += w
        ml = fmt_ml(tot, col) if (col in ML and st["ml"]) else None
        if len(p) == 1 and tot >= st["inside_min"]:  # long single-part bar: total (and ml) inside its right end
            anchor = ax.text(tot - 0.2, yc, ml or "", va="center", ha="right", color=TEXT, fontsize=fs)
            ax.annotate(fmt_pct(tot), xy=(0, 0.5), xycoords=anchor, xytext=(-7 if ml else 0, 0),
                        textcoords="offset points", va="center", ha="right", color=TEXT, fontsize=fs,
                        fontweight="bold")
        else:
            t = ax.text(x + pad, yc, fmt_pct(tot), va="center", ha="left", color=TEXT, fontsize=fs,
                        fontweight="bold")
            fit.append(t)
            if ml:
                fit.append(ax.annotate(ml, xy=(1, 0.5), xycoords=t, xytext=(7, 0), textcoords="offset points",
                                       va="center", ha="left", color=TEXT2, fontsize=fs))
        if sb:
            kind, v = sb
            ys = r + 0.25
            sub_h = st["sub_h"]
            if kind == "rotation":
                ax.add_patch(Rectangle((0, ys - sub_h / 2), v, sub_h, color=ROT_COL, lw=0))
            else:
                ax.add_patch(Rectangle((0, ys - sub_h / 2), v, sub_h, facecolor="white", edgecolor=ROUND_EDGE,
                                       hatch=ROUND_HATCH, lw=0.9 * fs / 12))
            t = ax.text(v + pad, ys, fmt_pct(v), va="center", ha="left", color=TEXT, fontsize=fs)
            fit.append(t)
            if col == NOTE_COL and st["notes"]:
                fit.append(ax.annotate(SUB_NOTE[kind], xy=(1, 0.5), xycoords=t, xytext=(7, 0),
                                       textcoords="offset points", va="center", ha="left", color=TEXT2,
                                       fontsize=fs, style="italic"))
    # last tick at least 1% before the column edge, so it never runs into the next column's "0" (e.g. "40")
    ax.set_xticks(np.arange(0, xlim - st.get("tick_margin", 1.0) + 1e-9, st["tick_step"]))
    ax.grid(axis="x", color=GRID, lw=st["grid_lw"])
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([])
    if st["title_fn"] is None:
        title = COL_TITLE[col] + (f"\nmean {ML[col]:.3g} ml" if col in ML else "\nscale, no ml")
    else:
        title = st["title_fn"](col)
    fit.append(ax.set_title(title, loc="left", fontsize=fs, color=TEXT))  # the column must also fit its title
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


def fit_xlim(parts, sub, iters=40, layout="full"):  # v0.21: 12 -> 40, the title-limited paper columns converge slowly
    """Column ranges in % units: each column is as wide as its bars and labels need, and every column keeps the
    same length per percent (width ratios = ranges). Text has a fixed size in pixels, so the ranges are found by
    drawing, measuring the right edge of every label in data units, and repeating until they stop changing.
    layout "paper" measures in the print-size figure (paper_axes, PAPER_STYLE) instead of the 24 x 14 in one."""
    xlim = {c: 8.0 for c in COLS}
    gap = PAPER_COL_GAP if layout == "paper" else COL_GAP
    for _ in range(iters):
        if layout == "paper":
            fig = plt.figure(figsize=(PAPER_W, PAPER_H), dpi=300)
            axes = paper_axes(fig, xlim)
            fits = {c: draw_column(axes[c], c, parts, sub, xlim[c], PAPER_LAY, PAPER_STYLE) for c in COLS}
        else:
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
            new[c] = max(right, bars, 2.0) + gap
        plt.close(fig)
        if all(abs(new[c] - xlim[c]) < 0.02 for c in COLS):
            break
        xlim = new
    return new


# ---- print-size layout (--layout paper; v3 2026-12-09, Kate: "the old ones are better everywhere") ---------
# The layout of commit 35d25e2 (the 24 x 14 in figure) redrawn at the 6.3 in text width with every text >= 7 pt:
# legend, panels B-D with dataset names and subtitles, numbers inside the parts of stacked bars, the
# image-rotation and rounding sub-bars, the coverage grid of measured sources on the right; since v0.7 the brain
# strip is panel A at the top. Left out because they do not fit at 7 pt: the ml equivalents next to the totals (the column headers keep
# the mean volume) and the footnote lines (their content is in the caption and Appendix app:fig1).
# Rows without data stay in the figure (Kate, 2026-12-09): Maclaren is pending its visual QC; the THP row carries the measured RQ5
# verdict from thp_rq5_verdict.tsv (passed explicitly, no default). THP volumes are never read here.
PAPER_STRETCH = 0.50  # in, v0.22 (Kate): taller bar panels; added to the canvas and to the top of the rows
PAPER_W, PAPER_H = 6.3, 5.60 + PAPER_STRETCH  # v0.18: +0.24 in for the ds004332 row (same row height as v0.17)
PAPER_NAME_FS, PAPER_SUB_FS = 8, 7  # v0.22 (Kate): description line smaller than the dataset name; >= 7 pt kept
PAPER_SUBTITLE = {"srpbs": "9 people, 11 sites", "mrart": "125 people, worst score", "thp": "5 people, 8 sites, held out",
                  "maclaren": "3 people, 40 scans each", "ds004332": "22 people, nodding, no correction"}
MACLAREN_PAPER_TEXT = "pending"  # only when the sources table has no Maclaren rows
DS004332_PAPER_TEXT = "pending: segmented, quality check not finished"  # only used if ds004332 had no numbers (v0.18)
PAPER_NAME = {"thp": "THP"}  # acronym defined in the paper text
# v0.14: Maclaren joins the repeated-scan rows; the THP row is the held-out test of RQ5
_PAPER_ORDER = [("Same people on different scanners", ["simon", "srpbs", "onh"]),
                ("One scanner, repeated scans", ["myc", "m4raw", "maclaren"]),
                ("Head motion", ["mrart", "ds004332"]),
                ("Held-out test (RQ5)", ["thp"])]
_ALL = {k: (n, sub) for _, members in GROUPS for k, n, sub in members}
PAPER_GROUPS = [(title, [(k, PAPER_NAME.get(k, _ALL[k][0]), PAPER_SUBTITLE.get(k, _ALL[k][1])) for k in keys])
                for title, keys in _PAPER_ORDER]
PAPER_LAY = _layout(PAPER_GROUPS)[0], _layout(PAPER_GROUPS)[1], _layout(PAPER_GROUPS)[3]
PAPER_HEADS = _layout(PAPER_GROUPS)[2]
PAPER_COL_GAP = 1.0  # % units of air after a column's widest label (v0.22: 0.7 -> 1.0, bold titles)
PAPER_NAME_W = 1.72  # in, dataset names and subtitles left of the first column (v0.21: ds004332 subtitle)
PAPER_GRID_W = 0.9  # in, coverage grid right of the bars (v0.21: 1.0 -> 0.9 for the wider name area)
PAPER_GRID_GAP = 0.10  # in, between the last bar column and the grid
PAPER_RIGHT = 0.04  # in, right margin
# v0.7 (2026-12-09, Kate: render first): the brain strip is panel A at the top; the legend, bar panels B-D and the
# grid sit below it, shifted down by PAPER_BRAIN_BLOCK. Canvas size and font sizes are those of v0.6.
PAPER_BRAIN_H = 1.0  # in, panel A strip at the top
PAPER_BRAIN_BLOCK = 1.25  # in, title + strip + air above the legend
PAPER_ROWS_TOP, PAPER_ROWS_BOTTOM = 4.42 + PAPER_STRETCH - PAPER_BRAIN_BLOCK, 1.66 - PAPER_BRAIN_BLOCK  # in, from the figure bottom
PAPER_RC = {"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
            "xtick.color": TEXT2, "ytick.color": TEXT, "hatch.linewidth": 0.5, "axes.titlepad": 2.0,
            "xtick.major.size": 2.0, "xtick.major.pad": 1.5, "xtick.major.width": 0.5, "xtick.labelsize": 7,
            "axes.linewidth": 0.5}
PAPER_LEGEND = {"repeat": "Same-scanner repeat", "geometry": "Head position (MyConnectome skull, post hoc)",
                "scanner": "Scanner offset", "protocol": "Protocol change by voxel size (MyConnectome)",
                "motion": "Head motion (MR-ART worst score; ds004332 nodding)"}
PAPER_GRID_HEAD = {"geometry": "Position", "rotation": "Rotation"}  # short, so the vertical heads fit
PAPER_ROT_LABEL = "Image rotation, 4 copies (not in total)"
PAPER_ROUND_LABEL = "Rounding (part of the repeat, not added)"


PAPER_COL_NAME = {"skull": "Skull"}  # v0.22 (Kate): short bold column names


def paper_title(col):
    """Two-line column title: the structure name in bold (mathtext, DejaVu Sans), the scale line in regular."""
    name = PAPER_COL_NAME.get(col, COL_TITLE[col])
    second = "scale, no ml" if col == "skull" else f"mean {ML[col]:.3g} ml"
    return f"$\\mathbf{{{name}}}$\n{second}"


# part_min 3.0: a part carries its own SD when it is at least 3.0 % units long (v0.21: the ds004332 amygdala bar
# (20.4%) shrinks the shared scale, and "2.9" no longer fits a 2.8-unit part); tick_step 5 for the same reason; inside_min 10.5: only bars of at
# least 10.5 % units (ds004332 amygdala) carry their total inside;
PAPER_STYLE = dict(fs=7, bar_h=0.46, sub_h=0.28, part_min=3.0, inside_min=10.5, ml=False, notes=False,
                   pad=0.45, part_pad=0.1, gap=0.06, tick_step=5, tick_margin=3.0, grid_lw=0.5, title_fn=paper_title)


def paper_axes(fig, xlim):
    """One axes per column, side by side, width proportional to its % range (same length per percent)."""
    W, H = fig.get_size_inches()
    x0, x1 = PAPER_NAME_W / W, 1 - (PAPER_RIGHT + PAPER_GRID_W + PAPER_GRID_GAP) / W
    y0, y1 = PAPER_ROWS_BOTTOM / H, PAPER_ROWS_TOP / H
    tot = sum(xlim[c] for c in COLS)
    axes, x = {}, x0
    for c in COLS:
        w = (x1 - x0) * xlim[c] / tot
        axes[c] = fig.add_axes([x, y0, w, y1 - y0])
        x += w
    return axes


def thp_row_text(thp):
    """(text in the bar area, text in the grid area) of the THP row: the measured RQ5 hippocampus verdict from the
    primary row of thp_rq5_verdict.tsv; None (explicit 'pending') says pending. No volume is read."""
    if thp is None:
        return "RQ5 test pending", "held out for RQ5"
    h = thp[thp["structure"] == "hippocampus"]
    if len(h) != 1:
        raise SystemExit("THP verdict: expected one primary hippocampus row")
    h = h.iloc[0]
    inside = h["ci_lo"] <= h["predicted_sd_pct"] <= h["ci_hi"]
    bar = (f"RQ5, hippocampus: predicted {h['predicted_sd_pct']:.2f}%, observed {h['observed_sd_pct']:.2f}%\n"
           f"(95% interval of the observed value {h['ci_lo']:.2f} to {h['ci_hi']:.2f})")
    return bar, "prediction " + ("inside" if inside else "outside") + "\nthe interval"


def pending_text(key, thp_text):
    """Text of a pending row (bar area or grid area)."""
    return {"maclaren": MACLAREN_PAPER_TEXT, "ds004332": DS004332_PAPER_TEXT}.get(key, thp_text)


def draw_grid_paper(ax, cover, thp_grid, pending=PENDING_KEYS):
    rows, row_y, y_max = PAPER_LAY
    ax.set_xlim(-0.5, len(GRID_SRC) - 0.5)
    ax.set_ylim(y_max, -0.5)
    ax.axis("off")
    for j, s in enumerate(GRID_SRC):
        ax.text(j, -0.45, PAPER_GRID_HEAD.get(s, GRID_HEAD[s]), ha="center", va="bottom", fontsize=7,
                color=TEXT, rotation=90)
    for r, (key, _, _) in zip(row_y, rows):
        if key in pending:
            ax.text((len(GRID_SRC) - 1) / 2, r - 0.1, "pending" if key == "ds004332" else pending_text(key, thp_grid),
                    ha="center", va="center", color=TEXT2, fontsize=7, style="italic")
            continue
        for j, s in enumerate(GRID_SRC):
            col, kind = GRID_COL[s], cover[key][s]
            box = (j - 0.34, r - 0.1 - 0.3)
            if kind in ("bar", "apart"):
                ax.add_patch(Rectangle(box, 0.68, 0.6, color=col, lw=0))
            elif kind == "inside":
                ax.add_patch(Rectangle(box, 0.68, 0.6, facecolor="white", edgecolor=ROUND_EDGE, hatch=ROUND_HATCH,
                                       lw=0.5))
            else:
                ax.add_patch(Rectangle(box, 0.68, 0.6, facecolor=BLANK, edgecolor=GRID, lw=0.5))


DS004332_CELL = dict(variant="a_all", condition="nod", pmc="off", rec="wore")  # Kate 2026-12-10, decision 1a


def ds004332_parts(tsv) -> dict:
    """parts[("ds004332", col)] = {"motion": SD %} of the nod / PMC off / wore cell of ds004332_motion.py's
    motion_by_cell.tsv (SD, ddof=1, of the simple % change from the same person's still scan). The path is passed
    explicitly; there is no default file. The skull cell comes from ds004332_skull_parts (v0.25)."""
    d = pd.read_csv(tsv, sep=chr(9))
    cell = d
    for k, v in DS004332_CELL.items():
        cell = cell[cell[k] == v]
    parts = {}
    for st in STRUCT_I:
        r = cell[cell["short"] == st]
        if len(r) != 1:
            raise SystemExit(f"motion_by_cell.tsv: {len(r)} rows for {DS004332_CELL} / {st}")
        parts[("ds004332", st)] = {"motion": float(r.sd_pct.iloc[0])}
    return parts


def ds004332_skull_parts(tsv) -> dict:
    """parts[("ds004332", "skull")] = {"motion": SD %} from skull_cell.tsv of
    analysis/v22_limitations/skull_ds004332.py (one row, the nod / PMC off / wore cell; SD, ddof=1, of
    100 (scale^3 - 1) against the same person's still scan, as the MR-ART skull cells). v0.25: replaces "n.m."."""
    d = pd.read_csv(tsv, sep=chr(9))
    if len(d) != 1 or "sd_pct" not in d.columns:
        raise SystemExit(f"skull_cell.tsv: expected one row with sd_pct, got {len(d)} rows")
    if "nod / PMC off / wore" not in str(d["cell"].iloc[0]):
        raise SystemExit(f"skull_cell.tsv: cell {d['cell'].iloc[0]!r} is not the nod / PMC off / wore cell")
    return {("ds004332", "skull"): {"motion": float(d["sd_pct"].iloc[0])}}


def figure_paper(out, sources, myc_skull, thp, brain_fn, ds004332, ds004332_skull=None):
    """Print-size main figure in the 35d25e2 layout (6.3 x PAPER_H in): panel A brain strip on top
    (brain_fn(fig, ax, paper=True)), legend, panels B-D with sub-bars and part values, coverage grid. thp: primary rows of
    thp_rq5_verdict.tsv or None for an explicit 'pending'. ds004332: path of motion_by_cell.tsv (required). Writes PNG (300 dpi), PDF and figure_values_paper.tsv
    (same rows as figure_values_full.tsv)."""
    src = pd.read_csv(sources, sep="\t")
    parts, rot, rnd = values(src, myc_skull)
    parts.update(ds004332_parts(ds004332))
    if ds004332_skull is not None:  # None: the CLI was given 'none' explicitly, the skull cell stays "n.m."
        parts.update(ds004332_skull_parts(ds004332_skull))
    if thp is None:  # explicit 'pending': the THP row is drawn as pending even if the table has its rows
        parts = {k: v for k, v in parts.items() if k[0] != "thp"}
    elif has_data(parts, "thp"):  # anchor: the drawn THP hippocampus total is the observed RQ5 SD
        h = thp[thp["structure"] == "hippocampus"]["observed_sd_pct"]
        tot = float(np.hypot(*parts[("thp", "hippocampus")].values()))
        if len(h) != 1 or abs(tot - float(h.iloc[0])) > 0.01:
            raise SystemExit(f"anchor: THP hippocampus total {tot:.3f} vs observed RQ5 SD {h.tolist()}")
    cover = {k: dict(v) for k, v in COVER.items()}
    if myc_skull == "position_adjusted":
        cover["myc"]["geometry"] = "bar"
    if has_data(parts, "maclaren"):
        cover["maclaren"] = dict(COVER["m4raw"])
    if has_data(parts, "ds004332"):
        cover["ds004332"] = dict(COVER["mrart"])
    if has_data(parts, "thp"):
        cover["thp"] = dict(COVER["srpbs"], repeat="bar")
    pending = tuple(k for k in PENDING_KEYS if not has_data(parts, k))
    sub = sub_bars(rot, rnd)
    thp_bar, thp_grid = thp_row_text(thp)
    with plt.rc_context(PAPER_RC):
        xlim = fit_xlim(parts, sub, layout="paper")
        fig = plt.figure(figsize=(PAPER_W, PAPER_H), dpi=300)
        axes = paper_axes(fig, xlim)
        for c in COLS:
            draw_column(axes[c], c, parts, sub, xlim[c], PAPER_LAY, PAPER_STYLE)
        a0 = axes["skull"]
        rows, row_y, _ = PAPER_LAY
        fig_x = blended_transform_factory(fig.transFigure, a0.transData)
        for title, yh in PAPER_HEADS:
            fig.text(0.04 / PAPER_W, yh, title, transform=fig_x, ha="left", va="center", fontsize=7, color=TEXT,
                     style="italic", zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
            for c in COLS:
                axes[c].axhline(yh + 0.24, color="#cfcfcf", lw=0.5, zorder=0)
        name_x = 0.08 / PAPER_W  # v0.22 (Kate): names left-aligned, indented under the italic group heads
        for r, (key, name, subl) in zip(row_y, rows):
            a0.text(name_x, r - 0.2, name, transform=fig_x, ha="left", va="center", fontsize=PAPER_NAME_FS,
                    color=TEXT, fontweight="bold")
            a0.text(name_x, r + 0.25, subl, transform=fig_x, ha="left", va="center", fontsize=PAPER_SUB_FS,
                    color=TEXT2)
            if key in pending:
                fig.text(a0.get_position().x0 + 0.03 / PAPER_W, r - 0.1, pending_text(key, thp_bar),
                         transform=fig_x, ha="left", va="center", fontsize=7,
                         color=TEXT if key == "thp" else TEXT2, style="normal" if key == "thp" else "italic",
                         zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
        top_in = PAPER_ROWS_TOP + 0.52  # above the two-line column titles and the vertical grid heads
        for c, letter, label in (("skull", "B", "Bone"), ("cortex", "C", "Cortex"),
                                 ("hippocampus", "D", "Deep structures")):
            fig.text(axes[c].get_position().x0, top_in / PAPER_H, f"{letter}  {label}", fontsize=8,
                     fontweight="bold", color=TEXT, va="baseline")
        fig.text(a0.get_position().x0, (PAPER_ROWS_BOTTOM - 0.19) / PAPER_H,
                 "total SD in % of the structure volume, same scale in every column", ha="left", va="top",
                 fontsize=7, color=TEXT2)
        gx0 = PAPER_W - PAPER_RIGHT - PAPER_GRID_W
        axg = fig.add_axes([gx0 / PAPER_W, PAPER_ROWS_BOTTOM / PAPER_H, PAPER_GRID_W / PAPER_W,
                            (PAPER_ROWS_TOP - PAPER_ROWS_BOTTOM) / PAPER_H])
        draw_grid_paper(axg, cover, thp_grid, pending)
        fig.text(1 - PAPER_RIGHT / PAPER_W, top_in / PAPER_H, "Sources measured", fontsize=8, fontweight="bold",
                 color=TEXT, va="baseline", ha="right")
        brain_top = PAPER_H - 0.27  # in, top of the strip; the view titles sit between it and the panel title
        axb = fig.add_axes([0.04 / PAPER_W, (brain_top - PAPER_BRAIN_H + 0.04) / PAPER_H, 1 - 0.08 / PAPER_W,
                            (PAPER_BRAIN_H - 0.04) / PAPER_H])
        brain_fn(fig, axb, paper=True)
        fig.text(0.04 / PAPER_W, (brain_top + 0.14) / PAPER_H,
                 "A  Within-person SD by region, median over 4 datasets (all sources together)", fontsize=8,
                 fontweight="bold", color=TEXT, va="baseline")
        stack = [s for s in STACK if s != "geometry" or myc_skull == "position_adjusted"]
        handles = [Patch(color=SRC[s][1], label=PAPER_LEGEND[s]) for s in stack]
        handles += [Patch(color=ROT_COL, label=PAPER_ROT_LABEL),
                    Patch(facecolor="white", edgecolor=ROUND_EDGE, hatch=ROUND_HATCH, lw=0.5, label=PAPER_ROUND_LABEL),
                    Patch(facecolor=BLANK, edgecolor=GRID, lw=0.5, label="not measured (n.m.)")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04 / PAPER_W, 1 - (0.04 + PAPER_BRAIN_BLOCK) / PAPER_H), ncol=2,
                   frameon=False, fontsize=7, handlelength=1.4, handleheight=0.8, columnspacing=1.5,
                   labelspacing=0.25, handletextpad=0.4, borderaxespad=0.0, borderpad=0.0)
        out.mkdir(parents=True, exist_ok=True)
        png = out / "budget_main_figure_v2_paper.png"
        fig.savefig(png, dpi=300)
        fig.savefig(png.with_suffix(".pdf"))
        plt.close(fig)
    pd.DataFrame([dict(dataset=k, structure=c, source=s, sd_pct=v) for (k, c), p in parts.items()
                  for s, v in p.items()] + [dict(dataset=k, structure=c, source="rotation_apart", sd_pct=v)
                                            for (k, c), v in rot.items()]
                 + [dict(dataset=k, structure=c, source="rounding_inside_repeat", sd_pct=v)
                    for (k, c), v in rnd.items()]).to_csv(out / "figure_values_paper.tsv", sep="\t", index=False,
                                                          float_format="%.3f")
    return png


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
    p.add_argument("--layout", choices=["full", "paper"], default="full",
                   help="full: the 24 x 14 in layout (default, unchanged); paper: the same layout at 6.3 in "
                        "print width, >= 7 pt")
    p.add_argument("--thp-verdict", default=None,
                   help="paper layout only, required there: thp_rq5_verdict.tsv for the THP row, or 'pending'")
    p.add_argument("--ds004332-motion", type=Path, default=None,
                   help="paper layout only, required there: motion_by_cell.tsv of analysis/v20/ds004332_motion.py")
    p.add_argument("--ds004332-skull", default=None,
                   help="paper layout only, required there: skull_cell.tsv of analysis/v22_limitations/"
                        "skull_ds004332.py, or 'none' to draw the cell as n.m.")
    a = p.parse_args()
    if a.layout == "paper" and a.ds004332_skull is None:
        p.error("--layout paper needs --ds004332-skull <skull_cell.tsv|none>; no default file")
    if a.layout == "paper" and a.ds004332_motion is None:
        p.error("--layout paper needs --ds004332-motion <motion_by_cell.tsv>; no default file")
    if a.layout == "paper" and a.thp_verdict is None:
        p.error("--layout paper needs --thp-verdict <tsv|pending>; the THP row is never left empty")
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
    if a.layout == "paper":
        if a.mode != "full":
            p.error("--layout paper draws the full figure; use --mode full")
        from budget_fig3_v2 import load_thp_verdict  # noqa: PLC0415  (same folder, on sys.path above)
        png = figure_paper(a.out, a.sources, a.myc_skull, load_thp_verdict(a.thp_verdict), brain_fn,
                           a.ds004332_motion,
                           None if a.ds004332_skull == "none" else Path(a.ds004332_skull))
    else:
        png = figure(a.mode, a.out, a.sources, a.myc_skull, brain_fn, a.position_regression)
    (a.out / f"run_config_{a.mode}{'_paper' if a.layout == 'paper' else ''}.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(png)


if __name__ == "__main__":
    main()
