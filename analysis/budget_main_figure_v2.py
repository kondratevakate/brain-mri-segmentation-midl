"""Main figure v2 of the error-budget paper: what the volume error is made of, per dataset (exploratory).

Panels A (skull measure), B (cortex) and C (hippocampus, amygdala, thalamus) share ONE percent scale: every
column has the same length per percent, so 3% is equally long everywhere. Each row is a dataset; its bar
length is the total SD of the measured sources, sqrt(sum of SD^2), and each coloured part has a length
proportional to that source's share of the variance. Adding variances assumes independent sources, which is
NOT tested here. A source that was not measured is not drawn (never a zero); "n.m." marks an empty cell and
the coverage grid says which sources each dataset measures. The image-rotation test (SIMON: the same image rotated
by 0, 1, 3 and 5 degrees and segmented again; per session the SD of the 4 copies around their mean, pooled over 10
sessions) is drawn as a pale-blue bar of its own under the SIMON bar on the same scale and is NOT part of the
total. ON-Harmony's scanner part is the SD over all 8 scanners (the GE MR750 is not split off; it dominates that SD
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

TEXT, TEXT2, GRID, BLANK = "#191919", "#666666", "#d9d9d9", "#f2f2f2"
# Categorical slots of the dataviz reference palette. Stack order puts green next to blue only: the pairs
# that touch in a bar (green|blue, blue|orange, orange|aqua) pass the validator in light mode.
ROT_COL = "#a9cdf2"  # pale blue: image rotation, drawn apart, not in the total
ROT_LABEL = "Image rotation, 4 copies (0, 1, 3, 5 degrees; not in total)"
SRC = {  # key: (legend label, colour, text colour inside the part)
    "repeat": ("Same-scanner repeat", "#257de0", "white"),
    "scanner": ("Scanner offset", "#f47230", TEXT),
    "protocol": ("Protocol change by voxel size (MyConnectome)", "#f2a600", TEXT),
    "motion": ("Head motion (MR-ART, worst score)", "#ee7fac", TEXT),
}
STACK = list(SRC)
GRID_SRC = ["repeat", "scanner", "protocol", "motion", "rotation"]  # only sources drawn in A-C
GRID_HEAD = {"repeat": "Repeat", "scanner": "Scanner", "protocol": "Protocol", "motion": "Motion",
             "rotation": "Image rotation"}
GRID_COL = {"repeat": "#257de0", "scanner": "#f47230", "protocol": "#f2a600", "motion": "#ee7fac",
            "rotation": ROT_COL}

COLS = ["skull", "cortex", "hippocampus", "amygdala", "thalamus"]
COL_TITLE = {"skull": "Skull measure", "cortex": "Cortex", "hippocampus": "Hippocampus", "amygdala": "Amygdala",
             "thalamus": "Thalamus"}
ML = {"cortex": 489.89, "hippocampus": 9.08, "amygdala": 3.69, "thalamus": 16.40}  # ON-Harmony means, 165 scans
ROWS = [  # (key, name, sub-label)
    ("simon", "SIMON", "1 person, 8 scanners"),
    ("srpbs", "SRPBS", "9 people, 11 sites, no repeats"),
    ("onh", "ON-Harmony", "20 people, 8 scanners"),
    ("myc", "MyConnectome", "1 person, 20 sessions"),
    ("mrart", "MR-ART", "148 people, motion"),
    ("m4raw", "M4Raw", "0.3 T, 30 people, SynthSeg"),
    ("maclaren", "Maclaren", "not segmented yet"),
    ("thp", "Traveling Human Phantom", "held out, not read"),
]
STRUCT_I = {"hippocampus": 0, "amygdala": 1, "thalamus": 2, "cortex": 3}
# Table tab:budget (columns hippocampus, amygdala, thalamus, cortex)
T_ONH_REP = [0.90, 1.46, 0.84, 0.64]
T_ONH_SCAN = [2.91, 3.17, 1.59, 1.58]
T_ONH_NO750 = [0.82, 0.97, 1.01, 1.46]  # only for the caption: scanner SD without the MR750
T_MYC_REP = [1.11, 2.47, 1.51, 1.10]
T_SIMON_SCAN = [1.79, 3.31, 3.89, 2.15]
T_SRPBS_SCAN = [2.23, 3.76, 4.85, 3.45]


def values(src: pd.DataFrame) -> tuple[dict, dict]:
    """parts[(row, col)] = {source: SD %} stacked into the total; rot[(row, col)] = image-rotation SD %, not in it."""
    def s(ds, st, so):
        r = src[(src.dataset == ds) & (src.structure == st) & (src.source == so)]
        if len(r) != 1:
            raise SystemExit(f"sources_long.tsv: {len(r)} rows for {ds}/{st}/{so}")
        return float(r.sd_pct.iloc[0])

    parts, rot = {}, {}
    for st, i in STRUCT_I.items():
        # Image rotation: same image rotated and segmented again, 4 copies; drawn apart, never in the quadrature sum.
        rot[("simon", st)] = s("SIMON", st, "rotation")
        p = {"scanner": T_SIMON_SCAN[i]}
        if st == "hippocampus":
            p["repeat"] = 1.40  # C2: 9 same-session pairs (draft); other structures not in the draft
        parts[("simon", st)] = p
        parts[("srpbs", st)] = {"scanner": T_SRPBS_SCAN[i]}
        # ON-Harmony: scanner offset = SD over all 8 scanners (Table tab:budget); the MR750 is not split off
        parts[("onh", st)] = {"repeat": T_ONH_REP[i], "scanner": T_ONH_SCAN[i]}
        parts[("myc", st)] = {"repeat": s("MyConnectome", st, "repeat_within_protocol"),
                              "protocol": s("MyConnectome", st, "protocol")}
        total = np.hypot(*parts[("myc", st)].values())
        if abs(total - T_MYC_REP[i]) > 0.01:
            raise SystemExit(f"anchor: MyConnectome {st} split total {total:.3f} vs table {T_MYC_REP[i]}")
        parts[("mrart", st)] = {"motion": s("MR-ART score 3", st, "motion")}
    for st in STRUCT_I:
        parts[("m4raw", st)] = {"repeat": s("M4Raw", st, "repeat")}
    parts[("onh", "skull")] = {"repeat": s("ON-Harmony", "skull", "repeat"),
                               "scanner": s("ON-Harmony", "skull", "scanner")}
    if ((src.dataset == "MyConnectome") & (src.structure == "skull")).any():
        parts[("myc", "skull")] = {"repeat": s("MyConnectome", "skull", "repeat_within_protocol"),
                                   "protocol": s("MyConnectome", "skull", "protocol")}
    parts[("simon", "skull")] = {"repeat": s("SIMON", "skull", "repeat"), "scanner": s("SIMON", "skull", "scanner")}
    parts[("mrart", "skull")] = {"motion": s("MR-ART score 3", "skull", "motion")}
    return parts, rot


# coverage: bar | apart (own bar, not in total) | none | noseg | held
COVER = {
    "simon": dict(repeat="bar", scanner="bar", protocol="none", motion="none", rotation="apart"),
    "srpbs": dict(repeat="none", scanner="bar", protocol="none", motion="none", rotation="none"),
    "onh": dict(repeat="bar", scanner="bar", protocol="none", motion="none", rotation="none"),
    "myc": dict(repeat="bar", scanner="none", protocol="bar", motion="none", rotation="none"),
    "mrart": dict(repeat="none", scanner="none", protocol="none", motion="bar", rotation="none"),
    "m4raw": dict(repeat="bar", scanner="none", protocol="none", motion="none", rotation="none"),
    "maclaren": {k: "noseg" for k in GRID_SRC},
    "thp": {k: "held" for k in GRID_SRC},
}

plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT, "hatch.linewidth": 1.0})
BAR_H = 0.46


def draw_column(ax, col, parts, rot, xmax, xlim):
    ax.set_xlim(0, xlim)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    for r, (key, _, _) in enumerate(ROWS):
        p = parts.get((key, col))
        if not p:
            if key not in ("maclaren", "thp"):
                ax.text(0.05, r, "n.m.", va="center", ha="left", color=TEXT2, fontsize=12, style="italic")
            continue
        # SIMON holds two bars of equal height: the stacked total above, the image rotation (not in it) below
        yc = r - 0.22 if key == "simon" else r
        ytot = yc if key == "simon" else r - 0.13
        var = sum(v * v for v in p.values())
        tot = np.sqrt(var)
        x = 0.0
        for s in STACK:
            if s not in p:
                continue
            w = p[s] ** 2 / var * tot
            gap = 0.04 if x > 0 else 0.0
            ax.add_patch(Rectangle((x + gap, yc - BAR_H / 2), max(w - gap, 0.0), BAR_H, color=SRC[s][1], lw=0))
            if w >= 1.3:
                ax.text(x + gap + 0.12, yc, f"{p[s]:.1f}", va="center", ha="left", color=SRC[s][2], fontsize=12,
                        fontweight="bold")
            x += w
        lab = f"{tot:.2f}%" if tot < 1 else f"{tot:.1f}%"
        if (key, col) in rot and col in ML:  # the rotation bar runs below: put ml on the total's line
            lab += f"  ≈ {tot * ML[col] / 100:.2g} ml"
        ax.text(x + 0.15, ytot, lab, va="center", ha="left", color=TEXT, fontsize=12, fontweight="bold")
        if (key, col) in rot:
            v = rot[(key, col)]
            ax.add_patch(Rectangle((0, r + 0.26 - BAR_H / 2), v, BAR_H, color=ROT_COL, lw=0))
            ax.text(v + 0.15, r + 0.26, f"{v:.2f}", va="center", ha="left", color=TEXT, fontsize=12,
                    fontweight="bold")
        if col in ML and (key, col) not in rot:
            ax.text(x + 0.15, r + 0.24, f"≈ {tot * ML[col] / 100:.2g} ml", va="center", ha="left", color=TEXT2,
                    fontsize=12)
    ax.set_xticks(np.arange(0, xmax + 0.01, 2))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([])
    title = COL_TITLE[col] + (f"\nmean {ML[col]:.3g} ml" if col in ML else "\nscale, no ml")
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)


def draw_grid(ax):
    ax.set_xlim(-0.5, len(GRID_SRC) - 0.5)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.axis("off")
    for j, s in enumerate(GRID_SRC):
        ax.text(j - 0.1, -0.55, GRID_HEAD[s], ha="left", va="bottom", fontsize=12, color=TEXT, rotation=40,
                rotation_mode="anchor")
    for r, (key, _, _) in enumerate(ROWS):
        c = COVER[key]
        if key in ("maclaren", "thp"):
            ax.text((len(GRID_SRC) - 1) / 2, r, "not segmented yet" if key == "maclaren" else "held out for RQ5",
                    ha="center", va="center", color=TEXT2, fontsize=12, style="italic")
            continue
        for j, s in enumerate(GRID_SRC):
            col, kind = GRID_COL[s], c[s]
            box = (j - 0.34, r - 0.27)
            if kind in ("bar", "apart"):
                ax.add_patch(Rectangle(box, 0.68, 0.54, color=col, lw=0))
            else:
                ax.add_patch(Rectangle(box, 0.68, 0.54, facecolor=BLANK, edgecolor=GRID, lw=0.8))


def brain_placeholder(ax):
    ax.axis("off")
    ax.text(0.5, 0.5, "D  brain heatmap (rendered in the full figure)", ha="center", va="center", fontsize=13,
            color=TEXT2, transform=ax.transAxes)


def figure(mode, out, sources, brain_fn=None):
    parts, rot = values(pd.read_csv(sources, sep="\t"))
    pad = 3.2  # % units of room for the total and ml labels; same px per % in every column
    xmax = {c: float(np.ceil(max(np.sqrt(sum(v * v for v in p.values()))
                                 for (k, cc), p in parts.items() if cc == c))) for c in COLS}
    for (k, c), v in rot.items():
        xmax[c] = max(xmax[c], float(np.ceil(v)))
    xmax = {c: max(v, 2.0) for c, v in xmax.items()}
    widths = [xmax[c] + pad for c in COLS]
    fig = plt.figure(figsize=(24, 14), dpi=150)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.5], left=0.115, right=0.975, top=0.845, bottom=0.02,
                             hspace=0.36)
    top = outer[0].subgridspec(1, 2, width_ratios=[sum(widths), 15.5], wspace=0.05)
    cols = top[0].subgridspec(1, len(COLS), width_ratios=widths, wspace=0.0)
    axes = {}
    for i, c in enumerate(COLS):
        ax = fig.add_subplot(cols[0, i])
        draw_column(ax, c, parts, rot, xmax[c], xmax[c] + pad)
        axes[c] = ax
    a0 = axes["skull"]
    for r, (key, name, subl) in enumerate(ROWS):
        if key == "simon":
            for dy, txt, colr, weight in ((-0.30, name, TEXT, "bold"), (-0.02, subl, TEXT2, "normal"),
                                          (0.28, "image rotation, not in total", TEXT, "normal")):
                a0.text(-0.06, r + dy, txt, transform=a0.get_yaxis_transform(), ha="right", va="center",
                        fontsize=12, color=colr, fontweight=weight)
            continue
        a0.text(-0.06, r - 0.13, name, transform=a0.get_yaxis_transform(), ha="right", va="center", fontsize=12,
                color=TEXT, fontweight="bold")
        a0.text(-0.06, r + 0.22, subl, transform=a0.get_yaxis_transform(), ha="right", va="center", fontsize=12,
                color=TEXT2)
    for c, letter, label in (("skull", "A", "Bone"), ("cortex", "B", "Cortex"),
                             ("hippocampus", "C", "Deep structures")):
        axes[c].annotate(f"{letter}  {label}", (0, 1.13), xycoords="axes fraction", fontsize=15,
                         fontweight="bold", color=TEXT)
    y_cap = axes["skull"].get_position().y0 - 0.04
    fig.text(axes["skull"].get_position().x0, y_cap, "total SD in % of the structure volume, same scale in every column "
             "(sqrt of the sum of squared SDs; parts proportional to the share of variance)",
             fontsize=12, color=TEXT2)
    fig.text(axes["skull"].get_position().x0, y_cap - 0.018, "SRPBS has no same-scanner repeats, so its bar holds the "
             "scanner offset only. M4Raw was segmented with SynthSeg (cortex = cerebral cortex), all others with "
             "FastSurfer.", fontsize=12, color=TEXT2)
    fig.text(axes["skull"].get_position().x0, y_cap - 0.036, "MyConnectome: variance of 20 sessions split within / "
             "between voxel sizes (0.9 mm n=4, 0.8 mm n=14, 0.7 and 1.0 mm n=1). TR, TI, water excitation and the "
             "period change too.", fontsize=12, color=TEXT2)
    fig.text(axes["skull"].get_position().x0, y_cap - 0.054, "ON-Harmony: the scanner offset is the SD over all 8 "
             "scanners; the GE MR750 dominates it in the deep structures (hippocampus scanner SD "
             f"{T_ONH_SCAN[0]:.1f}% with the MR750, {T_ONH_NO750[0]:.1f}% without; amygdala {T_ONH_SCAN[1]:.1f}% and "
             f"{T_ONH_NO750[1]:.1f}%).", fontsize=12, color=TEXT2)
    axg = fig.add_subplot(top[1])
    draw_grid(axg)
    axg.annotate("Sources measured per dataset", (0, 1.2), xycoords="axes fraction", fontsize=15,
                 fontweight="bold", color=TEXT)
    axb = fig.add_subplot(outer[1])
    if brain_fn is None:
        brain_placeholder(axb)
    else:
        brain_fn(fig, axb)
        axb.annotate("D  Within-person SD by region, median over 4 datasets (all sources together)", (0, 0.96),
                     xycoords="axes fraction", fontsize=15, fontweight="bold", color=TEXT)
    handles = [Patch(color=SRC[s][1], label=SRC[s][0]) for s in STACK]
    handles += [Patch(color=ROT_COL, label=ROT_LABEL), Patch(facecolor=BLANK, edgecolor=GRID, label="not measured (n.m.)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=5, frameon=False,
               fontsize=12, handlelength=1.6, columnspacing=1.4)
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"budget_main_figure_v2_{mode}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    pd.DataFrame([dict(dataset=k, structure=c, source=s, sd_pct=v) for (k, c), p in parts.items()
                  for s, v in p.items()] + [dict(dataset=k, structure=c, source="rotation_apart", sd_pct=v)
                                            for (k, c), v in rot.items()]).to_csv(out / f"figure_values_{mode}.tsv", sep="\t", index=False,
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
    a = p.parse_args()
    brain_fn = None
    if a.region_sd or a.mode == "full":
        if not (a.region_sd and a.brain_dir and a.heat_max):
            p.error("the brain panel needs --region-sd, --brain-dir and --heat-max")
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
        from budget_brain_panel import make_brain_fn  # noqa: PLC0415
        brain_fn = make_brain_fn(a.region_sd, a.brain_dir, a.heat_max, a.out)
    png = figure(a.mode, a.out, a.sources, brain_fn)
    (a.out / f"run_config_{a.mode}.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(png)


if __name__ == "__main__":
    main()
