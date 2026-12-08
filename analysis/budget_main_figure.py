"""Main figure of the error-budget paper: what the volume error is made of, per dataset (exploratory).

Left: one row per dataset, a horizontal bar split into error sources. Standard deviations add in
quadrature, so each bar stacks variance (SD^2, %^2) and prints the total SD (sqrt of the sum) at its end.
Stacking assumes the sources are independent; that is NOT tested here (covariance is a separate analysis).
Values that are not SDs (MR-ART median absolute change, the rotation method floor as RMS change) are drawn
in a separate panel in percent and are never added to a bar. A source not measured on a dataset is left
blank in the coverage grid ("not measured"), never drawn as zero.

Right: one brain (FastSurfer DKT label map of ON-Harmony sub-03286, last session; no MNI template exists
in the pipeline) with a per-region heatmap read from --region-sd (made by budget_region_sd.py). In
--mode mockup the brain panel is a placeholder.

All bar values are copied from Table tab:budget and claims C1-C2 of extension_draft.tex (2026-12-07).

Usage:
    python -I budget_main_figure.py --mode mockup --out OUT_DIR
    python -I budget_main_figure.py --mode full --out OUT_DIR --region-sd REGION_SD_TSV
        --brain-dir SUBJECT_MRI_DIR --heat-max FLOAT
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
from matplotlib.patches import Patch, Rectangle  # noqa: E402

TEXT, TEXT2, GRID, BLANK = "#191919", "#666666", "#d9d9d9", "#f2f2f2"
# Categorical slots 1-6 of the dataviz reference palette, fixed order (validated, light mode).
SRC = {
    "repeat": ("Same-scanner repeat", "#257de0"),
    "scanner": ("Scanner offset", "#f47230"),
    "protocol": ("Protocol", "#00b894"),
    "software": ("Software version", "#f2a600"),
    "motion": ("Head motion", "#ee7fac"),
    "floor": ("Method floor", "#008a17"),
}
SHORT = {"repeat": "Repeat", "scanner": "Scanner", "protocol": "Proto-\ncol",
         "software": "Soft-\nware", "motion": "Motion", "floor": "Floor"}
STRUCT = ["Hippocampus", "Amygdala", "Thalamus", "Cortex", "White matter", "Lateral ventricles"]

# Rows: (label, sub-label). Order is the dataset order of the figure.
ROWS = [
    ("SIMON", "1 person, 8 scanners"),
    ("SRPBS", "9 people, 11 sites"),
    ("ON-Harmony", "20 people, 8 scanners"),
    ("ON-Harmony", "without GE MR750"),
    ("MyConnectome", "1 person, 20 sessions"),
    ("MR-ART", "148 people, motion"),
    ("Maclaren", "3 people, 40 scans"),
    ("M4Raw", "0.3 T, 30 people"),
    ("Traveling Human Phantom", "5 people, 8 sites"),
]
# SDs in percent, per structure (None = not available for that structure). Table tab:budget.
SD = {
    0: {"repeat": [1.40, None, None, None, None, None],  # C2: 9 same-session pairs; 0.5 without one pair
        "scanner": [1.79, 3.31, 3.89, 2.15, 1.47, 5.87]},
    1: {"scanner": [2.23, 3.76, 4.85, 3.45, 2.60, 6.16]},
    2: {"repeat": [0.90, 1.46, 0.84, 0.64, 0.48, 1.44],
        "scanner": [2.91, 3.17, 1.59, 1.58, 2.03, 3.11]},
    3: {"repeat": [0.90, 1.46, 0.84, 0.64, 0.48, 1.44],
        "scanner": [0.82, 0.97, 1.01, 1.46, 1.13, 1.65]},
    4: {"repeat": [1.11, 2.47, 1.51, 1.10, 2.66, 2.77]},
    7: {"repeat": [2.32, None, None, None, None, None]},  # C2, hippocampus only, no repositioning
}
# Coverage of each source per row: bar | other (different measure, separate panel) | none |
# confounded | unclear (measured, effect not established) | held
COVER = {
    0: dict(repeat="bar", scanner="bar", protocol="none", software="unclear", motion="none", floor="other"),
    1: dict(repeat="norep", scanner="bar", protocol="none", software="none", motion="none", floor="none"),
    2: dict(repeat="bar", scanner="bar", protocol="confounded", software="none", motion="none", floor="none"),
    3: dict(repeat="bar", scanner="bar", protocol="none", software="none", motion="none", floor="none"),
    4: dict(repeat="bar", scanner="none", protocol="none", software="none", motion="none", floor="none"),
    5: dict(repeat="none", scanner="none", protocol="none", software="none", motion="other", floor="none"),
    6: {k: "none" for k in SRC},
    7: dict(repeat="bar", scanner="none", protocol="none", software="none", motion="none", floor="none"),
    8: {k: "held" for k in SRC},
}
ROW_NOTE = {
    0: "repeat: 9 same-session pairs (0.5% without one pair with other TR)",
    1: "no same-scanner repeats in the release",
    2: "protocol differs only on the MR750, confounded with scanner",
    3: "repeat SD: same 9 sets as the row above",
    5: "median |change|, not an SD: see panel below",
    6: "downloaded, not yet segmented",
    7: "repeat without repositioning, thick slices",
    8: "held out for the RQ5 test",
}
# Different measures, percent, never added: (label, value, source key)
OTHER = [
    ("MR-ART, motion score 1", 0.57, "motion"),
    ("MR-ART, motion score 2", 0.73, "motion"),
    ("MR-ART, motion score 3", 1.20, "motion"),
    ("SIMON, method floor, left", 0.66, "floor"),
    ("SIMON, method floor, right", 0.52, "floor"),
]
OTHER_KIND = {"motion": "median |change| from the still scan", "floor": "RMS change, image rotated 1-5 degrees"}
SMALL_LAB = {3: "ON-H. w/o MR750", 8: "THP"}
OTHER_ALL = {  # MR-ART per structure, score 3 only, for the small multiples
    "MR-ART score 3": [1.20, 5.05, 2.34, 3.27, 1.93, 0.89]}

HIP_MAX, SMALL_MAX = 10.0, 48.0  # fixed x limits in %^2

plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT,
                     "hatch.linewidth": 1.2})


def stack(ax, k, xmax, labels_on, value_fs=12):
    """Stacked variance bars for structure index k; prints the total SD at the bar end."""
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    for r in range(len(ROWS)):
        x = 0.0
        parts = [(s, SD.get(r, {}).get(s, [None] * 6)[k]) for s in ("repeat", "scanner")]
        parts = [(s, v) for s, v in parts if v is not None]
        for s, v in parts:
            w = v * v
            ax.add_patch(Rectangle((x, r - 0.32), w, 0.64, color=SRC[s][1], lw=0))
            if labels_on and w > 0.12 * xmax:
                ax.text(x + 0.015 * xmax, r, f"{v:.2f}", va="center", ha="left", color="white",
                        fontsize=value_fs, fontweight="bold")
            x += w + 0.004 * xmax  # 2px-like surface gap between parts
        if parts:
            tot = np.sqrt(sum(v * v for _, v in parts))
            ax.text(min(x, xmax) + 0.012 * xmax, r, f"{tot:.2f}%", va="center", ha="left", color=TEXT,
                    fontsize=value_fs, fontweight="bold")
        elif COVER[r]["repeat"] == "held":
            ax.text(0.01 * xmax, r, "held out, not touched", va="center", ha="left", color=TEXT2,
                    fontsize=12, style="italic")
        else:
            ax.text(0.01 * xmax, r, "no SD measured" if k == 0 else "", va="center", ha="left",
                    color=TEXT2, fontsize=12, style="italic")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)


def coverage(ax):
    keys = list(SRC)
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.axis("off")
    for j, s in enumerate(keys):
        ax.text(j, -0.75, SHORT[s], rotation=0, ha="center", va="bottom",
                fontsize=12, color=TEXT)
    for r in range(len(ROWS)):
        for j, s in enumerate(keys):
            c = COVER[r][s]
            col = SRC[s][1]
            if c == "bar":
                ax.add_patch(Rectangle((j - 0.32, r - 0.3), 0.64, 0.6, color=col, lw=0))
            elif c == "other":
                ax.add_patch(Rectangle((j - 0.32, r - 0.3), 0.64, 0.6, facecolor="white", edgecolor=col,
                                       hatch="///", lw=1.5))
            elif c in ("confounded", "unclear", "norep"):
                ax.add_patch(Rectangle((j - 0.32, r - 0.3), 0.64, 0.6, facecolor="white", edgecolor=col,
                                       lw=1.5, ls="--"))
                ax.text(j, r, "?" if c != "norep" else "-", ha="center", va="center", color=TEXT, fontsize=12)
            elif c == "held":
                pass
            else:
                ax.add_patch(Rectangle((j - 0.32, r - 0.3), 0.64, 0.6, facecolor=BLANK, edgecolor=GRID, lw=0.8))
        if COVER[r]["repeat"] == "held":
            ax.text((len(keys) - 1) / 2, r, "held out", ha="center", va="center", color=TEXT2,
                    fontsize=12, style="italic")


def other_panel(ax):
    ax.set_xlim(0, 1.6)
    ax.set_ylim(len(OTHER) - 0.5, -0.5)
    for i, (lab, v, s) in enumerate(OTHER):
        ax.add_patch(Rectangle((0, i - 0.32), v, 0.64, facecolor="white", edgecolor=SRC[s][1],
                               hatch="///", lw=1.5))
        ax.text(v + 0.03, i, f"{v:.2f}%", va="center", ha="left", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(OTHER)), [o[0] for o in OTHER], fontsize=12)
    ax.set_xlabel("percent (not an SD, not added to any bar)", fontsize=12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Hippocampus, different measures (hatched)", loc="left", fontsize=13, color=TEXT)


def brain_placeholder(ax):
    ax.axis("off")
    ax.add_patch(Rectangle((0.05, 0.1), 0.9, 0.8, facecolor=BLANK, edgecolor=GRID, transform=ax.transAxes))
    ax.text(0.5, 0.5, "Brain, ON-Harmony sub-03286\nper-region SD heatmap\n(exploratory; computed next)\n\n"
            "colour = median over datasets\nof the per-dataset within-person SD\ngrey = no data",
            ha="center", va="center", fontsize=13, color=TEXT2, transform=ax.transAxes)


def figure(mode, out, brain_fn=None):
    fig = plt.figure(figsize=(22, 13), dpi=150)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.55, 0.95, 1.25], height_ratios=[1.35, 1.0],
                          left=0.14, right=0.985, top=0.9, bottom=0.07, wspace=0.12, hspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    stack(ax, 0, HIP_MAX, True, value_fs=13)
    ax.set_yticks(range(len(ROWS)), [f"{a}\n{b}" for a, b in ROWS], fontsize=12)
    for r, note in ROW_NOTE.items():
        ax.annotate(note, (0, r + 0.43), xycoords=("axes fraction", "data"), fontsize=12, color=TEXT2,
                    va="center", annotation_clip=False)
    ax.set_xlabel("variance (SD$^2$, %$^2$), stacked; total SD printed at the bar end", fontsize=12)
    ax.set_title("A  Hippocampus: what the volume error is made of", loc="left", fontsize=15,
                 fontweight="bold", color=TEXT, pad=40)
    axc = fig.add_subplot(gs[0, 1])
    coverage(axc)
    axc.set_title("Which sources each dataset measures", loc="left", fontsize=13, color=TEXT, pad=40)
    axb = fig.add_subplot(gs[0, 2])
    if brain_fn is None:
        brain_placeholder(axb)
    else:
        brain_fn(fig, axb)
    axb.set_title("B  Error by region, all datasets", loc="left", fontsize=15, fontweight="bold",
                  color=TEXT, pad=40)
    # bottom: other measures + 5 small multiples
    sub = gs[1, :].subgridspec(1, 7, width_ratios=[1.2, 0.42, 1, 1, 1, 1, 1], wspace=0.12)
    axo = fig.add_subplot(sub[0, 0])
    other_panel(axo)
    for i, k in enumerate(range(1, 6)):
        a = fig.add_subplot(sub[0, i + 2])
        stack(a, k, SMALL_MAX, False, value_fs=12)
        a.set_yticks([])
        a.set_title(STRUCT[k], loc="left", fontsize=13, color=TEXT)
        a.set_xticks([0, 10, 20, 30, 40])
        if i == 0:
            a.set_yticks(range(len(ROWS)), [SMALL_LAB.get(r, ROWS[r][0]) for r in range(len(ROWS))], fontsize=12)
    fig.text(0.6, 0.035, "variance (SD$^2$, %$^2$), same axis for the five structures; MR-ART motion "
             "for these structures is in Table 1", ha="center", fontsize=12, color=TEXT2)
    handles = [Patch(color=SRC[s][1], label=SRC[s][0]) for s in SRC]
    handles += [Patch(facecolor="white", edgecolor=TEXT2, hatch="///", label="different measure, not added"),
                Patch(facecolor="white", edgecolor=TEXT2, ls="--", label="measured, effect not separable"),
                Patch(facecolor=BLANK, edgecolor=GRID, label="not measured")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=9, frameon=False,
               fontsize=12, handlelength=1.6, columnspacing=1.2)
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"budget_main_figure_{mode}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["mockup", "full"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--region-sd", type=Path)
    p.add_argument("--brain-dir", type=Path)
    p.add_argument("--heat-max", type=float)
    a = p.parse_args()
    brain_fn = None
    if a.mode == "full":
        if not (a.region_sd and a.brain_dir and a.heat_max):
            p.error("--mode full needs --region-sd, --brain-dir and --heat-max")
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
        from budget_brain_panel import make_brain_fn  # noqa: PLC0415
        brain_fn = make_brain_fn(a.region_sd, a.brain_dir, a.heat_max, a.out)
    png = figure(a.mode, a.out, brain_fn)
    (a.out / f"run_config_{a.mode}.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(png)


if __name__ == "__main__":
    main()
