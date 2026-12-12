"""RQ4 figure v33 = v32 layout with two changes (2026-12-12, variant C): (1) the SRPBS spot checks follow the
SRPBS site set of the input table (--srpbs-sites 9: v28 values without UTO; 10: orch 26 analysis_C, UTO included,
SynthSeg on UTO from the high-memory VM run); (2) column label "Cereb. ctx" -> "Cerebellum" (label only, layout
unchanged). v32 docstring follows.

RQ4 DRAFT figure v32 = v31 values, layout only (Kate 2026-12-12: more air, balanced): no key lines in the image
(S | R | O key and "* partial scan set" go into the caption), wider gaps and sub-cells, raised asterisk beside the value,
row label "FS 7.4 long", narrower label block. v31 docstring follows.

v31 = v30 without cerebral cortex. COLUMN RULE v31: cortex excluded after v30 at Kate's
request (2026-12-12): its label definition differs across tools (DKT sum / CortexVol). The lowest and average columns
are kept as in v30 (cerebellar cortex, lateral ventricles | caudate, hippocampus); highest = the two top-ranked
remaining structures by the same combined motion score (accumbens, amygdala). The linspace rule is NOT re-run on the
11 remaining candidates (it would drop hippocampus). Ranking uses motion data only and is the v29 ranking over the 12.
v30 docstring follows.

(v30: = v29 + cells of tools run on a partial scan set, marked "*"; no runtime words in the
class labels): how noisy each segmenter is over scanners or sites, per structure, in three datasets, for
2 structures each of the lowest, average and highest motion error.

One heatmap: rows = the 9 tools; columns = 6 structures; each cell has 3 sub-cells S | R | O, ordered by the number
of people (SIMON 1 person, 9 sessions | SRPBS 9 people, 9 sites | ON-Harmony 20 people, 8 scanners), coloured by the
tool's SD over sessions, sites or scanners (log %), ONE Normalize(0, VMAX_CAP) and ONE colormap for every cell, value
printed. A tool not run on a dataset: hatched sub-cell "n/a", never 0. v30: an SD table may carry a boolean column
"partial"; a cell computed from fewer scans than planned gets a small "*" after the value (PARTIAL_NOTE).

Candidates: the 13 structures of the motion profile (p1_motion_profile_v6) minus cerebral white matter, whose label is
not the same region across tools (rq4_extra_structures_v29.py docstring) = 12 structures, all present in all three
datasets for every tool of that dataset.
Ranking (as v28): combined score of the two motion datasets of Table tab:budget, MR-ART score 3 (n=197, failed
segmentations kept) and ds004332 nodding without correction (n=22): each dataset's median absolute change from the
still scan divided by its geometric mean over the candidates, then the geometric mean of the two.
Column rule (written before looking at the tool SDs): sort the n candidates by score; take the ranks
round(linspace(0, n-1, N_COLS)) (N_COLS = 6: 9 columns do not fit 3 legible sub-cells each at >= 6 pt print size in
the 7.84 in width); consecutive pairs form the groups lowest / average / highest. This keeps the lowest and highest
structure and spreads the others evenly over the ranking.

Row order, two files from the same values (Kate, 2026-12-12; ROW_ORDERS, easy to change):
  date:  release date of the exact version run, oldest on top (RELEASE, dates and source URLs fetched 2026-12-12);
  class: CPU pipelines first, then deep-learning tools, one plain label per class (CLASSES).
No runtimes are shown.

Inputs (long tables structure, tool, sd_over_scanners), so the figure reruns on updated RQ4 tables:
  --simon-sd, --srpbs-sd, --onh-sd: e.g. rq4_regions_v29_20261212/{simon,srpbs,onh} of rq4_extra_structures_v29.py,
  where the 5 old structures are asserted against the v28 inputs. SRPBS: aggregates only.

    python -I fig_rq4_regions_by_motion_v32.py --simon-sd T --srpbs-sd T --onh-sd T --motion-run DIR
        --png-stem PATH_WITHOUT_SUFFIX --values-dir NEW_DIR --spot-checks on|off --srpbs-sites 9|10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "v24_p1"))
sys.path.insert(0, str(HERE.parents[0] / "v23_rq4"))
import matrix as mx  # noqa: E402
import rq4_confound_plots as rp  # noqa: E402

LAYOUT = {"left": 1.72, "right": 0.56, "top": 0.6, "bottom": 0.42, "group_gap": 1.05, "col_gap": 0.4}  # inches / units
VMAX_CAP = 8.0                  # colour scale top (log %), as v28; values above are drawn at the cap, printed exact
FIG_W, FIG_H, FS = 7.84, 2.57, 8.6   # v28 slot: 2352 x 771 px at 300 dpi; tex scale ~0.70 -> 8.6 pt prints at 6 pt
N_COLS = 6
RANK_STAT = "median_abs"
TOL = 2e-3
TOOLS = list(rp.RQ4_METHODS)
LABEL = dict(rp.METHOD_LABEL) | {"fs74_long": "FS 7.4 long", "synthseg": "SynthSeg 2.0"}
# Release date of the version run (fetched 2026-12-12). FreeSurfer: date of the commit the git tag points to (the
# build stamps 7.4.1-20230613-7eb8460 and 8.0.0-20250203-0f2bd3a match these commits); SAMSEG ran from the
# FreeSurfer 8.0.0 image. SynthSeg 2.0: README release line (the repo has no tags; we ran commit 2a2aa3b of
# 2024-07-17). FastSurfer: release 2.5.3 is the ON-Harmony / SRPBS-era version of the paper; the SIMON FastSurfer
# labels of the segprod run carry no version stamp.
RELEASE = {
    "synthseg": ("2022-06-29", "https://raw.githubusercontent.com/BBillot/SynthSeg/master/README.md"),
    "fs74_cross": ("2023-06-12", "https://api.github.com/repos/freesurfer/freesurfer/commits/7eb846079b0dc0c92e8313205a3d2387b5c7a354"),
    "fs74_long": ("2023-06-12", "https://api.github.com/repos/freesurfer/freesurfer/commits/7eb846079b0dc0c92e8313205a3d2387b5c7a354"),
    "fs8": ("2025-01-29", "https://api.github.com/repos/freesurfer/freesurfer/commits/0f2bd3a9f380b3bd3d00d409db0496183103e79e"),
    "samseg": ("2025-01-29", "https://api.github.com/repos/freesurfer/freesurfer/commits/0f2bd3a9f380b3bd3d00d409db0496183103e79e"),
    "fastsurfer": ("2026-05-29", "https://api.github.com/repos/Deep-MI/FastSurfer/releases/tags/v2.5.3"),
    "tigerbx": ("2026-11-09", "https://api.github.com/repos/htylab/tigerbx/releases/tags/v0.5.1"),
    "brainchop_mindmap": ("2026-12-04", "https://pypi.org/pypi/brainchop/1.1.7/json"),
    "brainchop_mindsnap": ("2026-12-04", "https://pypi.org/pypi/brainchop/1.1.7/json"),
}
CLASSES = [("CPU pipelines", ["fs74_cross", "fs74_long", "fs8", "samseg"]),
           ("deep learning", ["synthseg", "fastsurfer", "tigerbx", "brainchop_mindmap",
                                                    "brainchop_mindsnap"])]
# class label placed left of the class's rows i..j (0-based within the class), where the tool names are short
CLASS_LABEL_ROWS = [(2, 3), (0, 2)]
SHOW_YEAR = True                # year next to the tool name in the date order (checked to fit at >= 6 pt print)
RANK_CANDIDATES = ["accumbens", "amygdala", "brain_stem", "caudate", "cerebellar_cortex", "cortex", "hippocampus",
              "lat_ventricles", "pallidum", "putamen", "thalamus", "ventral_dc"]
TITLE = {"accumbens": "Accumbens", "amygdala": "Amygdala", "brain_stem": "Brain stem", "caudate": "Caudate",
         "cerebellar_cortex": "Cerebellum", "cortex": "Cortex", "hippocampus": "Hippocampus",
         "lat_ventricles": "Lat. ventr.", "pallidum": "Pallidum", "putamen": "Putamen", "thalamus": "Thalamus",
         "ventral_dc": "Ventral DC"}
MOTION_LABEL = {"accumbens": "Accumbens", "amygdala": "Amygdala", "brain_stem": "Brain stem", "caudate": "Caudate",
                "cerebellar_cortex": "Cerebellar cortex", "cortex": "Cerebral cortex (DKT sum)",
                "hippocampus": "Hippocampus", "lat_ventricles": "Lateral ventricles", "pallidum": "Pallidum",
                "putamen": "Putamen", "thalamus": "Thalamus", "ventral_dc": "Ventral DC"}
TABLE_SCORE3_MEDIAN = {"hippocampus": 1.20, "amygdala": 5.05, "thalamus": 2.34, "cortex": 3.27,
                       "lat_ventricles": 0.89}           # Table tab:budget, score 3, median |change| %
TABLE_DESIGN_SD = {"hippocampus": (3.92, 9.92), "amygdala": (10.26, 20.41), "thalamus": (3.60, 2.48),
                   "cortex": (7.96, 4.73)}               # appendix design table, SD of the change
SPOT_BY_SITES = {   # (dataset, structure, tool) -> SD; ON-Harmony identical in both
    9: {("SRPBS", "hippocampus", "fastsurfer"): 2.022, ("SRPBS", "hippocampus", "fs8"): 3.437,
        ("ON-Harmony", "hippocampus", "fastsurfer"): 2.800},   # v28 spot checks (2026-12-12 inputs, UTO excluded)
    # 10 sites: rq4_srpbs_7seg_v26_20261212/analysis_C_c7_10sites_UTOvm/sd_over_sites_per_tool.tsv (3 decimals)
    10: {("SRPBS", "hippocampus", "fastsurfer"): 2.338, ("SRPBS", "hippocampus", "fs8"): 3.382,
         ("ON-Harmony", "hippocampus", "fastsurfer"): 2.800}}
DATASETS = ["SIMON", "SRPBS", "ON-Harmony"]                   # 1 / 9 / 20 people
KEY = {9: "S | R | O = SIMON 1 person, 9 sessions | SRPBS 9 people, 9 sites | ON-Harmony 20 people, 8 scanners",
       10: "S | R | O = SIMON 1 person, 9 sessions | SRPBS 9 people, 10 sites | ON-Harmony 20 people, 8 scanners"}
PARTIAL_NOTE = "* partial scan set"


def check(name: str, mine: float, theirs: float, tol: float = TOL) -> None:
    if not abs(mine - theirs) <= tol:
        raise SystemExit(f"{name}: {mine} differs from {theirs}")


def read_sd(path: Path, dataset: str) -> pd.DataFrame:
    t = pd.read_csv(path, sep="\t")
    t = t[t.structure.isin(CANDIDATES) & t.tool.isin(TOOLS)]
    if t.duplicated(["structure", "tool"]).any() or t.sd_over_scanners.isna().any():
        raise SystemExit(f"{path}: duplicate or missing SD rows")
    miss = sorted(set(CANDIDATES) - set(t.structure))
    if miss:
        raise SystemExit(f"{dataset}: structures missing from {path}: {miss}")
    if "partial" not in t.columns:
        t = t.assign(partial=False)
    t = t.assign(partial=t.partial.astype(str).str.lower().isin(["true", "1"]))
    nc = [c for c in ("n_people", "n_people_2plus", "n_units", "n_scans_used", "n_scans_available", "n_planned")
          if c in t.columns]
    return t.assign(dataset=dataset, source=str(path), tool_label=t.tool.map(LABEL))[
        ["dataset", "structure", "tool", "tool_label", "sd_over_scanners", "partial", "source"] + nc]


def motion(run: Path) -> pd.DataFrame:
    """As v28.motion, over the 12 candidates; the 5 v28 structures asserted against the paper tables."""
    cfg = json.loads((run / "run_config.json").read_text())
    if cfg["mrart_cell"] != "score == 3, failed segmentations kept" or "flags14" not in cfg["mrart"]:
        raise SystemExit("motion run is not score 3 with the 14 failed segmentations kept")
    if cfg["ds004332_cell"].get("condition") != "nod" or cfg["ds004332_cell"].get("pmc") != "off":
        raise SystemExit("ds004332 cell is not nodding without prospective correction")
    p = pd.read_csv(run / "profile_by_structure.tsv", sep="\t").set_index("structure")
    rows = []
    for s in RANK_CANDIDATES:
        r = p.loc[MOTION_LABEL[s]]
        if int(r.mrart_n_scans) != 197 or int(r.ds004332_n_scans) != 22:
            raise SystemExit(f"{s}: scan counts {r.mrart_n_scans}, {r.ds004332_n_scans}; the paper has 197 and 22")
        if s in TABLE_SCORE3_MEDIAN:
            check(f"MR-ART {s} median vs Table tab:budget", round(float(r.mrart_median_abs_pct), 2),
                  TABLE_SCORE3_MEDIAN[s], 1e-9)
        if s in TABLE_DESIGN_SD:
            check(f"MR-ART {s} SD", round(float(r.mrart_sd_pct), 2), TABLE_DESIGN_SD[s][0], 1e-9)
            check(f"ds004332 {s} SD", round(float(r.ds004332_sd_pct), 2), TABLE_DESIGN_SD[s][1], 1e-9)
        rows.append({"structure": s, "mrart_median_abs": float(r.mrart_median_abs_pct),
                     "ds004332_median_abs": float(r.ds004332_median_abs_pct), "mrart_sd": float(r.mrart_sd_pct),
                     "ds004332_sd": float(r.ds004332_sd_pct), "source_motion": str(run / "profile_by_structure.tsv")})
    m = pd.DataFrame(rows)
    for stat in ("median_abs", "sd"):
        z = sum(np.log(m[f"{d}_{stat}"]) - np.log(m[f"{d}_{stat}"]).mean() for d in ("mrart", "ds004332")) / 2
        m[f"score_{stat}"] = np.exp(z)
    m = m.sort_values(f"score_{RANK_STAT}").reset_index(drop=True)
    m["rank"] = np.arange(1, len(m) + 1)
    return m


EXCLUDED_V31 = "cortex"
CANDIDATES = [s for s in RANK_CANDIDATES if s != EXCLUDED_V31]   # structures that may be drawn
KEPT_V30 = [("lowest", ["cerebellar_cortex", "lat_ventricles"]), ("average", ["caudate", "hippocampus"])]
COLUMN_RULE_V31 = ("cortex excluded after v30 at Kate's request: label definition differs across tools (DKT sum / "
                   "CortexVol); lowest and average columns kept as in v30; highest = two top-ranked remaining "
                   "structures by the combined score (linspace rule not re-run)")


def select(mot: pd.DataFrame, stat: str = RANK_STAT) -> list:
    """v31 rule (COLUMN_RULE_V31); asserts the kept columns are still the v30 linspace pick on the 12."""
    if select_v30(mot, stat)[:2] != KEPT_V30 and stat == RANK_STAT:
        raise SystemExit("lowest / average no longer the v30 columns")
    used = {s for _, g in KEPT_V30 for s in g}
    rest = [s for s in mot.sort_values(f"score_{stat}").structure if s in CANDIDATES and s not in used]
    return KEPT_V30 + [("highest", rest[-2:])]


def select_v30(mot: pd.DataFrame, stat: str = RANK_STAT) -> list:
    order = list(mot.sort_values(f"score_{stat}").structure)
    idx = np.round(np.linspace(0, len(order) - 1, N_COLS)).astype(int)
    cols = [order[i] for i in idx]
    k = N_COLS // 3
    return [(lab, cols[i * k:(i + 1) * k]) for i, lab in enumerate(["lowest", "average", "highest"])]


def row_layout(order: str) -> tuple[list, list, list]:
    """(tools top to bottom, y position of each, class labels [(text, y_centre)])."""
    if order == "date":
        tools = sorted(TOOLS, key=lambda t: (RELEASE[t][0], TOOLS.index(t)))
        return tools, list(range(len(tools))), []
    tools, ys, labs, y = [], [], [], 0.0
    for i, (lab, members) in enumerate(CLASSES):
        if i:
            y += 0.35                                   # thin gap between the classes
        r0, r1 = CLASS_LABEL_ROWS[i]
        labs.append((lab, y + (r0 + r1 + 1) / 2))
        for t in members:
            tools.append(t)
            ys.append(y)
            y += 1
    if sorted(tools) != sorted(TOOLS):
        raise SystemExit("CLASSES must hold every tool once")
    return tools, ys, labs


def draw(v: pd.DataFrame, mot: pd.DataFrame, groups: list, stem: Path, order: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "text.color": mx.INK,
                         "hatch.color": "#b0b0b0", "hatch.linewidth": 0.5})
    cols = [s for _, g in groups for s in g]
    firsts = {g[0] for _, g in groups[1:]}
    mm = mot.set_index("structure")
    tools, ys, class_labs = row_layout(order)
    W, H = FIG_W, FIG_H
    left, right, top, bottom = LAYOUT["left"], LAYOUT["right"], LAYOUT["top"], LAYOUT["bottom"]
    sub, group_gap, col_gap = 1.0, LAYOUT["group_gap"], LAYOUT["col_gap"]
    xs, centres, x = [], [], 0.0
    for i, s in enumerate(cols):
        x += group_gap if (i and s in firsts) else (col_gap if i else 0.0)
        xs.append([x + k * sub for k in range(3)])
        centres.append(x + 1.5 * sub)
        x += 3 * sub
    xmax = x
    ytot = ys[-1] + 1
    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#9cc3f0", rp.BLUE, "#0b3a75"])
    norm = Normalize(0, VMAX_CAP)                       # one normalisation for every cell
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    drawn = []
    for ci, s in enumerate(cols):
        for k, d in enumerate(DATASETS):
            q = v[(v.dataset == d) & (v.structure == s)].set_index("tool")
            for t, y0 in zip(tools, ys):
                x0 = xs[ci][k]
                if t not in q.index:
                    ax.add_patch(plt.Rectangle((x0, y0), sub, 1, facecolor="white", edgecolor="#b0b0b0",
                                               hatch="////", lw=0.4))
                    ax.text(x0 + sub / 2, y0 + 0.5, "n/a", ha="center", va="center", fontsize=FS, color=mx.INK2,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.1))
                    drawn.append((s, d, t, "n/a"))
                    continue
                val = float(q.at[t, "sd_over_scanners"])
                ax.add_patch(plt.Rectangle((x0, y0), sub, 1, facecolor=cmap(norm(val)), edgecolor="white", lw=0.5))
                part = bool(q.at[t, "partial"])
                num = f"{val:.0f}" if (part and val >= 10) else f"{val:.1f}"   # >= 10 partial: fits the sub-cell
                txt = num + "*" if part else num
                col = "#ffffff" if norm(val) > 0.55 else mx.INK
                if part:   # value nudged left, asterisk raised at the right edge, so neighbours do not touch
                    ax.text(x0 + sub / 2 - 0.09, y0 + 0.5, num, ha="center", va="center", fontsize=FS, color=col)
                    ax.text(x0 + sub - 0.03, y0 + 0.42, "*", ha="right", va="center", fontsize=FS, color=col)
                else:
                    ax.text(x0 + sub / 2, y0 + 0.5, txt, ha="center", va="center", fontsize=FS, color=col)
                drawn.append((s, d, t, txt))
        for k, lab in enumerate("SRO"):
            ax.text(xs[ci][k] + sub / 2, -0.1, lab, ha="center", va="bottom", fontsize=FS, color=mx.INK2)
        ax.text(centres[ci], -1.05, TITLE[s], ha="center", va="bottom", fontsize=FS)
        for j, dname in enumerate(("mrart", "ds004332")):   # motion values under the column
            ax.text(centres[ci], ytot + 0.2 + 1.05 * j, f"{mm.at[s, dname + '_' + RANK_STAT]:.1f}", ha="center",
                    va="top", fontsize=FS, color=mx.INK2)
    for j, lab in enumerate(("MR-ART median |Δ| %", "ds004332 median |Δ| %")):
        ax.text(-0.25, ytot + 0.2 + 1.05 * j, lab, ha="right", va="top", fontsize=FS, color=mx.INK2)
    i0 = 0
    for lab, g in groups:
        a0, a1 = xs[i0][0], xs[i0 + len(g) - 1][2] + sub
        ax.text((a0 + a1) / 2, -2.05, f"{lab} motion error", ha="center", va="bottom", fontsize=FS, color=mx.INK2)
        ax.plot([a0 + 0.1, a1 - 0.1], [-2.08, -2.08], color=mx.INK2, lw=0.5, clip_on=False)
        i0 += len(g)
    ax.set_xlim(-0.05, xmax + 0.05)
    ax.set_ylim(ytot, 0)
    ax.set_yticks([y + 0.5 for y in ys])
    if order == "date" and SHOW_YEAR:
        ax.set_yticklabels([f"{LABEL[t]}  {RELEASE[t][0][:4]}" for t in tools], fontsize=FS)
    else:
        ax.set_yticklabels([LABEL[t] for t in tools], fontsize=FS)
    import matplotlib.transforms as mtr
    for lab, yc in class_labs:                          # left-aligned at the figure edge, y in data rows
        ax.text(0.05 / W, yc, lab, transform=mtr.blended_transform_factory(fig.transFigure, ax.transData),
                ha="left", va="center", fontsize=FS, color=mx.INK2, linespacing=1.0)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([(W - right + 0.1) / W, bottom / H + 0.12 / H, 0.1 / W, (H - top - bottom - 0.12) / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max")
    cb.set_label("tool SD (log %)", fontsize=FS, labelpad=2)
    cb.ax.tick_params(labelsize=FS, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    # v32: KEY and PARTIAL_NOTE go into the LaTeX caption, not the image
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    return {"tools_top_to_bottom": tools, "cells": len(drawn), "drawn": drawn}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-sd", "srpbs-sd", "onh-sd", "motion-run", "png-stem", "values-dir"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--orders", default="date,class", help="row orders to draw, comma separated (date first)")
    ap.add_argument("--spot-checks", required=True, choices=["on", "off"],
                    help="on: assert the SPOT_BY_SITES values for --srpbs-sites; off for updated RQ4 inputs")
    ap.add_argument("--srpbs-sites", required=True, type=int, choices=[9, 10],
                    help="SRPBS site set of --srpbs-sd: 9 (UTO excluded) or 10 (UTO included); no default")
    a = ap.parse_args(argv)
    if a.values_dir.exists():
        raise SystemExit(f"{a.values_dir} exists; results go to a new folder")
    mot = motion(a.motion_run)
    v = pd.concat([read_sd(a.simon_sd, "SIMON"), read_sd(a.srpbs_sd, "SRPBS"), read_sd(a.onh_sd, "ON-Harmony")],
                  ignore_index=True)
    if a.spot_checks == "on":
        for (d, s, t), want in SPOT_BY_SITES[a.srpbs_sites].items():
            check(f"spot {d} {s} {t}",
                  float(v[(v.dataset == d) & (v.structure == s) & (v.tool == t)].sd_over_scanners.iloc[0]), want, 1e-3)
    groups = select(mot)
    a.values_dir.mkdir(parents=True)
    layouts = {}
    for order in a.orders.split(","):
        layouts[order] = draw(v, mot, groups, a.png_stem.with_name(f"{a.png_stem.name}_{order}"), order)
    cols = [s for _, g in groups for s in g]
    grp = {s: lab for lab, g in groups for s in g}
    out = v[v.structure.isin(cols)].merge(mot, on="structure")
    out["column"] = out.structure.map({s: i + 1 for i, s in enumerate(cols)})
    out["group"] = out.structure.map(grp)
    out["above_cap"] = out.sd_over_scanners > VMAX_CAP
    out = out.sort_values(["column", "dataset", "tool"],
                          key=lambda c: c.map({t: i for i, t in enumerate(TOOLS)}) if c.name == "tool" else
                          (c.map({d: i for i, d in enumerate(DATASETS)}) if c.name == "dataset" else c))
    keep = ["column", "group", "structure", "dataset", "tool", "tool_label", "sd_over_scanners", "partial", "above_cap",
            "mrart_median_abs", "ds004332_median_abs", "score_median_abs", "rank", "source", "source_motion"]
    keep += [c for c in ("n_people", "n_people_2plus", "n_units", "n_scans_used", "n_scans_available",
                          "n_planned") if c in out.columns]
    out[keep].to_csv(a.values_dir / "values.csv", index=False, float_format="%.4f")
    mot.to_csv(a.values_dir / "motion_ranking.csv", index=False, float_format="%.4f")
    allv = v.assign(above_cap=v.sd_over_scanners > VMAX_CAP)
    cap = {"vmax_cap": VMAX_CAP, "cells_drawn_above_cap": int(out.above_cap.sum()), "cells_drawn": int(len(out)),
           "cells_all_12_structures_above_cap": int(allv.above_cap.sum()), "cells_all_12_structures": int(len(allv)),
           "max_drawn": float(out.sd_over_scanners.max())}
    (a.values_dir / "config.json").write_text(json.dumps({
        "inputs": {k: str(x) for k, x in vars(a).items()}, "rank_stat": RANK_STAT, "candidates": CANDIDATES,
        "column_rule": COLUMN_RULE_V31, "rank_candidates": RANK_CANDIDATES,
        "excluded_candidate": {"cerebral_wm": "label not the same region across tools (corpus callosum and WM "
                                              "hypointensities carved out in some tools only)"},
        "groups": groups, "groups_v30_rule_on_12": select_v30(mot), "colour": cap,
        "row_orders": {"date": {"tools_top_to_bottom": row_layout("date")[0],
                                "release": {t: {"date": d, "source": u} for t, (d, u) in RELEASE.items()},
                                "notes": "FreeSurfer dates: commit the v7.4.1 / v8.0.0 git tag points to (matches "
                                         "build stamps); Docker Hub tag 7.4.1 first pushed 2023-07-31. SAMSEG from "
                                         "the FS 8.0.0 image. SynthSeg 2.0 README line '29/06/2022: SynthSeg 2.0 is "
                                         "out'; commit run 2a2aa3b dated 2024-07-17. SIMON FastSurfer version not "
                                         "stamped; 2.5.3 is the version of the ON-Harmony run."},
                       "class": {"classes": CLASSES}},
        "drawn_text": {o: [list(x) for x in l["drawn"]] for o, l in layouts.items()},
        "srpbs_sites": a.srpbs_sites, "caption_key": KEY[a.srpbs_sites], "width_in": FIG_W, "height_in": FIG_H, "font_pt": FS, "command": sys.argv}, indent=1))
    print(mot[["rank", "structure", "mrart_median_abs", "ds004332_median_abs", "score_median_abs"]].round(3)
          .to_string(index=False))
    print("groups:", groups)
    print("v30 rule on 12:", select_v30(mot))
    print("colour:", cap)
    print(out.pivot_table(index=["column", "structure", "tool"], columns="dataset", values="sd_over_scanners")
          .reindex(columns=DATASETS).round(2).to_string())


if __name__ == "__main__":
    main()
