"""RQ4 DRAFT figure: how noisy each segmenter is over scanners or sites, per structure, in three datasets.

One heatmap: rows = the 9 tools (order and labels of rq4_confound_plots, as Figure 3); columns = structures ranked by
MR-ART motion SD (ascending), split into a low and a high motion group at the largest gap. The candidates are the
structures present in all three datasets' tables (hippocampus, amygdala, thalamus, cortex, lateral ventricles; the
SRPBS and ON-Harmony extractions hold no others), so all 5 are drawn: 3 low, 2 high. Each cell has 3 sub-cells,
S | R | O, coloured by the tool's SD over scanners or sites (log %, sequential scale capped at VMAX_CAP, value printed):
  S = SIMON, 1 person, 9 sessions, 9 tools; R = SRPBS, 9 people, 9 sites without UTO, 7 tools (variant A, tool set
  c7); O = ON-Harmony, 20 people, 8 scanners, 6 tools (additive person + scanner fit).
A tool not run on a dataset: hatched sub-cell "n/a", never 0.

Definitions and sources (no new method; every number is read from a saved table and recomputed where the input
exists, with an assertion):
- SRPBS: sd_over_sites_per_tool.tsv of analysis_A_c7_9sites_noUTO (rq4_srpbs.py: SD, ddof=1, of the tool's
  person-centred site means). Recomputed from the site cells of matrix_c7 (4 structures; lateral ventricles are not
  in that run). Aggregates only.
- ON-Harmony: sd_per_tool.tsv of rq4_onharmony_segmenters_v1/analysis_v1 (rq4_onh.py: SD, ddof=1, of the tool's
  additive scanner offsets), recomputed from scanner_offsets_all6.tsv.
- SIMON: one person, so a session value is the person-centred scanner mean; SD (ddof=1) over the 9 sessions of the
  matrix run of 100 ln(volume) per tool (matrix.summarise sd_over_scanners), from fig2_v2_per_session.tsv, the input
  of the matrix run; asserted against per_tool.tsv of matrix_simon_v2 for the 4 structures it holds.
- MR-ART: SD (ddof=1) of the signed change from the still scan, score 3 (n=197), failed segmentations kept
  (summary_v4_flags14), mrart_sd_pct of p1_motion_profile_v6 profile_by_structure.tsv. Its median absolute change is
  asserted against the score-3 row of Table tab:budget (midl27.tex), which shows the median, not the SD.

    python -I fig_rq4_regions_by_motion_v27.py --simon-run DIR --srpbs-fig DIR --onh-fig DIR --motion-run DIR
        --png PATH --values-dir NEW_DIR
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

VMAX_CAP = 8.0                  # colour scale top (log %); SIMON lateral ventricles FS 7.4 reach 10.8 and 16.6
# Geometry of the old Figure 3 slot (2352 x 771 px at 300 dpi), scaled by the tex to 0.92\linewidth (about 0.70):
# nominal 8.6 pt prints at 6 pt.
FIG_W, FIG_H, FS = 7.84, 2.57, 8.6
RANK_STAT = "median_abs"         # the Table tab:budget statistic; "sd" is reported as the alternative
# Appendix design table (midl27.tex, "Motion-prone population"): SD of the change, MR-ART worst score / ds004332 nodding
# without correction; hippocampus, amygdala, thalamus, cortex (lateral ventricles not in that table).
TABLE_DESIGN_SD = {"hippocampus": (3.92, 9.92), "amygdala": (10.26, 20.41), "thalamus": (3.60, 2.48),
                   "cortex": (7.96, 4.73)}
TOL = 2e-3                      # tables are written with 3 decimals
TOOLS = list(rp.RQ4_METHODS)
LABEL = dict(rp.METHOD_LABEL)          # the row labels of Figure 3 (fig_matrix_by_contrast)
STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "lat_ventricles"]
TITLE = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus", "cortex": "Cortex",
         "lat_ventricles": "Lat. ventricles"}
MOTION_LABEL = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus",
                "cortex": "Cerebral cortex (DKT sum)", "lat_ventricles": "Lateral ventricles"}
# Table tab:budget (midl27.tex), "Score 3, bad (n=197)": median absolute change from the still scan, %.
TABLE_SCORE3_MEDIAN = {"hippocampus": 1.20, "amygdala": 5.05, "thalamus": 2.34, "cortex": 3.27,
                       "lat_ventricles": 0.89}
# Spot checks: SRPBS 7-tool table (hippocampus FastSurfer, FreeSurfer 8), ON-Harmony table (hippocampus FastSurfer).
SPOT = {("SRPBS", "hippocampus", "fastsurfer"): 2.022, ("SRPBS", "hippocampus", "fs8"): 3.437,
        ("ON-Harmony", "hippocampus", "fastsurfer"): 2.800}
DATASETS = ["SIMON", "SRPBS", "ON-Harmony"]
DSTYLE = {"SIMON": ("#0072B2", "o"), "SRPBS": ("#E69F00", "s"), "ON-Harmony": ("#009E73", "^")}
DLABEL = {"SIMON": "SIMON, 1 person, 9 sessions", "SRPBS": "SRPBS, 9 people, 9 sites",
          "ON-Harmony": "ON-Harmony, 20 people, 8 scanners"}


def check(name: str, mine: float, theirs: float, tol: float = TOL) -> None:
    if not abs(mine - theirs) <= tol:
        raise SystemExit(f"{name}: {mine} differs from {theirs}")


def row(d, s, t, sd, src):
    return {"dataset": d, "structure": s, "tool": t, "tool_label": LABEL[t], "sd_over_scanners": sd, "source": src}


def simon(run: Path) -> list[dict]:
    summ = json.loads((run / "summary.json").read_text())
    sessions, tools = summ["meta"]["scanner_order"], summ["meta"]["tool_order"]
    if sorted(tools) != sorted(TOOLS) or len(sessions) != 9:
        raise SystemExit("SIMON matrix run is not 9 tools x 9 sessions")
    vol = Path(summ["inputs"]["simon_tsv"])
    d = pd.read_csv(vol, sep="\t")
    d = d[d.method.isin(tools) & d.session.isin(sessions)]
    stored = pd.read_csv(run / "per_tool.tsv", sep="\t")
    out = []
    for s in STRUCTS:
        y = 100 * np.log(d[d.structure == s].pivot(index="method", columns="session", values="ml").loc[tools, sessions])
        if y.isna().any().any():
            raise SystemExit(f"SIMON {s}: incomplete 9 x 9 block")
        sd = y.std(axis=1, ddof=1)
        q = stored[stored.structure == s].set_index("tool")
        if len(q):
            for t in tools:
                check(f"SIMON {s} {t}", sd[t], q.at[t, "sd_over_scanners"])
            src = f"{vol} (asserted against {run / 'per_tool.tsv'})"
        else:
            src = f"{vol} (same 9 sessions as {run}; structure not in per_tool.tsv)"
        out += [row("SIMON", s, t, float(sd[t]), src) for t in tools]
    return out


def srpbs(tab_path: Path, cells_run: Path) -> list[dict]:
    """tab_path: sd_over_sites_per_tool.tsv (tools x structures, rq4_srpbs.py). cells_run: a v24_p1 matrix run of the
    same sites whose cells.tsv holds the person-centred site means; every tool and structure in both is recomputed."""
    tab = pd.read_csv(tab_path, sep="\t", index_col=0)
    cells = pd.read_csv(cells_run / "cells.tsv", sep="\t", dtype={"scanner": str})
    sites = sorted(cells.scanner.unique())
    if len(sites) != 9 or "UTO" in sites:
        raise SystemExit(f"SRPBS cells are not 9 sites without UTO: {sites}")
    out = []
    for s in STRUCTS:
        c = cells[(cells.structure == s) & cells.tool.isin(tab.index)]
        if len(c):
            m = c.pivot(index="tool", columns="scanner", values="y").loc[:, sites]
            again = m.std(axis=1, ddof=1)
            for t in m.index:
                check(f"SRPBS {s} {t}", again[t], tab.at[t, s])
            src = f"{tab_path} (recomputed from {cells_run / 'cells.tsv'} for {len(m)} tools)"
        else:
            src = f"{tab_path} (not in {cells_run.name}; table only)"
        out += [row("SRPBS", s, t, float(tab.at[t, s]), src) for t in TOOLS if t in tab.index and np.isfinite(tab.at[t, s])]
    return out


def onh(tab_path: Path, offsets_path: Path) -> list[dict]:
    """tab_path: sd_per_tool.tsv (rq4_onh.py, additive estimator); offsets_path: scanner_offsets_*.tsv of the same run."""
    tab = pd.read_csv(tab_path, sep="\t")
    off = pd.read_csv(offsets_path, sep="\t")
    out = []
    for s in STRUCTS:
        q = tab[tab.structure == s].set_index("tool")
        m = off[off.structure == s].pivot(index="tool", columns="scanner", values="offset_logpct")
        if m.shape[1] != 8 or sorted(m.index) != sorted(q.index):
            raise SystemExit(f"ON-Harmony {s}: offsets are not the tools of the SD table x 8 scanners")
        again = m.std(axis=1, ddof=1)
        for t in q.index:
            check(f"ON-Harmony {s} {t}", again[t], q.at[t, "sd_over_scanners"])
        src = f"{tab_path} (recomputed from {offsets_path})"
        out += [row("ON-Harmony", s, t, float(q.at[t, "sd_over_scanners"]), src) for t in TOOLS if t in q.index]
    return out


def motion(run: Path) -> pd.DataFrame:
    """Both motion datasets from one run (p1_motion_profile): MR-ART score 3 (n=197, failed segmentations kept) and
    ds004332 nodding without prospective correction (n=22). Median absolute change (the Table tab:budget statistic)
    and SD of the signed change (the appendix design table) per structure, each asserted against the paper."""
    cfg = json.loads((run / "run_config.json").read_text())
    if cfg["mrart_cell"] != "score == 3, failed segmentations kept" or "flags14" not in cfg["mrart"]:
        raise SystemExit("motion run is not score 3 with the 14 failed segmentations kept")
    if cfg["ds004332_cell"].get("condition") != "nod" or cfg["ds004332_cell"].get("pmc") != "off":
        raise SystemExit("ds004332 cell is not nodding without prospective correction")
    p = pd.read_csv(run / "profile_by_structure.tsv", sep="\t").set_index("structure")
    rows = []
    for s in STRUCTS:
        r = p.loc[MOTION_LABEL[s]]
        if int(r.mrart_n_scans) != 197 or int(r.ds004332_n_scans) != 22:
            raise SystemExit(f"{s}: scan counts {r.mrart_n_scans}, {r.ds004332_n_scans}; the paper has 197 and 22")
        check(f"MR-ART {s} median vs Table tab:budget", round(float(r.mrart_median_abs_pct), 2),
              TABLE_SCORE3_MEDIAN[s], 1e-9)
        if s in TABLE_DESIGN_SD:
            check(f"MR-ART {s} SD vs design table", round(float(r.mrart_sd_pct), 2), TABLE_DESIGN_SD[s][0], 1e-9)
            check(f"ds004332 {s} SD vs design table", round(float(r.ds004332_sd_pct), 2), TABLE_DESIGN_SD[s][1], 1e-9)
        rows.append({"structure": s, "mrart_median_abs": float(r.mrart_median_abs_pct),
                     "ds004332_median_abs": float(r.ds004332_median_abs_pct), "mrart_sd": float(r.mrart_sd_pct),
                     "ds004332_sd": float(r.ds004332_sd_pct), "source_motion": str(run / "profile_by_structure.tsv")})
    m = pd.DataFrame(rows)
    for stat in ("median_abs", "sd"):
        # Rank rule: divide each dataset's values by its geometric mean over the 5 candidate structures, then take
        # the geometric mean of the two normalised values (= the mean on the log scale, as motion_profile_ranked.py),
        # so neither dataset dominates through its scale.
        z = sum(np.log(m[f"{d}_{stat}"]) - np.log(m[f"{d}_{stat}"]).mean() for d in ("mrart", "ds004332")) / 2
        m[f"score_{stat}"] = np.exp(z)
        # arithmetic variant, reported only: each value divided by its dataset's mean, then averaged
        m[f"score_arith_{stat}"] = sum(m[f"{d}_{stat}"] / m[f"{d}_{stat}"].mean() for d in ("mrart", "ds004332")) / 2
    return m.sort_values(f"score_{RANK_STAT}").reset_index(drop=True)


def select(mot: pd.DataFrame, stat: str = None) -> list:
    """Groups (label, structures): lowest, average, highest. Lowest and highest are taken per motion dataset; if the
    two datasets disagree, both structures are shown. Average = the structure whose combined score is closest to the
    mean combined score on the log scale (= 1 by construction)."""
    stat = stat or RANK_STAT
    lows = [mot.loc[mot[f"{d}_{stat}"].idxmin(), "structure"] for d in ("mrart", "ds004332")]
    highs = [mot.loc[mot[f"{d}_{stat}"].idxmax(), "structure"] for d in ("mrart", "ds004332")]
    order = list(mot.sort_values(f"score_{stat}").structure)
    low = [s for s in order if s in lows]
    high = [s for s in order if s in highs]
    rest = mot[~mot.structure.isin(low + high)]
    mid = rest.loc[np.abs(np.log(rest[f"score_{stat}"])).idxmin(), "structure"]
    return [("lowest", low), ("average", [mid]), ("highest", high)]


def _host(path: Path) -> str:
    t = path.read_text(errors="replace").splitlines()
    mt = [x.rsplit("/", 1)[1] for x in t if "machineTypes/" in x]
    cpu = [x.split(":", 1)[1].strip() for x in t if x.startswith("Model name")]
    ncpu = [x.strip() for x in t if x.strip().isdigit()]
    return f"{mt[0] if mt else 'machine type not recorded'}, {ncpu[0] if ncpu else '?'} vCPU {cpu[0] if cpu else ''}".strip()


def runtimes(fs_runlogs: list, seg_dir: Path, seg_host: Path, fs_out: Path) -> pd.DataFrame:
    """Measured runtime per scan (median wall seconds over successful jobs, rc == 0). Different machines: the
    hardware is written next to every number. FS 7.4 long = median long run + (summed base runs / number of long
    runs), as asked; it needs the FS 7.4 cross run of every scan as its input, which is not added."""
    logs = []
    for f in fs_runlogs:
        d = pd.read_csv(f, sep="\t")
        d = d[d.rc == 0].assign(host=_host(f.parent / "versions" / "host.txt"), src=str(f))
        logs.append(d)
    d = pd.concat(logs)
    rows = []

    def fs_row(tool, stage):
        q = d[d.stage == stage]
        thr = sorted(q.threads.unique())
        rows.append({"tool": tool, "runtime_s": float(q.wall_s.median()), "n_scans": len(q), "status": "measured",
                     "hardware": f"{thr} thread(s) per job; " + " / ".join(sorted(q.host.unique())),
                     "source": " ; ".join(sorted(q.src.unique()))})
    fs_row("fs74_cross", "fs74x")
    fs_row("fs8", "fs8")
    fs_row("samseg", "samseg")
    lo, ba = d[d.stage == "fs74long"], d[d.stage == "fs74base"]
    rows.append({"tool": "fs74_long", "runtime_s": float(lo.wall_s.median() + ba.wall_s.sum() / len(lo)),
                 "n_scans": len(lo), "status": f"measured (long median + {len(ba)} base runs shared over {len(lo)} scans;"
                 " the required FS 7.4 cross input is not added)",
                 "hardware": "long 1 thread, base 2 threads; " + " / ".join(sorted(pd.concat([lo, ba]).host.unique())),
                 "source": " ; ".join(sorted(pd.concat([lo, ba]).src.unique()))})
    host = _host(seg_host)
    for t in ("synthseg", "tigerbx", "brainchop_mindmap", "brainchop_mindsnap"):
        q = pd.read_csv(seg_dir / t / "runlog.tsv", sep="\t")
        q = q[q.rc == 0]
        rows.append({"tool": t, "runtime_s": float(q.wall_s.median()), "n_scans": len(q), "status": "measured",
                     "hardware": f"CPU, 4 threads per job (job.sh NTHREADS default), 4 jobs at once; {host}",
                     "source": str(seg_dir / t / "runlog.tsv")})
    tot = []
    for f in sorted(fs_out.glob("*/scripts/deep-seg.log")):
        sec = [float(x.split("finished in ")[1].split()[0]) for x in f.read_text(errors="replace").splitlines()
               if "inference on" in x and "finished in" in x]
        if len(sec) == 3:
            tot.append(sum(sec))
    if not tot:
        raise SystemExit("no FastSurfer inference times found")
    rows.append({"tool": "fastsurfer", "runtime_s": float(np.median(tot)), "n_scans": len(tot),
                 "status": "partial: the 3 view inferences only (deep-seg.log); full wall time not logged",
                 "hardware": "GPU NVIDIA T4 (from the run folder name fastsurfer-2.5.3-segonly-gpu-t4-v1)",
                 "source": f"{fs_out}/*/scripts/deep-seg.log"})
    rt = pd.DataFrame(rows)
    if sorted(rt.tool) != sorted(TOOLS):
        raise SystemExit("runtime table does not cover the 9 tools")
    rt = rt.sort_values("runtime_s", ascending=False).reset_index(drop=True)
    rt["row"] = np.arange(1, len(rt) + 1)
    rt["runtime_status"] = rt.status
    rt["source_runtime"] = rt.source

    def fmt(x, st):
        lab = f"{x / 3600:.1f} h" if x >= 3600 else (f"{x / 60:.0f} min" if x >= 120 else f"{x:.0f} s")
        return lab + ("*" if st.startswith("partial") else "")
    rt["runtime_label"] = [fmt(x, st) for x, st in zip(rt.runtime_s, rt.status)]
    return rt


def draw(v: pd.DataFrame, mot: pd.DataFrame, rt: pd.DataFrame, png: Path) -> None:
    rows_order = list(rt.tool)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK,
                         "axes.labelcolor": mx.INK, "hatch.color": "#b0b0b0", "hatch.linewidth": 0.5})
    groups = select(mot)
    cols = [s for _, g in groups for s in g]
    firsts = {g[0] for _, g in groups[1:]}
    mm = mot.set_index("structure")
    W, H = FIG_W, FIG_H
    left, right, top, bottom = 1.86, 0.78, 0.66, 0.52
    sub, group_gap, col_gap = 1.0, 0.9, 0.25            # in sub-cell units
    xs, centres = [], []
    x = 0.0
    for i, s in enumerate(cols):
        if i and s in firsts:
            x += group_gap
        elif i:
            x += col_gap
        xs.append([x + k * sub for k in range(3)])
        centres.append(x + 1.5 * sub)
        x += 3 * sub
    xmax = x
    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#9cc3f0", rp.BLUE, "#0b3a75"])
    vmax = VMAX_CAP                                     # colour capped; the printed value is exact
    norm = Normalize(0, vmax)
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    nt = len(rows_order)
    for ci, s in enumerate(cols):
        for k, d in enumerate(DATASETS):
            q = v[(v.dataset == d) & (v.structure == s)].set_index("tool")
            for ri, t in enumerate(rows_order):
                x0, y0 = xs[ci][k], ri
                if t not in q.index:
                    ax.add_patch(plt.Rectangle((x0, y0), sub, 1, facecolor="white", edgecolor="#b0b0b0", hatch="////",
                                               lw=0.4))
                    ax.text(x0 + sub / 2, y0 + 0.5, "n/a", ha="center", va="center", fontsize=FS, color=mx.INK2,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
                    continue
                val = float(q.at[t, "sd_over_scanners"])
                ax.add_patch(plt.Rectangle((x0, y0), sub, 1, facecolor=cmap(norm(val)), edgecolor="white", lw=0.5))
                ax.text(x0 + sub / 2, y0 + 0.5, f"{val:.1f}", ha="center", va="center", fontsize=FS,
                        color="#ffffff" if norm(val) > 0.55 else mx.INK)
        for k, lab in enumerate("SRO"):
            ax.text(xs[ci][k] + sub / 2, -0.15, lab, ha="center", va="bottom", fontsize=FS, color=mx.INK2)
        ax.text(centres[ci], nt + 0.25, f"{TITLE[s]}\nMR-ART {mm.at[s, 'mrart_' + RANK_STAT]:.1f}\nds004332 {mm.at[s, 'ds004332_' + RANK_STAT]:.1f}", ha="center", va="top", fontsize=FS,
                linespacing=1.15)
    i0 = 0
    for lab, g in groups:
        gc = (xs[i0][0] + xs[i0 + len(g) - 1][2] + sub) / 2
        ax.text(gc, -1.1, f"{lab} motion error", ha="center", va="bottom", fontsize=FS, color=mx.INK2)
        i0 += len(g)
    ax.set_xlim(-0.05, xmax + 0.05)
    ax.set_ylim(nt, 0)
    ax.set_yticks(np.arange(nt) + 0.5)
    ax.set_yticklabels([f"{LABEL[t]}  {r}" for t, r in zip(rt.tool, rt.runtime_label)], fontsize=FS)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([(W - right + 0.12) / W, bottom / H, 0.11 / W, (H - top - bottom) / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max")
    cb.set_label("tool SD (log %)", fontsize=FS, labelpad=2)
    cb.ax.tick_params(labelsize=FS, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.text(0.05 / W, 1 - 0.04 / H, "S | R | O: SIMON (1) | SRPBS (9) | ON-Harmony (20 people). Slowest tool on top; *GPU inference only",
             ha="left", va="top", fontsize=FS, color=mx.INK)
    fig.savefig(png.with_suffix(".png"), dpi=300)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-run", "srpbs-sd", "srpbs-cells-run", "onh-sd", "onh-offsets", "motion-run", "png", "values-dir"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--fs-runlogs", required=True, type=Path, nargs="+", help="runlog.tsv of the FreeSurfer VMs")
    ap.add_argument("--seg-runlog-dir", required=True, type=Path, help="folder with <tool>/runlog.tsv (CPU tools)")
    ap.add_argument("--seg-host", required=True, type=Path, help="versions/host.txt of that VM")
    ap.add_argument("--fastsurfer-out", required=True, type=Path, help="FastSurfer out/ folder with */scripts/deep-seg.log")
    ap.add_argument("--spot-checks", required=True, choices=["on", "off"],
                    help="on: assert the SPOT values of the 2026-12-12 inputs; off for updated RQ4 inputs")
    a = ap.parse_args(argv)
    if a.values_dir.exists():
        raise SystemExit(f"{a.values_dir} exists; results go to a new folder")
    mot = motion(a.motion_run)
    v = pd.DataFrame(simon(a.simon_run) + srpbs(a.srpbs_sd, a.srpbs_cells_run) + onh(a.onh_sd, a.onh_offsets))
    if a.spot_checks == "on":
        for (d, s, t), want in SPOT.items():
            check(f"spot {d} {s} {t}",
                  float(v[(v.dataset == d) & (v.structure == s) & (v.tool == t)].sd_over_scanners.iloc[0]), want, 5e-4)
    groups = select(mot)
    a.values_dir.mkdir(parents=True)
    rt = runtimes(a.fs_runlogs, a.seg_runlog_dir, a.seg_host, a.fastsurfer_out)
    draw(v, mot, rt, a.png)
    rt.to_csv(a.values_dir / "runtimes.csv", index=False, float_format="%.1f")
    print(rt[["tool", "runtime_s", "n_scans", "status", "hardware"]].to_string(index=False))
    cols = [s for _, g in groups for s in g]
    grp = {s: lab for lab, g in groups for s in g}
    out = v[v.structure.isin(cols)].merge(mot, on="structure").merge(
        rt[["tool", "row", "runtime_s", "runtime_status", "hardware", "source_runtime"]].rename(
            columns={"row": "row_from_top"}), on="tool")
    out["column"] = out.structure.map({s: i + 1 for i, s in enumerate(cols)})
    out["group"] = out.structure.map(grp)
    out = out.sort_values(["column", "dataset", "tool"],
                          key=lambda c: c.map({t: i for i, t in enumerate(TOOLS)}) if c.name == "tool" else
                          (c.map({d: i for i, d in enumerate(DATASETS)}) if c.name == "dataset" else c))
    keep = ["row_from_top", "runtime_s", "runtime_status", "hardware", "source_runtime", "column", "group", "structure", "dataset", "tool", "tool_label", "sd_over_scanners", "mrart_median_abs",
            "ds004332_median_abs", "mrart_sd", "ds004332_sd", "source", "source_motion"]
    out[keep].to_csv(a.values_dir / "values.csv", index=False, float_format="%.4f")
    mot.to_csv(a.values_dir / "motion_ranking.csv", index=False, float_format="%.4f")
    (a.values_dir / "config.json").write_text(json.dumps({
        "inputs": {k: str(x) for k, x in vars(a).items()}, "rank_stat": RANK_STAT,
        "groups": groups, "groups_if_sd": select(mot, "sd"), "width_in": FIG_W, "height_in": FIG_H,
        "font_pt": FS, "command": sys.argv}, indent=1))
    show = ["structure", "mrart_median_abs", "ds004332_median_abs", "score_median_abs", "score_arith_median_abs",
            "mrart_sd", "ds004332_sd", "score_sd", "score_arith_sd"]
    print(mot[show].round(3).to_string(index=False))
    print("groups (median):", groups)
    print("groups (sd):", select(mot, "sd"))
    print(out.pivot_table(index=["column", "structure", "tool"], columns="dataset", values="sd_over_scanners")
          .reindex(columns=DATASETS).round(2).to_string())


if __name__ == "__main__":
    main()
