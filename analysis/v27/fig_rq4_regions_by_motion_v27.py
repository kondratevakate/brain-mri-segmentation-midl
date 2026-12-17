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


def srpbs(fig_dir: Path) -> list[dict]:
    cfg = json.loads((fig_dir / "config.json").read_text())
    if cfg.get("tool_set") != "c7":
        raise SystemExit("SRPBS figure run is not tool set c7")
    run = Path(cfg["inputs"]["matrix_run"])
    tab_path = Path(cfg["inputs"]["shared"]).parent / "sd_over_sites_per_tool.tsv"
    tab = pd.read_csv(tab_path, sep="\t", index_col=0)
    cells = pd.read_csv(run / "cells.tsv", sep="\t", dtype={"scanner": str})
    sites = cfg["site_order"]
    if len(sites) != 9 or "UTO" in sites or len(tab) != 7:
        raise SystemExit("SRPBS run is not 9 sites without UTO x 7 tools")
    out = []
    for s in STRUCTS:
        c = cells[cells.structure == s]
        if len(c):
            m = c.pivot(index="tool", columns="scanner", values="y").loc[tab.index, sites]
            again = m.std(axis=1, ddof=1)
            for t in tab.index:
                check(f"SRPBS {s} {t}", again[t], tab.at[t, s])
            src = f"{tab_path} (recomputed from {run / 'cells.tsv'})"
        else:
            src = f"{tab_path} (not in {run.name}; table only)"
        out += [row("SRPBS", s, t, float(tab.at[t, s]), src) for t in TOOLS if t in tab.index]
    return out


def onh(fig_dir: Path) -> list[dict]:
    cfg = json.loads((fig_dir / "config.json").read_text())
    if cfg["estimator"] != "additive":
        raise SystemExit("ON-Harmony figure run does not use the additive estimator")
    run = Path(cfg["inputs"]["run"])
    tab = pd.read_csv(run / "sd_per_tool.tsv", sep="\t")
    off = pd.read_csv(run / "scanner_offsets_all6.tsv", sep="\t")
    out = []
    for s in STRUCTS:
        q = tab[tab.structure == s].set_index("tool")
        m = off[off.structure == s].pivot(index="tool", columns="scanner", values="offset_logpct")
        if m.shape != (6, 8) or len(q) != 6:
            raise SystemExit(f"ON-Harmony {s}: not 6 tools x 8 scanners")
        again = m.std(axis=1, ddof=1)
        for t in q.index:
            check(f"ON-Harmony {s} {t}", again[t], q.at[t, "sd_over_scanners"])
        src = f"{run / 'sd_per_tool.tsv'} (recomputed from {run / 'scanner_offsets_all6.tsv'})"
        out += [row("ON-Harmony", s, t, float(q.at[t, "sd_over_scanners"]), src) for t in TOOLS if t in q.index]
    return out


def motion(run: Path) -> pd.DataFrame:
    cfg = json.loads((run / "run_config.json").read_text())
    if cfg["mrart_cell"] != "score == 3, failed segmentations kept" or "flags14" not in cfg["mrart"]:
        raise SystemExit("motion run is not score 3 with the 14 failed segmentations kept")
    p = pd.read_csv(run / "profile_by_structure.tsv", sep="\t").set_index("structure")
    rows = []
    for s in STRUCTS:
        r = p.loc[MOTION_LABEL[s]]
        if int(r.mrart_n_scans) != 197:
            raise SystemExit(f"MR-ART {s}: {r.mrart_n_scans} scans, the table has 197")
        check(f"MR-ART {s} median vs Table tab:budget", round(float(r.mrart_median_abs_pct), 2),
              TABLE_SCORE3_MEDIAN[s], 1e-9)
        rows.append({"structure": s, "mrart_sd": float(r.mrart_sd_pct), "mrart_median_abs": float(r.mrart_median_abs_pct),
                     "source_mrart": str(run / "profile_by_structure.tsv")})
    return pd.DataFrame(rows).sort_values("mrart_sd").reset_index(drop=True)


def select(mot: pd.DataFrame) -> tuple[list, list]:
    """Low and high motion groups. All 5 candidate structures (the only ones in all three datasets' tables) are
    kept: the 3 lowest and the 2 highest MR-ART SD; the split is at the largest gap in the ranked SDs."""
    sd = mot.mrart_sd.to_numpy()
    cut = int(np.argmax(np.diff(sd))) + 1
    return list(mot.structure[:cut]), list(mot.structure[cut:])


def draw(v: pd.DataFrame, mot: pd.DataFrame, png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK,
                         "axes.labelcolor": mx.INK, "hatch.color": "#b0b0b0", "hatch.linewidth": 0.5})
    low, high = select(mot)
    cols = low + high
    msd = mot.set_index("structure").mrart_sd
    W, H = 6.0, 2.4
    left, right, top, bottom = 0.98, 0.52, 0.45, 0.36
    sub, group_gap, col_gap = 1.0, 0.9, 0.25            # in sub-cell units
    xs, centres = [], []
    x = 0.0
    for i, s in enumerate(cols):
        if i and s == high[0]:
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
    nt = len(TOOLS)
    for ci, s in enumerate(cols):
        for k, d in enumerate(DATASETS):
            q = v[(v.dataset == d) & (v.structure == s)].set_index("tool")
            for ri, t in enumerate(TOOLS):
                x0, y0 = xs[ci][k], ri
                if t not in q.index:
                    ax.add_patch(plt.Rectangle((x0, y0), sub, 1, facecolor="white", edgecolor="#b0b0b0", hatch="////",
                                               lw=0.4))
                    ax.text(x0 + sub / 2, y0 + 0.5, "n/a", ha="center", va="center", fontsize=6, color=mx.INK2,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
                    continue
                val = float(q.at[t, "sd_over_scanners"])
                ax.add_patch(plt.Rectangle((x0, y0), sub, 1, facecolor=cmap(norm(val)), edgecolor="white", lw=0.5))
                ax.text(x0 + sub / 2, y0 + 0.5, f"{val:.1f}", ha="center", va="center", fontsize=6,
                        color="#ffffff" if norm(val) > 0.55 else mx.INK)
        for k, lab in enumerate("SRO"):
            ax.text(xs[ci][k] + sub / 2, -0.15, lab, ha="center", va="bottom", fontsize=6, color=mx.INK2)
        ax.text(centres[ci], nt + 0.25, f"{TITLE[s]}\nMR-ART SD {msd[s]:.1f}", ha="center", va="top", fontsize=6.3,
                linespacing=1.15)
    gl = (xs[0][0] + xs[len(low) - 1][2] + sub) / 2
    gh = (xs[len(low)][0] + xs[-1][2] + sub) / 2
    ax.text(gl, -0.95, "lowest MR-ART motion error", ha="center", va="bottom", fontsize=6.3, color=mx.INK2)
    ax.text(gh, -0.95, "highest MR-ART motion error", ha="center", va="bottom", fontsize=6.3, color=mx.INK2)
    ax.set_xlim(-0.05, xmax + 0.05)
    ax.set_ylim(nt, 0)
    ax.set_yticks(np.arange(nt) + 0.5)
    ax.set_yticklabels([LABEL[t] for t in TOOLS], fontsize=6.3)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([(W - right + 0.12) / W, bottom / H, 0.09 / W, (H - top - bottom) / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max")
    cb.set_label("tool SD over scanners or sites (log %)", fontsize=6, labelpad=2)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.text(0.05 / W, 1 - 0.04 / H, "Sub-cells S | R | O = SIMON (1 person, 9 sessions) | SRPBS (9 people, 9 sites) | "
             "ON-Harmony (20 people, 8 scanners)",
             ha="left", va="top", fontsize=6, color=mx.INK)
    fig.savefig(png.with_suffix(".png"), dpi=300)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-run", "srpbs-fig", "onh-fig", "motion-run", "png", "values-dir"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.values_dir.exists():
        raise SystemExit(f"{a.values_dir} exists; results go to a new folder")
    mot = motion(a.motion_run)
    v = pd.DataFrame(simon(a.simon_run) + srpbs(a.srpbs_fig) + onh(a.onh_fig))
    for (d, s, t), want in SPOT.items():
        check(f"spot {d} {s} {t}", float(v[(v.dataset == d) & (v.structure == s) & (v.tool == t)].sd_over_scanners.iloc[0]),
              want, 5e-4)
    a.values_dir.mkdir(parents=True)
    draw(v, mot, a.png)
    out = v.merge(mot, on="structure")
    out["panel"] = out.structure.map({s: "abcde"[i] for i, s in enumerate(mot.structure)})
    out = out.sort_values(["panel", "dataset", "tool"],
                          key=lambda c: c.map({t: i for i, t in enumerate(TOOLS)}) if c.name == "tool" else
                          (c.map({d: i for i, d in enumerate(DATASETS)}) if c.name == "dataset" else c))
    cols = ["panel", "structure", "dataset", "tool", "tool_label", "sd_over_scanners", "mrart_sd", "mrart_median_abs",
            "source", "source_mrart"]
    out[cols].to_csv(a.values_dir / "values.csv", index=False, float_format="%.4f")
    (a.values_dir / "config.json").write_text(json.dumps({"inputs": {k: str(x) for k, x in vars(a).items()},
                                                          "panel_order": list(mot.structure), "width_in": 6.0,
                                                          "height_in": 2.4, "command": sys.argv}, indent=1))
    print("panel order (MR-ART SD):", ", ".join(f"{r.structure} {r.mrart_sd:.2f}" for r in mot.itertuples()))
    print(out.pivot_table(index=["structure", "tool"], columns="dataset", values="sd_over_scanners")
          .reindex(columns=DATASETS).round(2).to_string())


if __name__ == "__main__":
    main()
