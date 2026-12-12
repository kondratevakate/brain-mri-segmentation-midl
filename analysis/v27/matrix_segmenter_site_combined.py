"""Combined appendix figure of the hippocampal segmenter x scanner residuals (RQ4) in three datasets, one colour scale:
  (a) SIMON, 9 sessions x 9 segmenters: the run of the existing SIMON matrix (fig_matrix_by_contrast*,
      p1_matrix_asym .../matrix_simon_v2), sessions ordered by the cortex to white matter ratio as there;
      shared fraction from the fig2 decomposition table behind the main text ("31% ... 95% interval 7 to 46%")
  (b) SRPBS, 10 sites x 5 segmenters: the run of matrix_srpbs_segmenter_site.py (its config.json gives the inputs)
  (c) ON-Harmony, 8 scanners x 6 segmenters: the run of matrix_onh_segmenter_scanner.py (its config.json)
Rows: one segmenter order for all panels (rq4_confound_plots.RQ4_METHODS); a segmenter not run on a dataset is a
blank row labelled "not run" (no values). Each panel's residuals are relative to that panel's own segmenter set.
Layout: (a) on top with the colour bar, (b) and (c) side by side below; 6.0 in wide (MIDL \\linewidth), so fonts print at
their nominal size (>= 6 pt). For every panel the script recomputes the interaction SD from the drawn residuals and
asserts it equals the source run (and the shared fraction for SIMON and ON-Harmony).

    python -I matrix_segmenter_site_combined.py --simon-run DIR --simon-props TSV --simon-fig2 TSV
        --srpbs-fig DIR --onh-fig DIR --out NEW_DIR [--vmax 6]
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
import matrix_onh_segmenter_scanner as mon  # noqa: E402
import matrix_order as mo  # noqa: E402

ROWS = list(mx.SIMON_TOOLS)
STRUCTURE = "hippocampus"
TOL = 1e-3
# SIMON tick model names (run meta scanner_tick is cut at 11 characters); as in the fig_matrix_by_contrast caption
SIMON_MODEL = {"T5": "T5", "Achieva": "Achieva", "TrioTim": "Trio", "SonataVisio": "Sonata", "Intera": "Intera",
               "Prisma fit": "Prisma", "Achieva dSt": "Ach. dS"}
ROW_H = 0.175                         # inches per row, the same in all panels


def resid_sd(v: pd.DataFrame) -> float:
    r = v.to_numpy()
    return float(np.sqrt((r ** 2).sum() / ((r.shape[0] - 1) * (r.shape[1] - 1))))


def check(name: str, mine: float, theirs: float) -> None:
    if abs(mine - theirs) > TOL:
        raise SystemExit(f"{name}: {mine} differs from the source {theirs}")


def simon_panel(run: Path, props: Path, fig2: Path) -> dict:
    ds = mo.load_run(run)
    p = pd.read_csv(props, sep="\t", index_col=0)
    order = list(p.sort_values("gm_wm").index)
    if sorted(order) != sorted(ds["meta"]["scanner_order"]):
        raise SystemExit("SIMON sessions of the properties table and the run differ")
    tools = ds["meta"]["tool_order"]
    v = ds["res"][ds["res"].structure == STRUCTURE].pivot(index="tool", columns="scanner",
                                                          values="residual").loc[tools, order]
    cells = pd.read_csv(run / "cells.tsv", sep="\t", dtype={"scanner": str})
    m = cells[cells.structure == STRUCTURE].pivot(index="tool", columns="scanner", values="y").loc[tools, order]
    r, _, _ = mx.interaction(m)
    if float(np.abs(r.to_numpy() - v.to_numpy()).max()) > TOL:
        raise SystemExit("SIMON residuals.tsv does not match cells.tsv")
    sh_sd, inter, _ = f2.decompose(m.T.to_numpy())
    frac = sh_sd ** 2 / (sh_sd ** 2 + inter ** 2)
    t = pd.read_csv(fig2, sep="\t")
    t = t[t.structure == STRUCTURE].iloc[0]
    if sorted(t.methods.split(",")) != sorted(tools) or int(t.n_sessions) != m.shape[1]:
        raise SystemExit(f"fig2 table row is {t.methods} on {t.n_sessions} sessions, not this run")
    check("SIMON interaction SD (run)", resid_sd(v), ds["overall"][STRUCTURE]["interaction_sd"])
    check("SIMON interaction SD (fig2)", inter, t.mxs_sd_pct)
    check("SIMON shared fraction", frac, t.shared_share_of_variance)
    ticks = []
    for s in order:
        year, model, field = ds["meta"]["scanner_tick"][s].splitlines()
        ticks.append(f"{year}\n{SIMON_MODEL.get(model, model)}\n{field}\n{p.loc[s, 'gm_wm']:.2f}")
    return {"v": v, "ticks": ticks, "label": "a", "name": "SIMON",
            "title": f"SIMON, 1 person, 9 sessions, 9 segmenters;\ninteraction SD {inter:.2f}%, shared "
                     f"{100 * frac:.0f}% ({100 * t.share_ci_lo:.0f} to {100 * t.share_ci_hi:.0f}%)",
            "interaction_sd": inter, "shared_fraction": frac, "ci": [float(t.share_ci_lo), float(t.share_ci_hi)],
            "source": str(run)}


def srpbs_panel(fig_dir: Path) -> dict:
    cfg = json.loads((fig_dir / "config.json").read_text())
    inp = cfg["inputs"]
    ds = mo.load_run(Path(inp["matrix_run"]))
    sites, tools = cfg["site_order"], cfg["rows"]
    v = ds["res"][ds["res"].structure == STRUCTURE].pivot(index="tool", columns="scanner",
                                                          values="residual").loc[tools, sites]
    csv = pd.read_csv(fig_dir / "fig_matrix_srpbs_segmenter_site.csv", index_col=0)
    drawn = csv.loc[[mx.TOOL_LABEL.get(t, t) for t in tools], sites].to_numpy(float)
    if float(np.abs(drawn - v.to_numpy()).max()) > TOL:
        raise SystemExit("SRPBS residuals differ from the single-panel figure CSV")
    sh = pd.read_csv(inp["shared"], sep="\t")
    sh = sh[(sh.dataset == "srpbs") & (sh.tool_set == "c5") & (sh.structure == STRUCTURE)].iloc[0]
    check("SRPBS interaction SD (run)", resid_sd(v), cfg["interaction_sd"])
    check("SRPBS interaction SD (shared table)", resid_sd(v), sh.interaction_sd)
    n = csv.loc["people per site", sites].astype(int)
    gm = csv.loc["gm_wm ratio", sites]
    ticks = [f"{s}\n{gm[s]:.2f}\nn={n[s]}" for s in sites]
    return {"v": v, "ticks": ticks, "label": "b", "name": "SRPBS",
            "title": f"SRPBS, 9 people, 10 sites, 5 segmenters;\ninteraction SD {resid_sd(v):.2f}%, shared "
                     f"{100 * sh.shared_fraction:.0f}% ({100 * sh.frac_ci_lo:.0f} to {100 * sh.frac_ci_hi:.0f}%)",
            "interaction_sd": resid_sd(v), "shared_fraction": float(sh.shared_fraction),
            "ci": [float(sh.frac_ci_lo), float(sh.frac_ci_hi)], "source": str(fig_dir)}


def onh_panel(fig_dir: Path) -> dict:
    cfg = json.loads((fig_dir / "config.json").read_text())
    run = Path(cfg["inputs"]["run"])
    m, _ = mon.cell_matrix(run, cfg["estimator"])
    v, _, _ = mx.interaction(m)
    sh_sd, inter, _ = f2.decompose(m.T.to_numpy())
    frac = sh_sd ** 2 / (sh_sd ** 2 + inter ** 2)
    check("ON-Harmony interaction SD", inter, cfg["interaction_sd"])
    check("ON-Harmony shared fraction", frac, cfg["shared_fraction"])
    n = mon.people_per_scanner(run)
    # model, then site and scanner number of the code (OXF1PRI -> OXF1), then people
    ticks = [f"{mon.SCANNER_TICK[s].split()[0]}\n{s[:4]}\nn={n[s]}" for s in mon.SCANNER_ORDER]
    return {"v": v, "ticks": ticks, "label": "c", "name": "ON-Harmony",
            "title": f"ON-Harmony, 20 people, 8 scanners, 6 segmenters;\ninteraction SD {inter:.2f}%, shared "
                     f"{100 * frac:.0f}% ({100 * cfg['frac_ci_lo']:.0f} to {100 * cfg['frac_ci_hi']:.0f}%)",
            "interaction_sd": inter, "shared_fraction": frac, "ci": [cfg["frac_ci_lo"], cfg["frac_ci_hi"]],
            "source": str(fig_dir)}


ROW_LABEL = {**mx.TOOL_LABEL, "brainchop_mindmap": "mindmap", "brainchop_mindsnap": "mindsnap"}  # brainchop


def draw(panels: list, path: Path, vmax: float) -> float:
    """(a) on top with a vertical colour bar; (b) | (c) below. 6.0 in wide; returns the height (in)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK})
    width, left, gap = 6.0, 0.6, 0.1
    cell_w = {"a": 0.45, "b": 0.24, "c": 0.36}
    n_rows = len(ROWS)
    hm = n_rows * ROW_H
    title_h, ticks_top, ticks_bot, mid = 0.36, 0.52, 0.42, 0.06
    height = title_h + hm + ticks_top + mid + title_h + hm + ticks_bot
    y_top = height - title_h - hm
    y_bot = y_top - ticks_top - mid - title_h - hm
    a, b, c = panels
    pos = {"a": (left, y_top), "b": (left, y_bot),
           "c": (left + b["v"].shape[1] * cell_w["b"] + gap, y_bot)}
    if pos["c"][0] + c["v"].shape[1] * cell_w["c"] > width:
        raise SystemExit("panels (b) and (c) do not fit 6.0 in")
    fig = plt.figure(figsize=(width, height))
    cmap = mx._cmap()
    im = None
    for p in panels:
        x, y = pos[p["label"]]
        w = p["v"].shape[1] * cell_w[p["label"]]
        ax = fig.add_axes([x / width, y / height, w / width, hm / height])
        arr = p["v"].reindex(ROWS).to_numpy(float)
        im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        nc = arr.shape[1]
        for i, t in enumerate(ROWS):
            if np.isnan(arr[i]).all():
                ax.add_patch(plt.Rectangle((-0.5, i - 0.5), nc, 1, facecolor="#f4f4f4", edgecolor="none"))
                ax.text((nc - 1) / 2, i, "not run", ha="center", va="center", fontsize=6.3, color=mx.INK2)
                continue
            if np.isnan(arr[i]).any():
                raise SystemExit(f"{p['name']} {t}: partial row")
            for j in range(nc):
                ax.text(j, i, f"{arr[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                        color="#ffffff" if abs(arr[i, j]) > 0.6 * vmax else mx.INK)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([ROW_LABEL.get(t, t) for t in ROWS] if p["label"] in "ab" else [], fontsize=6.5)
        ax.set_xticks(range(nc))
        ax.set_xticklabels(p["ticks"], fontsize=6)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"({p['label']}) {p['title']}", loc="left", fontsize=6.6, pad=3)
    xc = left + a["v"].shape[1] * cell_w["a"] + 0.25
    cax = fig.add_axes([xc / width, y_top / height, 0.09 / width, hm / height])
    cb = fig.colorbar(im, cax=cax, orientation="vertical", extend="both")
    cb.set_label("segmenter-specific residual (log %)\nred: this segmenter sees the\nscanner higher than the others",
                 fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return height


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-run", "simon-props", "simon-fig2", "srpbs-fig", "onh-fig", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--vmax", type=float, default=mx.VMAX_CAP, help="colour cap; the SIMON figure uses 6.0")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    panels = [simon_panel(a.simon_run, a.simon_props, a.simon_fig2), srpbs_panel(a.srpbs_fig), onh_panel(a.onh_fig)]
    a.out.mkdir(parents=True)
    stem = a.out / "fig_matrix_segmenter_site_combined"
    h = draw(panels, stem, a.vmax)
    rows = []
    for p in panels:
        v = p["v"].reindex(ROWS)
        for t in ROWS:
            for s, tick in zip(p["v"].columns, p["ticks"]):
                rows.append({"panel": p["label"], "dataset": p["name"], "segmenter": mx.TOOL_LABEL.get(t, t),
                             "scanner": s, "column_label": tick.replace("\n", " "),
                             "residual_logpct": v.loc[t, s] if t in p["v"].index else np.nan,
                             "run": t in p["v"].index})
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False, float_format="%.4f")
    (a.out / "config.json").write_text(json.dumps({
        "inputs": {k: str(x) for k, x in vars(a).items()}, "rows": ROWS, "height_in": h, "width_in": 6.0,
        "panels": [{k: p[k] for k in ("label", "name", "title", "interaction_sd", "shared_fraction", "ci", "source")}
                   | {"columns": list(p["v"].columns), "segmenters": list(p["v"].index)} for p in panels],
        "vmax": a.vmax, "command": sys.argv}, indent=1))
    for p in panels:
        print(p["label"], p["title"].replace("\n", " "))
    print(f"figure 6.0 x {h:.2f} in")


if __name__ == "__main__":
    main()
