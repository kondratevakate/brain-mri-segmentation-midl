"""RQ4 appendix figure, hippocampus: shared versus segmenter-specific scanner offsets in SIMON, SRPBS and ON-Harmony.

Same runs, cells and checks as matrix_segmenter_site_combined.py (which draws the residual heatmaps):
  (a) SIMON, 9 sessions x 9 segmenters (p1_matrix_asym .../matrix_simon_v2, sessions ordered by the cortex to white
      matter ratio as in fig_matrix_by_contrast); shared fraction from the fig2 decomposition table (main text 31%)
  (b) SRPBS, the run in the config.json of matrix_srpbs_segmenter_site.py; its tool_set (default c5: 10 sites x 5
      segmenters; c7 since 2026-12-12: 9 sites without UTO x 7 tools, SynthSeg has no UTO output)
  (c) ON-Harmony, 8 scanners x 6 segmenters (the run and estimator in the config.json of
      matrix_onh_segmenter_scanner.py; additive person + scanner fit, the main-text estimator)
Per segmenter, offset = its scanner cell minus its own mean over scanners (= shared offset + its residual); the
shared offset of a scanner = mean of the offsets over the segmenters of that dataset. Drawn: one dot per segmenter
(one colour and marker per segmenter across panels), a black bar per scanner at the shared offset.
(d) shared fraction with its 95% interval per dataset, and the interaction SD, read from the source tables and
asserted against a recomputation from the drawn cells.

    python -I rq4_shared_vs_specific.py --simon-run DIR --simon-props TSV --simon-fig2 TSV --srpbs-fig DIR
        --onh-fig DIR --out NEW_DIR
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
import matrix_segmenter_site_combined as mc  # noqa: E402

STRUCTURE = "hippocampus"
TOL = 1e-3
TOOLS = list(mx.SIMON_TOOLS)
# Paper tool names (midl27.tex Methods): FreeSurfer spelled out, brainchop models by model name.
LABEL = {**mx.TOOL_LABEL, "fs74_cross": "FreeSurfer 7.4 cross", "fs74_long": "FreeSurfer 7.4 long",
         "fs8": "FreeSurfer 8", "brainchop_mindmap": "mindmap", "brainchop_mindsnap": "mindsnap"}
# Okabe-Ito colours (colourblind-safe) plus distinct markers, so the 9 segmenters differ in two channels.
STYLE = {"fs74_cross": ("#E69F00", "o"), "fs74_long": ("#56B4E9", "s"), "fs8": ("#009E73", "^"),
         "samseg": ("#D55E00", "D"), "fastsurfer": ("#0072B2", "v"), "synthseg": ("#CC79A7", "P"),
         "tigerbx": ("#999999", "X"), "brainchop_mindmap": ("#F0E442", "<"), "brainchop_mindsnap": ("#7A4A1E", ">")}


def decomposition(m: pd.DataFrame) -> tuple[float, float, float]:
    """m: tools x scanners cells. Returns (shared SD, interaction SD, shared fraction) of fig2_decomposition_v3."""
    sh, inter, _ = f2.decompose(m.T.to_numpy())
    return sh, inter, sh ** 2 / (sh ** 2 + inter ** 2)


def check(name: str, mine: float, theirs: float) -> None:
    if abs(mine - theirs) > TOL:
        raise SystemExit(f"{name}: {mine} differs from the source {theirs}")


def residuals_match(m: pd.DataFrame, stored: pd.DataFrame, name: str) -> None:
    r, _, _ = mx.interaction(m)
    d = float(np.abs(r.to_numpy() - stored.loc[m.index, m.columns].to_numpy()).max())
    if d > TOL:
        raise SystemExit(f"{name}: cells do not reproduce the stored residuals (max diff {d})")


def simon(run: Path, props: Path, fig2: Path) -> dict:
    ds = mo.load_run(run)
    p = pd.read_csv(props, sep="\t", index_col=0)
    order = list(p.sort_values("gm_wm").index)
    tools = ds["meta"]["tool_order"]
    cells = pd.read_csv(run / "cells.tsv", sep="\t", dtype={"scanner": str})
    m = cells[cells.structure == STRUCTURE].pivot(index="tool", columns="scanner", values="y").loc[tools, order]
    residuals_match(m, ds["res"][ds["res"].structure == STRUCTURE].pivot(index="tool", columns="scanner",
                                                                         values="residual"), "SIMON")
    sh, inter, frac = decomposition(m)
    t = pd.read_csv(fig2, sep="\t")
    t = t[t.structure == STRUCTURE].iloc[0]
    if sorted(t.methods.split(",")) != sorted(tools) or int(t.n_sessions) != m.shape[1]:
        raise SystemExit("fig2 table row is not this run")
    check("SIMON interaction SD", inter, t.mxs_sd_pct)
    check("SIMON shared SD", sh, t.shared_sd_pct)
    check("SIMON shared fraction", frac, t.shared_share_of_variance)
    ticks = []
    for s in order:
        year, model, _ = ds["meta"]["scanner_tick"][s].splitlines()
        ticks.append(f"{year}\n{mc.SIMON_MODEL.get(model, model)}")
    return {"name": "SIMON", "sub": "1 person, 9 sessions", "m": m, "ticks": ticks, "frac": frac,
            "ci": (float(t.share_ci_lo), float(t.share_ci_hi)), "inter": inter, "shared_sd": sh}


def srpbs(fig_dir: Path) -> dict:
    cfg = json.loads((fig_dir / "config.json").read_text())
    run = Path(cfg["inputs"]["matrix_run"])
    ds = mo.load_run(run)
    sites, tools = cfg["site_order"], cfg["rows"]
    tool_set = cfg.get("tool_set", "c5")   # configs written before 2026-12-12 have no tool_set: c5
    cells = pd.read_csv(run / "cells.tsv", sep="\t", dtype={"scanner": str})
    c = cells[cells.structure == STRUCTURE]
    m = c.pivot(index="tool", columns="scanner", values="y").loc[[t for t in TOOLS if t in tools], sites]
    residuals_match(m, ds["res"][ds["res"].structure == STRUCTURE].pivot(index="tool", columns="scanner",
                                                                         values="residual"), "SRPBS")
    sh, inter, frac = decomposition(m)
    t = pd.read_csv(cfg["inputs"]["shared"], sep="\t")
    t = t[(t.dataset == "srpbs") & (t.tool_set == tool_set) & (t.structure == STRUCTURE)].iloc[0]
    check("SRPBS interaction SD", inter, t.interaction_sd)
    check("SRPBS shared SD", sh, t.shared_sd)
    check("SRPBS shared fraction", frac, t.shared_fraction)
    n = c.groupby("scanner")["n_scans"].min().loc[sites].astype(int)
    return {"name": "SRPBS", "sub": f"{int(n.max())} people, {len(sites)} sites", "tool_set": tool_set, "m": m, "ticks": [f"{s}\nn={n[s]}" for s in sites],
            "frac": frac, "ci": (float(t.frac_ci_lo), float(t.frac_ci_hi)), "inter": inter, "shared_sd": sh}


def onh(fig_dir: Path) -> dict:
    cfg = json.loads((fig_dir / "config.json").read_text())
    run = Path(cfg["inputs"]["run"])
    m, _ = mon.cell_matrix(run, cfg["estimator"])
    m = m.loc[[t for t in TOOLS if t in m.index]]
    sh, inter, frac = decomposition(m)
    t = pd.read_csv(run / "shared_fraction.tsv", sep="\t")
    t = t[(t.dataset == "onharmony") & (t.estimator == mon.ESTIMATOR_TSV[cfg["estimator"]])
          & (t.tool_set == "all6") & (t.structure == STRUCTURE)].iloc[0]
    check("ON-Harmony interaction SD", inter, t.interaction_sd)
    check("ON-Harmony shared SD", sh, t.shared_sd)
    check("ON-Harmony shared fraction", frac, t.shared_fraction)
    n = mon.people_per_scanner(run)
    ticks = [f"{mon.SCANNER_TICK[s].split()[0]}\n{s[:4]}" for s in mon.SCANNER_ORDER]
    return {"name": "ON-Harmony", "sub": "20 people, 8 scanners", "m": m, "ticks": ticks, "frac": frac,
            "ci": (float(t.frac_ci_lo), float(t.frac_ci_hi)), "inter": inter, "shared_sd": sh,
            "n": n.to_dict()}


def offsets(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    off = m.sub(m.mean(axis=1), axis=0)
    return off, off.mean(axis=0)


def draw(panels: list, path: Path) -> float:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK,
                         "axes.labelcolor": mx.INK})
    W, H = 6.0, 3.95
    left, gap, ph, title_h, tick_h, legend_h = 0.45, 0.12, 1.25, 0.24, 0.32, 0.32
    col_w = {"SIMON": 0.36, "SRPBS": 0.255, "ON-Harmony": 0.35}
    y_top = H - legend_h - title_h - ph
    y_bot = y_top - tick_h - title_h - ph
    lo = min(offsets(p["m"])[0].to_numpy().min() for p in panels)
    hi = max(offsets(p["m"])[0].to_numpy().max() for p in panels)
    ylim = (np.floor(lo) - 0.5, np.ceil(hi) + 0.5)
    a, b, c = panels
    xb = left
    xc = xb + b["m"].shape[1] * col_w["SRPBS"] + gap
    place = {"SIMON": (left, y_top), "SRPBS": (xb, y_bot), "ON-Harmony": (xc, y_bot)}
    if xc + c["m"].shape[1] * col_w["ON-Harmony"] > W:
        raise SystemExit("panels (b) and (c) do not fit 6.0 in")
    fig = plt.figure(figsize=(W, H))
    for k, p in zip("abc", panels):
        x0, y0 = place[p["name"]]
        nc = p["m"].shape[1]
        ax = fig.add_axes([x0 / W, y0 / H, nc * col_w[p["name"]] / W, ph / H])
        off, shared = offsets(p["m"])
        tools = list(off.index)
        ax.axhline(0, color=mx.GRID, lw=0.6, zorder=0)
        for j in range(nc):
            ax.hlines(shared.iloc[j], j - 0.38, j + 0.38, color="#000000", lw=2.2, zorder=2)
        for i, t in enumerate(tools):
            col, mk = STYLE[t]
            dx = (i - (len(tools) - 1) / 2) * (0.56 / max(len(tools) - 1, 1))
            ax.scatter(np.arange(nc) + dx, off.loc[t].to_numpy(), s=11, color=col, marker=mk, edgecolors="#333333",
                       linewidths=0.3, zorder=3)
        ax.set_xlim(-0.5, nc - 0.5)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(nc))
        ax.set_xticklabels(p["ticks"], fontsize=6)
        ax.tick_params(length=2, pad=1.5, labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if p["name"] == "ON-Harmony":
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("scanner offset (log %)", fontsize=6.5, labelpad=1)
        ax.set_title(f"({k}) {p['name']}, {p['sub']}, {len(tools)} tools", loc="left", fontsize=6.8, pad=3)
    # (d) shared fraction, right of (a)
    xd = left + a["m"].shape[1] * col_w["SIMON"] + 0.85
    wd = W - xd - 0.08
    hd = ph - 0.12
    axd = fig.add_axes([xd / W, (y_top + 0.12) / H, wd / W, hd / H])
    for i, p in enumerate(panels):
        yy = len(panels) - 1 - i
        axd.plot([100 * p["ci"][0], 100 * p["ci"][1]], [yy, yy], color="#000000", lw=1)
        axd.plot(100 * p["frac"], yy, "o", color="#000000", ms=3.5)
        axd.text(1, yy - 0.12, f"{100 * p['frac']:.0f}% ({100 * p['ci'][0]:.0f} to {100 * p['ci'][1]:.0f}%)\n"
                               f"interaction SD {p['inter']:.2f}%", va="top", ha="left", fontsize=6,
                 linespacing=1.1)
    axd.set_yticks(range(len(panels)))
    axd.set_yticklabels([p["name"] for p in panels][::-1], fontsize=6.3)
    axd.set_xlim(0, 100)
    axd.set_ylim(-0.95, len(panels) - 0.7)
    axd.set_xticks([0, 50, 100])
    axd.tick_params(labelsize=6, length=2, pad=1.5)
    axd.set_xlabel("shared fraction (%)", fontsize=6.3, labelpad=1)
    for sp in ("top", "right"):
        axd.spines[sp].set_visible(False)
    axd.set_title("(d) shared part, 95% interval", loc="left", fontsize=6.8, pad=3)
    present = [t for t in TOOLS if any(t in p["m"].index for p in panels)]
    handles = [Line2D([], [], ls="", marker=STYLE[t][1], color=STYLE[t][0], markeredgecolor="#333333",
                      markeredgewidth=0.3, ms=4, label=LABEL[t]) for t in present]
    handles.append(Line2D([], [], color="#000000", lw=2.2, label="shared offset (mean of the tools)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=6.2,
               frameon=False, handletextpad=0.5, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.1)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return H


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-run", "simon-props", "simon-fig2", "srpbs-fig", "onh-fig", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    panels = [simon(a.simon_run, a.simon_props, a.simon_fig2), srpbs(a.srpbs_fig), onh(a.onh_fig)]
    a.out.mkdir(parents=True)
    stem = a.out / "fig_rq4_shared_vs_specific"
    h = draw(panels, stem)
    rows = []
    for k, p in zip("abc", panels):
        off, shared = offsets(p["m"])
        for s, tick in zip(off.columns, p["ticks"]):
            rows.append({"panel": k, "dataset": p["name"], "scanner": s, "column_label": tick.replace("\n", " "),
                         "tool": "shared", "offset_logpct": shared[s]})
            rows += [{"panel": k, "dataset": p["name"], "scanner": s, "column_label": tick.replace("\n", " "),
                      "tool": LABEL[t], "offset_logpct": off.loc[t, s]} for t in off.index]
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False, float_format="%.4f")
    summ = [{"dataset": p["name"], "tools": list(p["m"].index), "tool_set": p.get("tool_set"), "scanners": list(p["m"].columns),
             "shared_fraction": p["frac"], "ci": list(p["ci"]), "interaction_sd": p["inter"],
             "shared_sd": p["shared_sd"]} for p in panels]
    (a.out / "config.json").write_text(json.dumps({"inputs": {k: str(x) for k, x in vars(a).items()},
                                                   "structure": STRUCTURE, "height_in": h, "width_in": 6.0,
                                                   "panels": summ, "command": sys.argv}, indent=1))
    for s in summ:
        print(f"{s['dataset']}: shared {100 * s['shared_fraction']:.1f}% ({100 * s['ci'][0]:.1f} to "
              f"{100 * s['ci'][1]:.1f}), interaction SD {s['interaction_sd']:.3f}, shared SD {s['shared_sd']:.3f}")
    print(f"figure 6.0 x {h:.2f} in")


if __name__ == "__main__":
    main()
