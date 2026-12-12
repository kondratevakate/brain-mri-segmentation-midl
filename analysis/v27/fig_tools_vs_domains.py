"""Tools versus domains (sites / scanners / sessions) on the three RQ4 datasets: per-tool site effect of the
hippocampus, before the interaction split (fig_matrix_segmenter_site_combined draws the interaction residuals).

Cell value (log %, ~ % of the tool's mean):  e[t, s] = c[t, s] - mean_s' c[t, s']
  c[t, s] is the cell of matrix.py: 100 * ln(volume); several people: y minus the person's mean over all of that
  tool's scans, then the mean per site (matrix.person_centred_cells). ON-Harmony: the additive person + scanner
  fit offset (matrix_onh_segmenter_scanner.cell_matrix, estimator 'additive', the main-text cell).
  e is c centred on the tool's own mean over the domains it has, so every drawn row sums to zero.

Inputs (all required, no defaults):
  --simon-run      p1_matrix_asym .../matrix_simon_v2 (cells.tsv: 9 tools x 9 sessions, one person)
  --simon-props    properties_simon.tsv (session order by cortex to white matter ratio, as in the matrix figures)
  --srpbs-cells    matrix_input_c5_common_cells.tsv (85 person-site cells, 5 tools; RQ4 cell set)
  --srpbs-samseg   volumes_long_samseg.tsv (SAMSEG rows; restricted to the same 85 cells)
  --srpbs-synthseg synthseg_volumes.csv of the SynthSeg rerun v2 (recipe left + right hippocampus, the
                   rq4_srpbs.segextra_measures synthseg recipe; restricted to the same 85 cells)
  --srpbs-order    config.json of matrix_srpbs_segmenter_site (site order)
  --onh-run        rq4_onharmony_segmenters .../analysis_v1
  --out-fig        new figure stem (no suffix) ; --out-dir  new folder for the aggregate CSV and config
A tool's cell at a site is drawn only if the tool has every person of the 85-cell set at that site; otherwise it is
a hatched n/a cell (never imputed), and that site is left out of the tool's mean. SRPBS is credentialed: only
site-level aggregates (means, people per site) are written.

    python -I fig_tools_vs_domains.py --simon-run D --simon-props T --srpbs-cells T --srpbs-samseg T
        --srpbs-synthseg C --srpbs-order J --onh-run D --out-fig STEM --out-dir NEW_DIR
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
sys.path.insert(0, str(HERE.parents[0] / "v24_p1"))
sys.path.insert(0, str(HERE.parents[0] / "v24_rq4_onh"))
import matrix as mx  # noqa: E402
import matrix_onh_segmenter_scanner as mon  # noqa: E402

STRUCTURE = "hippocampus"
ROWS = list(mx.SIMON_TOOLS)
ROW_LABEL = {**mx.TOOL_LABEL, "brainchop_mindmap": "mindmap", "brainchop_mindsnap": "mindsnap"}
SIMON_MODEL = {"TrioTim": "Trio", "SonataVisio": "Sonata", "Prisma fit": "Prisma", "Achieva dSt": "Ach. dS"}
ROW_H = 0.18


def centre(m: pd.DataFrame) -> pd.DataFrame:
    """Tool x domain cells -> each row minus its mean over its non-missing cells."""
    return m.sub(m.mean(axis=1, skipna=True), axis=0)


def simon_panel(run: Path, props: Path) -> dict:
    c = pd.read_csv(run / "cells.tsv", sep="\t", dtype={"scanner": str})
    p = pd.read_csv(props, sep="\t", index_col=0)
    order = list(p.sort_values("gm_wm").index)
    m = c[c.structure == STRUCTURE].pivot(index="tool", columns="scanner", values="y").loc[:, order]
    if m.isna().any().any() or sorted(m.index) != sorted(ROWS):
        raise SystemExit("SIMON: expected a complete 9 tools x 9 sessions table")
    meta = json.loads((run / "summary.json").read_text())["meta"]
    ticks = []
    for s in order:
        year, model, field = meta["scanner_tick"][s].splitlines()
        ticks.append(f"{year}\n{SIMON_MODEL.get(model, model)}\n{field}")
    return {"e": centre(m), "ticks": ticks, "label": "a", "name": "SIMON", "n_people": {s: 1 for s in order},
            "title": f"SIMON: 1 person, {m.shape[1]} sessions (2001 to 2018), {m.shape[0]} tools",
            "missing_row_text": {}}


def srpbs_panel(cells: Path, samseg: Path, synthseg: Path, order_cfg: Path) -> dict:
    base = pd.read_csv(cells, sep="\t")
    base = base[base.structure == STRUCTURE]
    keep = set(zip(base.person, base.scanner))
    sites = json.loads(order_cfg.read_text())["site_order"]
    s = pd.read_csv(samseg, sep="\t")
    s = s[(s.tool == "samseg") & (s.structure == STRUCTURE)]
    y = pd.read_csv(synthseg)
    pid = "p" + y.case.str.extract(r"sub-(\d+)_ses-site(\w+)")[0]
    site = y.case.str.extract(r"sub-(\d+)_ses-site(\w+)")[1]
    y = pd.DataFrame({"tool": "synthseg", "person": pid, "scanner": site, "structure": STRUCTURE,
                      "ml": y["left hippocampus"] + y["right hippocampus"]})
    d = pd.concat([base, s, y], ignore_index=True)
    d = d[[(p, q) in keep for p, q in zip(d.person, d.scanner)]]
    if d.duplicated(["tool", "person", "scanner"]).any():
        raise SystemExit("SRPBS: duplicate person-site rows")
    full = base.groupby("scanner").person.apply(set)
    have = d.groupby(["tool", "scanner"]).person.apply(set)
    ok = {(t, q) for (t, q), ps in have.items() if ps == full[q]}
    d = d[[(t, q) in ok for t, q in zip(d.tool, d.scanner)]]       # incomplete tool x site cells -> n/a
    c = mx.person_centred_cells(d[["tool", "person", "scanner", "structure", "ml"]])
    m = c.pivot(index="tool", columns="scanner", values="y").reindex(columns=sites)
    n = full.apply(len).loc[sites]
    tools = list(m.index)
    return {"e": centre(m), "ticks": [f"{q}\nn={n[q]}" for q in sites], "label": "b", "name": "SRPBS",
            "n_people": n.to_dict(),
            "title": f"SRPBS: 9 people, {len(sites)} sites, {len(tools)} tools", "n_cells": len(keep),
            "missing_row_text": {"fs74_cross": "n/a (not in the RQ4 SRPBS tool set)",
                                 "fs74_long": "n/a (not in the RQ4 SRPBS tool set)"}}


def onh_panel(run: Path) -> dict:
    m, dev = mon.cell_matrix(run, "additive")
    if dev > 1e-3:
        raise SystemExit(f"ON-Harmony cells differ from the recomputation by {dev}")
    n = mon.people_per_scanner(run)
    ticks = [f"{mon.SCANNER_TICK[s].split()[0]}\n{s[:4]}\nn={n[s]}" for s in mon.SCANNER_ORDER]
    return {"e": centre(m), "ticks": ticks, "label": "c", "name": "ON-Harmony", "n_people": n.to_dict(),
            "title": f"ON-Harmony: 20 people, {m.shape[1]} scanners, {m.shape[0]} tools",
            "missing_row_text": {t: "n/a (not run on ON-Harmony)" for t in ROWS if t not in m.index}}


def draw(panels: list, stem: Path, vmax: float) -> float:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "text.color": mx.INK,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "hatch.color": "#b0b0b0",
                         "hatch.linewidth": 0.5})
    width, left, gap = 6.0, 0.62, 0.12
    cell_w = {"a": 0.42, "b": 0.235, "c": 0.335}
    hm = len(ROWS) * ROW_H
    title_h, ticks_a, ticks_bc, mid = 0.22, 0.42, 0.42, 0.1
    height = title_h + hm + ticks_a + mid + title_h + hm + ticks_bc
    y_a = height - title_h - hm
    y_bc = y_a - ticks_a - mid - title_h - hm
    a, b, c = panels
    pos = {"a": (left, y_a), "b": (left, y_bc), "c": (left + b["e"].shape[1] * cell_w["b"] + gap, y_bc)}
    if pos["c"][0] + c["e"].shape[1] * cell_w["c"] > width - 0.02:
        raise SystemExit("panels (b) and (c) do not fit 6.0 in")
    fig = plt.figure(figsize=(width, height))
    cmap = mx._cmap()
    im = None
    for p in panels:
        x, y = pos[p["label"]]
        e = p["e"].reindex(ROWS)
        nc = e.shape[1]
        ax = fig.add_axes([x / width, y / height, nc * cell_w[p["label"]] / width, hm / height])
        arr = e.to_numpy(float)
        im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        for i, t in enumerate(ROWS):
            if np.isnan(arr[i]).all():
                ax.add_patch(plt.Rectangle((-0.5, i - 0.5), nc, 1, facecolor="white", edgecolor="#b0b0b0",
                                           hatch="////", linewidth=0.4))
                ax.text((nc - 1) / 2, i, p["missing_row_text"].get(t, "n/a"), ha="center", va="center",
                        fontsize=5.6, color=mx.INK2, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
                continue
            for j in range(nc):
                v = arr[i, j]
                if np.isnan(v):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor="#b0b0b0",
                                               hatch="////", linewidth=0.4))
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.4, color=mx.INK2,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
                    continue
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=5.6,
                        color="#ffffff" if abs(v) > 0.6 * vmax else mx.INK)
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([ROW_LABEL.get(t, t) for t in ROWS] if p["label"] in "ab" else [], fontsize=6.4)
        ax.set_xticks(range(nc))
        ax.set_xticklabels(p["ticks"], fontsize=5.6)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"({p['label']}) {p['title']}", loc="left", fontsize=6.6, pad=3)
    xc = left + a["e"].shape[1] * cell_w["a"] + 0.3
    cax = fig.add_axes([xc / width, y_a / height, 0.09 / width, hm / height])
    cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label("hippocampal volume at this domain\nminus the tool's own mean over\ndomains (log %, ~%)\n"
                 "red: higher, blue: lower", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    return height


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-run", "simon-props", "srpbs-cells", "srpbs-samseg", "srpbs-synthseg", "srpbs-order",
              "onh-run", "out-fig", "out-dir"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out_dir.exists():
        raise SystemExit(f"{a.out_dir} exists; results go to a new folder")
    for suf in (".png", ".pdf"):
        if a.out_fig.with_suffix(suf).exists():
            raise SystemExit(f"{a.out_fig.with_suffix(suf)} exists; not overwritten")
    panels = [simon_panel(a.simon_run, a.simon_props),
              srpbs_panel(a.srpbs_cells, a.srpbs_samseg, a.srpbs_synthseg, a.srpbs_order),
              onh_panel(a.onh_run)]
    vmax = float(np.ceil(max(np.nanmax(np.abs(p["e"].to_numpy(float))) for p in panels)))
    a.out_dir.mkdir(parents=True)
    h = draw(panels, a.out_fig, vmax)
    rows = []
    for p in panels:
        e = p["e"].reindex(ROWS)
        for t in ROWS:
            for s in e.columns:
                v = e.loc[t, s]
                rows.append({"panel": p["label"], "dataset": p["name"], "tool": ROW_LABEL.get(t, t), "domain": s,
                             "people_at_domain": p["n_people"][s],
                             "site_effect_logpct": v, "status": "value" if np.isfinite(v) else "n/a"})
    pd.DataFrame(rows).to_csv(a.out_dir / "tools_vs_domains_hippocampus.csv", index=False, float_format="%.4f")
    (a.out_dir / "config.json").write_text(json.dumps({
        "inputs": {k: str(x) for k, x in vars(a).items()}, "structure": STRUCTURE, "vmax_logpct": vmax,
        "height_in": h, "width_in": 6.0,
        "panels": [{"label": p["label"], "name": p["name"], "title": p["title"], "n_person_site_cells": p.get("n_cells"),
                    "tools": [t for t in ROWS if t in p["e"].index], "domains": list(p["e"].columns)} for p in panels],
        "command": sys.argv}, indent=1))
    for p in panels:
        print(p["label"], p["title"], "| tools:", [t for t in ROWS if t in p["e"].index],
              "| n/a cells:", int(p["e"].isna().sum().sum()))
    print(f"vmax {vmax}; figure 6.0 x {h:.2f} in")


if __name__ == "__main__":
    main()
