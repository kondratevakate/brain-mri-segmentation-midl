"""Scanner x segmenter matrix (Peters' item 6): which segmenters favour which scanners, which scanners are worse
for every segmenter. Draft on existing volumes; no new segmentation is run.

Per dataset and structure, y = 100 * ln(volume) (log percent) is reduced to one value per segmenter and scanner
(a "cell"). One person (SIMON): the cell is the session's volume. Several people (SRPBS and the generic `long`
input): the cell is the person-centred scanner mean, the definition of Table 2 (contrast_offset_multi.cmd_test,
column offset_sd_raw): y minus the person's mean over all scans of that segmenter, then the mean per scanner.
On the complete segmenter x scanner table of cells:
    session effect b[s]  = column mean - grand mean          (the change all segmenters share)
    residual r[t, s]     = y - row mean - column mean + grand mean   (two-way interaction residual)
The residual is the part of a scanner's deviation that is specific to one segmenter. Every row and every column
of r sums to zero, so "a scanner worse for every tool" shows in b and in how many tools share the sign of b,
not in r; the mean absolute residual of a scanner measures how much the tools disagree there.
With two segmenters (SRPBS) r[1, s] = -r[2, s] = half the difference of their scanner offsets.

Usage (all arguments required for the chosen dataset; outputs go to a new folder):
  python -I matrix.py run --dataset simon --simon-tsv <fig2_v2_per_session.tsv> --manifest <simon manifest.csv>
                          --out <new dir>
  python -I matrix.py run --dataset srpbs --srpbs-fastsurfer <contrast_volumes.tsv> --srpbs-fs8-dir <freesurfer dir>
                          --out <new dir>
  python -I matrix.py run --dataset long --long-tsv <tsv: tool, scanner, structure, ml[, person]> --label <name>
                          --out <new dir>
  python -I matrix.py combine --runs <run dir> [<run dir> ...] --out <new dir>

The SIMON loader reads the per-session volumes of analysis/fig2_segmenters_v2.py; the SRPBS loader calls
analysis/v23_rq4/rq4_confound_plots.load_srpbs (same cells: 10 sites, 85 person-site cells with both segmenters)
and adds the cortex with the same cell filter. SRPBS is credentialed: only site-level aggregates are written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v23_rq4"))
import rq4_confound_plots as rp  # noqa: E402

STRUCTURES = ["hippocampus", "amygdala", "thalamus", "cortex"]
TITLES = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus", "cortex": "Cortex"}
SIMON_TOOLS = rp.RQ4_METHODS
TOOL_LABEL = dict(rp.METHOD_LABEL)
INK, INK2, GRID = rp.INK, rp.INK2, rp.GRID
VMAX_CAP = 6.0
MODEL_SHORT = {"Prisma fit": "Prisma", "SonataVision": "Sonata", "TrioTim": "Trio", "Achieva dSt": "Ach. dS",
               "Achieva dStream": "Ach. dS", "Achieva": "Achieva", "Intera": "Intera", "T5": "T5"}     # colour scale cap (log %); every cell carries its value as text


# ----------------------------------------------------------------------------------------------- estimators
def person_centred_cells(d: pd.DataFrame) -> pd.DataFrame:
    """d: tool, scanner, structure, ml[, person]. Returns tool, scanner, structure, y, n_scans (aggregates only)."""
    d = d.copy()
    if (d["ml"] <= 0).any() or d["ml"].isna().any():
        raise ValueError("non-positive or missing volume")
    d["y"] = 100 * np.log(d["ml"].astype(float))
    if "person" in d.columns:
        d["y"] = d["y"] - d.groupby(["tool", "structure", "person"])["y"].transform("mean")
    elif d.duplicated(["tool", "scanner", "structure"]).any():
        raise ValueError("several rows per tool x scanner cell but no person column")
    return (d.groupby(["tool", "structure", "scanner"])["y"].agg(y="mean", n_scans="size").reset_index())


def interaction(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """m: tool x scanner matrix of y, complete. Returns residual matrix r, session effect b, tool effect a."""
    if m.isna().any().any():
        raise ValueError("interaction needs a complete tool x scanner table")
    if m.shape[0] < 2 or m.shape[1] < 2:
        raise ValueError("need at least two tools and two scanners")
    g = m.to_numpy().mean()
    a = m.mean(axis=1) - g
    b = m.mean(axis=0) - g
    r = m.sub(m.mean(axis=1), axis=0).sub(m.mean(axis=0), axis=1) + g
    return r, b, a


def summarise(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    r, b, a = interaction(m)
    centred = m.sub(m.mean(axis=1), axis=0)
    T, S = m.shape
    per_tool = pd.DataFrame({
        "sd_over_scanners": centred.std(axis=1, ddof=1),          # the tool's own spread over scanners
        "sd_residual": np.sqrt((r ** 2).sum(axis=1) / (S - 1)),   # its tool-specific part
        "max_abs_residual": r.abs().max(axis=1)})
    sign_b = np.sign(b)
    per_scanner = pd.DataFrame({
        "session_effect": b,
        "mean_abs_residual": r.abs().mean(axis=0),
        "n_tools_same_sign_as_shared": (np.sign(centred) == sign_b).sum(axis=0),
        "n_tools": T,
        "tool_min": centred.min(axis=0), "tool_max": centred.max(axis=0)})
    overall = {"interaction_sd": float(np.sqrt((r.to_numpy() ** 2).sum() / ((T - 1) * (S - 1)))),
               "session_effect_sd": float(b.std(ddof=1)), "tool_effect_sd": float(a.std(ddof=1)),
               "n_tools": T, "n_scanners": S}
    return per_tool, per_scanner, overall


# ----------------------------------------------------------------------------------------------- loaders
def load_simon(tsv: Path, manifest: Path) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(tsv, sep="\t")
    d = d[d["method"].isin(SIMON_TOOLS) & d["structure"].isin(STRUCTURES)].rename(columns={"method": "tool"})
    n = d.groupby("session")[["tool", "structure"]].apply(lambda g: len(g.drop_duplicates()))
    keep = sorted(n[n == len(SIMON_TOOLS) * len(STRUCTURES)].index)
    d = d[d["session"].isin(keep)]
    mf = pd.read_csv(manifest, encoding="utf-8-sig")
    mf = mf[mf["run"].astype(str) == "1"].copy()
    mf["session"] = "ses-" + mf["session_id"].astype(int).map("{:03d}".format)
    mf = mf.drop_duplicates("session").set_index("session")
    order = sorted(keep, key=lambda s: mf.at[s, "acquisition_date"])
    labels = {s: f"{str(mf.at[s, 'acquisition_date'])[:4]} {mf.at[s, 'manufacturer']} {mf.at[s, 'man_model_name']}"
                 f" ({mf.at[s, 'json_field_strength']:g} T)" for s in order}
    short = {s: "\n".join([str(mf.at[s, "acquisition_date"])[:4],
                           str(mf.at[s, "man_model_name"]).replace("_", " ")[:11],
                           f"{mf.at[s, 'json_field_strength']:g} T"]) for s in order}
    d = d.assign(scanner=d["session"])[["tool", "scanner", "structure", "ml"]]
    meta = {"scanner_order": order, "scanner_label": labels, "scanner_tick": short, "tool_order": list(SIMON_TOOLS),
            "title": f"SIMON, one person, {len(order)} sessions 2001-2018 (scanner change confounded with "
                     "17 years of aging)", "short": "SIMON",
            "cell": "session volume, one scan per session"}
    return d, meta


def _fs8_cortex(fs8_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(fs8_dir.glob("sub-*_ses-site*/stats/aseg.stats")):
        subj, site = p.parent.parent.name.split("_ses-site")
        if p.stat().st_size == 0:
            continue
        for line in p.read_text().splitlines():
            if line.startswith("# Measure Cortex,"):
                rows.append({"tool": "fs8", "person": "p" + subj.split("-")[1], "scanner": site, "structure": "cortex",
                             "ml": float(line.split(",")[3]) / 1000})
    return pd.DataFrame(rows)


def load_srpbs(fastsurfer_tsv: Path, fs8_dir: Path) -> tuple[pd.DataFrame, dict]:
    base = rp.load_srpbs(fastsurfer_tsv, fs8_dir)            # hippocampus, thalamus, amygdala, lateral ventricles
    base = base[base["structure"].isin(STRUCTURES)].rename(columns={"method": "tool", "site": "scanner"})
    cells = set(zip(base["person"], base["scanner"]))
    fs = pd.read_csv(fastsurfer_tsv, sep="\t")
    fs = fs[fs["group"].isin(rp.SRPBS_SITES)]
    ctx = pd.concat([pd.DataFrame({"tool": "fastsurfer", "person": fs["person"], "scanner": fs["group"],
                                   "structure": "cortex", "ml": fs["cortex_ml"]}), _fs8_cortex(fs8_dir)])
    ctx = ctx[[(p, s) in cells for p, s in zip(ctx["person"], ctx["scanner"])]]
    if ctx.duplicated(["tool", "person", "scanner"]).any() or len(ctx) != 2 * len(cells):
        raise ValueError(f"SRPBS cortex: {len(ctx)} rows for {len(cells)} cells x 2 segmenters")
    d = pd.concat([base[["tool", "person", "scanner", "structure", "ml"]], ctx], ignore_index=True)
    meta = {"scanner_order": list(rp.SRPBS_SITES), "scanner_label": {s: s for s in rp.SRPBS_SITES},
            "tool_order": ["fastsurfer", "fs8"],
            "title": f"SRPBS travelling subjects, 9 people, 10 sites, {len(cells)} person-site cells "
                     "(the 11 sites of Table 2 minus KUS, which has no FreeSurfer 8 run)",
            "short": "SRPBS", "cell": "person-centred site mean (Table 2 definition)",
            "n_person_site_cells": len(cells)}
    return d, meta


def load_long(tsv: Path, label: str) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(tsv, sep="\t")
    need = {"tool", "scanner", "structure", "ml"}
    if not need <= set(d.columns):
        raise ValueError(f"long table needs columns {sorted(need)}")
    d = d[d["structure"].isin(STRUCTURES)]
    scanners = sorted(d["scanner"].astype(str).unique())
    tools = sorted(d["tool"].unique())
    meta = {"scanner_order": scanners, "scanner_label": {s: s for s in scanners}, "tool_order": tools,
            "title": label, "short": label,
            "cell": "person-centred scanner mean" if "person" in d.columns else "one scan per cell"}
    return d.astype({"scanner": str}), meta


def pair_difference(res: pd.DataFrame, structure: str, tools: list, scanners: list) -> pd.Series:
    """Two tools: second minus first of the tool-centred scanner values (log %); mean over scanners is 0.
    Equals 2 x the second tool's interaction residual, which is why one row replaces the symmetric 2-row map."""
    if len(tools) != 2:
        raise ValueError("pair_difference needs exactly two tools")
    y = res[res.structure == structure].pivot(index="tool", columns="scanner", values="y_centred_on_tool")
    return (y.loc[tools[1], scanners] - y.loc[tools[0], scanners]).rename(f"{tools[1]} - {tools[0]}")


def tick_labels(meta: dict, scans: list) -> list:
    if "scanner_tick" not in meta:
        return [meta["scanner_label"][s] for s in scans]
    out = []
    for s in scans:
        year, model, field = meta["scanner_tick"][s].splitlines()
        out.append(" ".join([year, MODEL_SHORT.get(model, model[:7]), field]))   # one line, drawn rotated
    return out


# ----------------------------------------------------------------------------------------------- figure
def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bgr", [rp.BLUE, rp.GRAY, rp.RED])


def draw(datasets: list[dict], path: Path, vmax: float) -> None:
    """datasets: dicts with meta, res (long residual table), per_tool, per_scanner (long, with structure)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    widths = [1.35, 1, 1, 1]
    heights = []
    for ds in datasets:
        n_rows = 1 if len(ds["meta"]["tool_order"]) == 2 else len(ds["meta"]["tool_order"])
        heights += [0.9, 0.55 * n_rows + 0.25, 1.9]   # bars, heatmap, spacer for labels
    heights = heights[:-1]
    fig = plt.figure(figsize=(19, sum(heights) + 1.6 * len(datasets) + 0.6))
    gs = fig.add_gridspec(len(heights), 4, width_ratios=widths, height_ratios=heights, hspace=0.12, wspace=0.42)
    im = None
    for di, ds in enumerate(datasets):
        meta, res, pt, ps = ds["meta"], ds["res"], ds["per_tool"], ds["per_scanner"]
        tools, scans = meta["tool_order"], meta["scanner_order"]
        for sj, st in enumerate(STRUCTURES):
            axb = fig.add_subplot(gs[3 * di, sj])
            axh = fig.add_subplot(gs[3 * di + 1, sj], sharex=axb)
            m = res[res.structure == st].pivot(index="tool", columns="scanner", values="residual").loc[tools, scans]
            q = ps[ps.structure == st].set_index("scanner").loc[scans]
            b = q["session_effect"].to_numpy()
            x = np.arange(len(scans))
            axb.bar(x, b, color=[rp.RED if v > 0 else rp.BLUE for v in b], width=0.7)
            axb.vlines(x, q["tool_min"], q["tool_max"], color=INK2, lw=0.8)
            axb.axhline(0, color=INK2, lw=0.6)
            for xi, (v, k, n) in enumerate(zip(b, q["n_tools_same_sign_as_shared"], q["n_tools"])):
                axb.text(xi, (q["tool_max"].iloc[xi] if v >= 0 else q["tool_min"].iloc[xi]),
                         f"{k}/{n}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, color=INK2)
            lim = max(np.abs(q[["tool_min", "tool_max"]].to_numpy()).max() * 1.35, 1.0)
            axb.set_ylim(-lim, lim)
            axb.tick_params(axis="x", labelbottom=False, length=0)
            for sp in ("top", "right", "bottom"):
                axb.spines[sp].set_visible(False)
            if sj == 0:
                axb.set_ylabel("shared\n(log %)", fontsize=7.5)
            sdr = pt[pt.structure == st].set_index("tool").loc[tools]
            if len(tools) == 2:
                diff = pair_difference(res, st, tools, scans)
                axb.set_title(f"{TITLES[st]}" + chr(10) + f"SD over sites: {TOOL_LABEL.get(tools[0], tools[0])} "
                              f"{sdr['sd_over_scanners'].iloc[0]:.1f}%, {TOOL_LABEL.get(tools[1], tools[1])} "
                              f"{sdr['sd_over_scanners'].iloc[1]:.1f}%", loc="left", fontsize=9)
                v = diff.to_numpy()[None, :]
                im = axh.imshow(v, cmap=_cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
                for j in range(v.shape[1]):
                    axh.text(j, 0, f"{v[0, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                             color="#ffffff" if abs(v[0, j]) > 0.6 * vmax else INK)
                axh.text(len(scans) - 0.35, 0, f"SD {diff.std(ddof=1):.1f}", ha="left", va="center", fontsize=6.5)
                axh.set_yticks([0])
                axh.set_yticklabels([f"{TOOL_LABEL.get(tools[1], tools[1])} minus" + chr(10) +
                                     f"{TOOL_LABEL.get(tools[0], tools[0])}, centred"] if sj == 0 else [])
                axh.set_xticks(x)
                axh.set_xticklabels(tick_labels(meta, scans), fontsize=6.4)
                axh.set_xlim(-0.5, len(scans) - 0.5)
                for sp in axh.spines.values():
                    sp.set_visible(False)
                continue
            axb.set_title(f"{TITLES[st]}  (interaction SD {ds['overall'][st]['interaction_sd']:.2f}%)",
                          loc="left", fontsize=9.5)
            v = m.to_numpy()
            im = axh.imshow(v, cmap=_cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
            for i in range(v.shape[0]):
                for j in range(v.shape[1]):
                    axh.text(j, i, f"{v[i, j]:+.1f}", ha="center", va="center", fontsize=6.3,
                             color="#ffffff" if abs(v[i, j]) > 0.6 * vmax else INK)
            for i, t in enumerate(tools):
                axh.text(len(scans) - 0.35, i, f"{sdr['sd_over_scanners'].iloc[i]:.1f} | {sdr['sd_residual'].iloc[i]:.1f}",
                         ha="left", va="center", fontsize=6.3, color=INK)
            axh.text(len(scans) - 0.35, -0.75, "SD | res.", ha="left", va="center", fontsize=6.3, color=INK2)
            for j in range(len(scans)):
                axh.text(j, len(tools) - 0.35, f"{q['mean_abs_residual'].iloc[j]:.1f}", ha="center", va="top",
                         fontsize=6.3, color=INK)
            axh.text(-0.6, len(tools) - 0.35, "mean |res.|", ha="right", va="top", fontsize=6.3, color=INK2)
            axh.set_yticks(range(len(tools)))
            axh.set_yticklabels([TOOL_LABEL.get(t, t) for t in tools] if sj == 0 else [])
            axh.set_xticks(x)
            rot = 90 if "scanner_tick" in meta else 0
            axh.set_xticklabels(tick_labels(meta, scans), fontsize=6.4, rotation=rot)
            axh.tick_params(axis="x", pad=12)
            axh.set_xlim(-0.5, len(scans) - 0.5)
            for sp in axh.spines.values():
                sp.set_visible(False)
        fig.axes[-8].annotate(meta["title"], xy=(0, 1.62 if len(tools) == 2 else 1.32), xycoords="axes fraction", fontsize=10.5,
                              fontweight="bold", ha="left")
    cb = fig.colorbar(im, ax=fig.axes, shrink=0.35, pad=0.04, extend="both")
    cb.set_label("segmenter-specific residual; two-tool rows: difference between tools, centred (log %)")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- commands
def compute(d: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    cells = person_centred_cells(d)
    res_rows, pt_rows, ps_rows, overall = [], [], [], {}
    for st in STRUCTURES:
        c = cells[cells.structure == st]
        if c.empty:
            raise ValueError(f"no cells for {st}")
        m = c.pivot(index="tool", columns="scanner", values="y").loc[meta["tool_order"], meta["scanner_order"]]
        r, b, _ = interaction(m)
        per_tool, per_scanner, ov = summarise(m)
        overall[st] = ov
        centred = m.sub(m.mean(axis=1), axis=0)
        for t in m.index:
            for s in m.columns:
                res_rows.append({"structure": st, "tool": t, "scanner": s, "y_centred_on_tool": centred.at[t, s],
                                 "session_effect": b[s], "residual": r.at[t, s]})
        pt_rows.append(per_tool.reset_index(names="tool").assign(structure=st))
        ps_rows.append(per_scanner.reset_index(names="scanner").assign(structure=st))
    return (pd.DataFrame(res_rows), pd.concat(pt_rows, ignore_index=True), pd.concat(ps_rows, ignore_index=True),
            overall, cells)


def anchor_two_way(d: pd.DataFrame, res: pd.DataFrame) -> float:
    """Max difference between the closed-form residual and rq4_confound_plots.two_way on the same cells."""
    cells = person_centred_cells(d)
    worst = 0.0
    for st in STRUCTURES:
        c = cells[cells.structure == st].reset_index(drop=True)
        _, _, rr, _ = rp.two_way(c, "tool", "scanner", "y")
        mine = res[res.structure == st].set_index(["tool", "scanner"])["residual"]
        worst = max(worst, float(np.abs(rr.to_numpy() - mine.loc[list(zip(c.tool, c.scanner))].to_numpy()).max()))
    return worst


def cmd_run(a) -> None:
    if a.dataset == "simon":
        d, meta = load_simon(a.simon_tsv, a.manifest)
    elif a.dataset == "srpbs":
        d, meta = load_srpbs(a.srpbs_fastsurfer, a.srpbs_fs8_dir)
    else:
        d, meta = load_long(a.long_tsv, a.label)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    res, pt, ps, overall, cells = compute(d, meta)
    dev = anchor_two_way(d, res)
    if dev > 1e-6:
        raise SystemExit(f"anchor: closed-form residual differs from rq4_confound_plots.two_way by {dev}")
    a.out.mkdir(parents=True)
    cells.to_csv(a.out / "cells.tsv", sep="\t", index=False, float_format="%.4f")
    res.to_csv(a.out / "residuals.tsv", sep="\t", index=False, float_format="%.4f")
    pt.to_csv(a.out / "per_tool.tsv", sep="\t", index=False, float_format="%.4f")
    ps.to_csv(a.out / "per_scanner.tsv", sep="\t", index=False, float_format="%.4f")
    summary = {"meta": meta, "overall": overall, "anchor_two_way_max_diff": dev,
               "inputs": {k: str(v) for k, v in vars(a).items() if k != "func"}, "command": sys.argv}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    vmax = min(VMAX_CAP, float(np.ceil(res["residual"].abs().max())))
    draw([{"meta": meta, "res": res, "per_tool": pt, "per_scanner": ps, "overall": overall}],
         a.out / f"matrix_{meta['short'].lower()}.png", vmax)
    print(json.dumps(overall, indent=1))


def cmd_combine(a) -> None:
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    sets = []
    for r in a.runs:
        s = json.loads((r / "summary.json").read_text())
        sets.append({"meta": s["meta"], "overall": s["overall"],
                     "res": pd.read_csv(r / "residuals.tsv", sep="\t", dtype={"scanner": str}),
                     "per_tool": pd.read_csv(r / "per_tool.tsv", sep="\t"),
                     "per_scanner": pd.read_csv(r / "per_scanner.tsv", sep="\t", dtype={"scanner": str})})
    a.out.mkdir(parents=True)
    vmax = min(VMAX_CAP, float(np.ceil(max(s["res"]["residual"].abs().max() for s in sets))))
    draw(sets, a.out / "matrix_combined.png", vmax)
    (a.out / "combine_config.json").write_text(json.dumps({"runs": [str(r) for r in a.runs], "vmax": vmax,
                                                           "command": sys.argv}, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True, choices=["simon", "srpbs", "long"])
    for k in ("simon-tsv", "manifest", "srpbs-fastsurfer", "srpbs-fs8-dir", "long-tsv"):
        r.add_argument(f"--{k}", type=Path)
    r.add_argument("--label")
    r.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("combine")
    c.add_argument("--runs", required=True, nargs="+", type=Path)
    c.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        need = {"simon": ["simon_tsv", "manifest"], "srpbs": ["srpbs_fastsurfer", "srpbs_fs8_dir"],
                "long": ["long_tsv", "label"]}[a.dataset]
        missing = [k for k in need if getattr(a, k) is None]
        if missing:
            ap.error(f"--dataset {a.dataset} needs " + ", ".join("--" + k.replace("_", "-") for k in missing))
        cmd_run(a)
    else:
        cmd_combine(a)


if __name__ == "__main__":
    main()
