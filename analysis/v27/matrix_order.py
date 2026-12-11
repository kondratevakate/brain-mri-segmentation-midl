"""Scanner x segmenter matrix ordered by a measured scanner property, and the test whether the segmenter-specific
residual relates to it (K216). Reads existing matrix runs (analysis/v24_p1/matrix.py run outputs); no new segmentation.

Property per scanner (one value per scanner; aggregates only, SRPBS images are never opened here):
  gm_wm   cortex / white matter median intensity ratio of the FastSurfer-labelled conformed image
          (analysis/simon_contrast_offset.py, contrast_offset_multi.py), mean over the scans of the scanner;
          lower = stronger gray/white contrast.
  SIMON: one scan per session, contrast.tsv key "<session>_run-1" or "<session>".
  SRPBS: contrast_volumes.tsv, mean over the scans of the people in the matrix at that site.
Also tested where documented: SIMON acquisition year and field strength (manifest), SRPBS receive-coil channels
(sessions.tsv of the dataset).

Test (descriptive, post hoc, not corrected for multiple testing): per dataset, structure and segmenter, Spearman rho
across scanners between the property and (a) the signed residual, (b) the absolute residual; plus the shared effect
and the mean absolute residual over segmenters. n = number of scanners (SIMON 9, SRPBS 10; with two segmenters the
SRPBS residuals are symmetric, so one row is tested).

    python -I matrix_order.py --simon-run DIR --srpbs-run DIR --simon-contrast contrast.tsv
        --srpbs-contrast contrast_volumes.tsv --simon-manifest manifest.csv --srpbs-sessions DIR_WITH_sub-*_sessions.tsv
        --out NEW_DIR [--structures hippocampus amygdala thalamus cortex]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v24_p1"))
import matrix as mx  # noqa: E402


def load_run(r: Path) -> dict:
    s = json.loads((r / "summary.json").read_text())
    return {"meta": s["meta"], "overall": s["overall"],
            "res": pd.read_csv(r / "residuals.tsv", sep="\t", dtype={"scanner": str}),
            "per_tool": pd.read_csv(r / "per_tool.tsv", sep="\t"),
            "per_scanner": pd.read_csv(r / "per_scanner.tsv", sep="\t", dtype={"scanner": str})}


def simon_props(contrast: Path, manifest: Path, scanners: list) -> pd.DataFrame:
    c = pd.read_csv(contrast, sep="\t")
    c["session"] = c["key"].str.slice(0, 7)
    c = c[c["key"].isin([f"{s}_run-1" for s in scanners] + scanners)].drop_duplicates("session").set_index("session")
    mf = pd.read_csv(manifest, encoding="utf-8-sig")
    mf = mf[mf["run"].astype(str) == "1"].copy()
    mf["session"] = "ses-" + mf["session_id"].astype(int).map("{:03d}".format)
    mf = mf.drop_duplicates("session").set_index("session")
    out = pd.DataFrame({"gm_wm": c.loc[scanners, "gm_wm"].astype(float),
                        "year": [int(str(mf.at[s, "acquisition_date"])[:4]) for s in scanners],
                        "field_t": [float(mf.at[s, "json_field_strength"]) for s in scanners]}, index=scanners)
    if out.isna().any().any():
        raise ValueError("SIMON property missing")
    return out


def srpbs_props(contrast: Path, sessions_dir: Path, scanners: list) -> pd.DataFrame:
    c = pd.read_csv(contrast, sep="\t")
    c = c[c["group"].isin(scanners)]
    g = c.groupby("group")["gm_wm"].agg(["mean", "count"]).loc[scanners]
    coil = {}
    for f in sorted(sessions_dir.glob("sub-*/sub-*_sessions.tsv")):
        t = pd.read_csv(f, sep="\t")
        for site, ch in zip(t["site"], t["coil"]):
            coil.setdefault(site, set()).add(int(ch))
    if any(len(coil.get(s, ())) != 1 for s in scanners):
        raise ValueError(f"SRPBS coil channels not unique per site: {coil}")
    return pd.DataFrame({"gm_wm": g["mean"], "n_scans": g["count"], "coil_ch": [coil[s].pop() for s in scanners]},
                        index=scanners)


def tests(ds: dict, props: pd.DataFrame, structures: list) -> pd.DataFrame:
    rows = []
    res, ps = ds["res"], ds["per_scanner"]
    tools = ds["meta"]["tool_order"][:1] if len(ds["meta"]["tool_order"]) == 2 else ds["meta"]["tool_order"]
    for prop in [c for c in props.columns if c != "n_scans"]:
        x = props[prop]
        if x.nunique() < 3:
            continue
        for st in structures:
            q = ps[ps.structure == st].set_index("scanner").loc[x.index]
            for name, y in (("shared", q["session_effect"]), ("mean_abs_residual", q["mean_abs_residual"])):
                r, p = stats.spearmanr(x, y)
                rows.append({"property": prop, "structure": st, "tool": "all", "quantity": name, "rho": r, "p": p,
                             "n": len(x)})
            for t in tools:
                rr = res[(res.structure == st) & (res.tool == t)].set_index("scanner").loc[x.index, "residual"]
                for name, y in (("residual", rr), ("abs_residual", rr.abs())):
                    r, p = stats.spearmanr(x, y)
                    rows.append({"property": prop, "structure": st, "tool": t, "quantity": name, "rho": r, "p": p,
                                 "n": len(x)})
    return pd.DataFrame(rows)


def draw_compact(datasets: list[dict], structures: list, path: Path, vmax: float) -> None:
    """Main-text version: chosen structures only (columns), datasets as row blocks, scanners ordered by gm_wm,
    the ratio printed under each scanner. Same quantities as matrix.draw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rp = mx.rp
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK})
    heights = []
    for ds in datasets:
        n_rows = 1 if len(ds["meta"]["tool_order"]) == 2 else len(ds["meta"]["tool_order"])
        heights += [0.55, 0.30 * n_rows + 0.15, 0.95]
    heights = heights[:-1]
    fig = plt.figure(figsize=(10.5, sum(heights) + 0.9))
    gs = fig.add_gridspec(len(heights), len(structures), height_ratios=heights, hspace=0.10, wspace=0.12)
    im = None
    for di, ds in enumerate(datasets):
        meta, res, pt, ps = ds["meta"], ds["res"], ds["per_tool"], ds["per_scanner"]
        tools, scans = meta["tool_order"], meta["scanner_order"]
        def tick(t, s):
            w = t.split(" ")
            parts = [w[0], " ".join(w[1:-2]), " ".join(w[-2:])] if "scanner_tick" in meta else [t]
            return chr(10).join(parts + [f"{meta['gm_wm'][s]:.2f}"])
        ticks = [tick(t, s) for t, s in zip(mx.tick_labels(meta, scans), scans)]
        x = np.arange(len(scans))
        for sj, st in enumerate(structures):
            axb = fig.add_subplot(gs[3 * di, sj])
            axh = fig.add_subplot(gs[3 * di + 1, sj], sharex=axb)
            q = ps[ps.structure == st].set_index("scanner").loc[scans]
            b = q["session_effect"].to_numpy()
            axb.bar(x, b, color=[rp.RED if v > 0 else rp.BLUE for v in b], width=0.7)
            axb.vlines(x, q["tool_min"], q["tool_max"], color=mx.INK2, lw=0.8)
            axb.axhline(0, color=mx.INK2, lw=0.6)
            lim = max(np.abs(q[["tool_min", "tool_max"]].to_numpy()).max() * 1.15, 1.0)
            axb.set_ylim(-lim, lim)
            axb.tick_params(axis="x", labelbottom=False, length=0)
            axb.tick_params(axis="y", labelsize=6.5)
            for sp in ("top", "right", "bottom"):
                axb.spines[sp].set_visible(False)
            if sj == 0:
                axb.set_ylabel("shared" + chr(10) + "(log %)", fontsize=7)
            sdr = pt[pt.structure == st].set_index("tool").loc[tools]
            if len(tools) == 2:
                v = mx.pair_difference(res, st, tools, scans).to_numpy()[None, :]
                axb.set_title(f"{meta['short']}, {mx.TITLES[st].lower()}" + chr(10) + "SD over sites: FastSurfer "
                              f"{sdr['sd_over_scanners'].iloc[0]:.1f}%, FS 8 {sdr['sd_over_scanners'].iloc[1]:.1f}%",
                              loc="left", fontsize=8.5)
                ylab = [f"{mx.TOOL_LABEL.get(tools[1], tools[1])} minus {mx.TOOL_LABEL.get(tools[0], tools[0])}"]
            else:
                v = res[res.structure == st].pivot(index="tool", columns="scanner",
                                                   values="residual").loc[tools, scans].to_numpy()
                axb.set_title(f"{meta['short']}, {mx.TITLES[st].lower()} (interaction SD "
                              f"{ds['overall'][st]['interaction_sd']:.2f}%)", loc="left", fontsize=8.5)
                ylab = [mx.TOOL_LABEL.get(t, t) for t in tools]
            im = axh.imshow(v, cmap=mx._cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
            for i in range(v.shape[0]):
                for j in range(v.shape[1]):
                    axh.text(j, i, f"{v[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                             color="#ffffff" if abs(v[i, j]) > 0.6 * vmax else mx.INK)
            axh.set_yticks(range(v.shape[0]))
            axh.set_yticklabels(ylab if sj == 0 else [], fontsize=7)
            axh.tick_params(axis="y", length=0)
            axh.set_xticks(x)
            axh.set_xticklabels(ticks, fontsize=5.8)
            axh.tick_params(axis="x", length=0)
            axh.set_xlim(-0.5, len(scans) - 0.5)
            for sp in axh.spines.values():
                sp.set_visible(False)
    cb = fig.colorbar(im, ax=fig.axes, shrink=0.45, pad=0.015, extend="both", aspect=30)
    cb.set_label("segmenter-specific residual (log %)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(path, dpi=250, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def draw_side(datasets: list[dict], structure: str, path: Path, vmax: float, bars: bool = True) -> None:
    """Main-text version, one structure: datasets side by side (left SIMON, 9 segmenter rows; right SRPBS, one
    difference row), scanners ordered by gm_wm with the ratio printed under each scanner."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rp = mx.rp
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK})
    fig = plt.figure(figsize=(8.6, 3.05 if bars else 2.45))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.92], wspace=0.30)
    im = None
    for di, ds in enumerate(datasets):
        meta, res, pt, ps = ds["meta"], ds["res"], ds["per_tool"], ds["per_scanner"]
        tools, scans = meta["tool_order"], meta["scanner_order"]
        two = len(tools) == 2
        n_rows = 1 if two else len(tools)
        inner = outer[di].subgridspec(3, 1, height_ratios=[0.75 if bars else 0.12, 0.24 * n_rows,
                                                            (9 - n_rows) * 0.24 + 0.01],
                                      hspace=0.06)
        def tick(t, s):
            w = t.split(" ")
            parts = [w[0], " ".join(w[1:-2]), " ".join(w[-2:])] if "scanner_tick" in meta else [t]
            return chr(10).join(parts + [f"{meta['gm_wm'][s]:.2f}"])
        ticks = [tick(t, s) for t, s in zip(mx.tick_labels(meta, scans), scans)]
        x = np.arange(len(scans))
        axb = fig.add_subplot(inner[0])
        axh = fig.add_subplot(inner[1], sharex=axb)
        q = ps[ps.structure == structure].set_index("scanner").loc[scans]
        b = q["session_effect"].to_numpy()
        if not bars:
            for sp in axb.spines.values():
                sp.set_visible(False)
            axb.set_yticks([])
            axb.set_facecolor("none")
            b = np.zeros_like(b)
        axb.bar(x, b, color=[rp.RED if v > 0 else rp.BLUE for v in b], width=0.7)
        if bars:
            axb.vlines(x, q["tool_min"], q["tool_max"], color=mx.INK2, lw=0.8)
        if bars:
            axb.axhline(0, color=mx.INK2, lw=0.6)
        lim = max(np.abs(q[["tool_min", "tool_max"]].to_numpy()).max() * 1.1, 1.0)
        axb.set_ylim(-lim, lim)
        axb.tick_params(axis="x", labelbottom=False, length=0)
        axb.tick_params(axis="y", labelsize=6.5)
        for sp in ("top", "right", "bottom"):
            axb.spines[sp].set_visible(False)
        if di == 0 and bars:
            axb.set_ylabel("shared (log %)", fontsize=6.5)
        sdr = pt[pt.structure == structure].set_index("tool").loc[tools]
        if two:
            v = mx.pair_difference(res, structure, tools, scans).to_numpy()[None, :]
            axb.set_title(f"{meta['short']}, {mx.TITLES[structure].lower()}, 10 sites", loc="left", fontsize=7.5)
            sd_note = (f"SD over sites: FastSurfer {sdr['sd_over_scanners'].iloc[0]:.1f}%, "
                       f"FreeSurfer 8 {sdr['sd_over_scanners'].iloc[1]:.1f}%")
            ylab = ["FS 8 minus" + chr(10) + "FastSurfer"]
        else:
            v = res[res.structure == structure].pivot(index="tool", columns="scanner",
                                                      values="residual").loc[tools, scans].to_numpy()
            axb.set_title(f"{meta['short']}, {mx.TITLES[structure].lower()}, 9 sessions; interaction SD "
                          f"{ds['overall'][structure]['interaction_sd']:.2f}%", loc="left", fontsize=7.5)
            ylab = [mx.TOOL_LABEL.get(t, t) for t in tools]
        im = axh.imshow(v, cmap=mx._cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                axh.text(j, i, f"{v[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                         color="#ffffff" if abs(v[i, j]) > 0.6 * vmax else mx.INK)
        axh.set_yticks(range(v.shape[0]))
        axh.set_yticklabels(ylab, fontsize=6.5)
        axh.tick_params(axis="y", length=0)
        axh.set_xticks(x)
        axh.set_xticklabels(ticks, fontsize=5.6)
        axh.tick_params(axis="x", length=0, pad=2)
        axh.set_xlim(-0.5, len(scans) - 0.5)
        for sp in axh.spines.values():
            sp.set_visible(False)
        if two:
            cax = fig.add_subplot(inner[2])
            cax.axis("off")
            cax.text(0.0, 0.62, sd_note, fontsize=6.8, transform=cax.transAxes, ha="left", va="center")
            ins = cax.inset_axes([0.08, 0.05, 0.84, 0.10])
            cb = fig.colorbar(im, cax=ins, orientation="horizontal", extend="both")
            cb.set_label("segmenter-specific residual (log %)",
                         fontsize=6.3)
            cb.ax.tick_params(labelsize=6)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-run", "srpbs-run", "simon-contrast", "srpbs-contrast", "simon-manifest", "srpbs-sessions", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--structures", nargs="+", default=None)
    ap.add_argument("--fig-structures", nargs="+", required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    simon, srpbs = load_run(a.simon_run), load_run(a.srpbs_run)
    p_si = simon_props(a.simon_contrast, a.simon_manifest, simon["meta"]["scanner_order"])
    p_sr = srpbs_props(a.srpbs_contrast, a.srpbs_sessions, srpbs["meta"]["scanner_order"])
    structures = a.structures or mx.STRUCTURES
    t = pd.concat([tests(simon, p_si, structures).assign(dataset="SIMON"),
                   tests(srpbs, p_sr, structures).assign(dataset="SRPBS")], ignore_index=True)
    a.out.mkdir(parents=True)
    p_si.to_csv(a.out / "properties_simon.tsv", sep="\t", float_format="%.4f")
    p_sr.to_csv(a.out / "properties_srpbs_site_aggregates.tsv", sep="\t", float_format="%.4f")
    t.to_csv(a.out / "spearman.tsv", sep="\t", index=False, float_format="%.4f")
    # order scanners by gm_wm, strongest contrast (lowest ratio) first
    for ds, p in ((simon, p_si), (srpbs, p_sr)):
        order = list(p.sort_values("gm_wm").index)
        ds["meta"]["scanner_order"] = order
        if "scanner_tick" in ds["meta"]:
            ds["meta"]["scanner_tick"] = {s: ds["meta"]["scanner_tick"][s] for s in order}
        ds["meta"]["gm_wm"] = {s: float(p.at[s, "gm_wm"]) for s in order}
    vmax = min(mx.VMAX_CAP, float(np.ceil(max(d["res"]["residual"].abs().max() for d in (simon, srpbs)))))
    mx.draw([simon, srpbs], a.out / "matrix_by_contrast.png", vmax)
    draw_compact([simon, srpbs], list(a.fig_structures), a.out / "matrix_by_contrast_compact.png", vmax)
    draw_side([simon, srpbs], a.fig_structures[0], a.out / f"matrix_by_contrast_{a.fig_structures[0]}.png", vmax)
    draw_side([simon, srpbs], a.fig_structures[0], a.out / f"matrix_by_contrast_{a.fig_structures[0]}_nobars.png", vmax,
              bars=False)
    (a.out / "config.json").write_text(json.dumps({"inputs": {k: str(v) for k, v in vars(a).items()},
                                                   "order_simon": simon["meta"]["scanner_order"],
                                                   "order_srpbs": srpbs["meta"]["scanner_order"], "vmax": vmax,
                                                   "command": sys.argv}, indent=1))
    pd.set_option("display.width", 200)
    print(p_si.round(3)); print(p_sr.round(3))
    print(t[t.quantity.isin(["residual", "abs_residual"]) | (t.tool == "all")].round(3).to_string())


if __name__ == "__main__":
    main()
