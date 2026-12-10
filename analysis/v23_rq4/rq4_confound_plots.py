"""RQ4 confound check from EXISTING volumes: is the SIMON session effect an aging trend, and how do segmenters spread over sites
(SRPBS) and scanners (ON-Harmony)? No new segmentation is run.

Usage (all paths explicit, no defaults):
    python -I analysis/v23_rq4/rq4_confound_plots.py --simon-tsv <fig2_v2_per_session.tsv> --manifest <simon manifest.csv>
        --srpbs-fastsurfer <contrast_volumes.tsv> --srpbs-fs8-dir <.../stats_only/freesurfer> --onharmony <contrast_volumes.tsv>
        --out <new folder>

Volumes are 100*ln(ml), so differences are log-percent. Offsets come from an additive two-way model
(segmenter or person + session/site/scanner), fitted by alternating means (exact for a complete table).
SRPBS: the 10 sites where both FastSurfer and FS 8 exist; one T1w per person and site (ATV for ATR); sub-02 and sub-03
at YC2 and UTO are dropped (identical images in the provider release, registry note 2026-12-03). Only aggregate site
offsets are written; no person-level SRPBS rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RQ4_METHODS = ["fs74_cross", "fs74_long", "fs8", "samseg", "fastsurfer", "synthseg", "tigerbx",
               "brainchop_mindmap", "brainchop_mindsnap"]
METHOD_LABEL = {"fs74_cross": "FS 7.4 cross", "fs74_long": "FS 7.4 long", "fs8": "FS 8", "samseg": "SAMSEG",
                "fastsurfer": "FastSurfer", "synthseg": "SynthSeg", "tigerbx": "TigerBX",
                "brainchop_mindmap": "brainchop mindmap", "brainchop_mindsnap": "brainchop mindsnap"}
SIMON_STRUCT = {"hippocampus": "Hippocampus", "thalamus": "Thalamus", "lat_ventricles": "Lateral ventricles",
                "brain_tissue": "Brain without CSF"}
SITE_STRUCT = {"hippocampus": "Hippocampus", "thalamus": "Thalamus", "amygdala": "Amygdala",
               "lateral_ventricles": "Lateral ventricles"}
FS8_NAMES = {"hippocampus": "Hippocampus", "thalamus": "Thalamus", "amygdala": "Amygdala",
             "lateral_ventricles": "Lateral-Ventricle"}
SRPBS_SITES = ["ATV", "COI", "HKH", "HUH", "KPM", "KUT", "SWA", "UTO", "YC1", "YC2"]
# 10 sites x 9 people = 90, minus the 4 duplicate cells = 86, minus sub-07 SWA whose FS 8 aseg.stats is an empty file = 85
SRPBS_EXPECTED_CELLS = 85
SRPBS_DUPLICATE_CELLS = {("p02", "YC2"), ("p03", "YC2"), ("p02", "UTO"), ("p03", "UTO")}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, RED, GRAY = "#257de0", "#ec4647", "#efefef"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def two_way(df: pd.DataFrame, row: str, col: str, val: str, n_iter: int = 200) -> tuple[pd.Series, pd.Series, pd.Series, float]:
    """Additive fit val = mu + a[row] + b[col] + e by alternating means; returns a, b (both centred), residuals, mu."""
    if df.duplicated([row, col]).any():
        raise ValueError("two_way: more than one value per cell")
    y = df[val].to_numpy(float)
    r = df[row].to_numpy()
    c = df[col].to_numpy()
    mu = y.mean()
    a = pd.Series(0.0, index=pd.unique(r))
    b = pd.Series(0.0, index=pd.unique(c))
    for _ in range(n_iter):
        a = pd.Series(y - mu - b.loc[c].to_numpy()).groupby(r).mean()
        b = pd.Series(y - mu - a.loc[r].to_numpy()).groupby(c).mean()
        shift = b.mean()
        b -= shift
        mu += shift
        shift = a.mean()
        a -= shift
        mu += shift
    resid = pd.Series(y - mu - a.loc[r].to_numpy() - b.loc[c].to_numpy(), index=df.index)
    return a, b, resid, mu


def detrended_sd(x: np.ndarray, y: np.ndarray) -> float:
    """SD of residuals after a straight-line fit (n-2 degrees of freedom)."""
    coef = np.polyfit(x, y, 1)
    res = y - np.polyval(coef, x)
    return float(np.sqrt((res ** 2).sum() / (len(y) - 2)))


def load_simon(tsv: Path, manifest: Path) -> pd.DataFrame:
    d = pd.read_csv(tsv, sep="\t")
    d = d[d.method.isin(RQ4_METHODS) & d.structure.isin(SIMON_STRUCT)].copy()
    m = pd.read_csv(manifest, encoding="utf-8-sig")
    m = m[m.run.astype(str) == "1"].copy()
    m["session"] = "ses-" + m.session_id.astype(int).map("{:03d}".format)
    m = m.drop_duplicates("session").set_index("session")
    d["age"] = d.session.map(m.age.astype(float))
    d["date"] = d.session.map(m.acquisition_date)
    d["scanner"] = d.session.map(m.manufacturer.astype(str) + " " + m.man_model_name.astype(str))
    if d.age.isna().any():
        raise ValueError(f"SIMON sessions without age: {sorted(d[d.age.isna()].session.unique())}")
    d["y"] = 100 * np.log(d.ml)
    return d


def load_srpbs(fastsurfer_tsv: Path, fs8_dir: Path) -> pd.DataFrame:
    fs = pd.read_csv(fastsurfer_tsv, sep="\t")
    fs = fs[fs.group.isin(SRPBS_SITES)]
    rows = []
    for _, r in fs.iterrows():
        for k in SITE_STRUCT:
            rows.append({"method": "fastsurfer", "person": r.person, "site": r.group, "structure": k, "ml": r[f"{k}_ml"]})
    for p in sorted(fs8_dir.glob("sub-*_ses-site*/stats/aseg.stats")):
        subj, site = p.parent.parent.name.split("_ses-site")
        if p.stat().st_size == 0:
            print(f"FS 8 aseg.stats empty, skipped: {p.parent.parent.name}", flush=True)
            continue
        vol = {}
        for line in p.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            t = line.split()
            vol[t[4]] = float(t[3])
        for k, n in FS8_NAMES.items():
            rows.append({"method": "fs8", "person": "p" + subj.split("-")[1], "site": site, "structure": k,
                         "ml": (vol[f"Left-{n}"] + vol[f"Right-{n}"]) / 1000})
    d = pd.DataFrame(rows)
    d = d[d.site.isin(SRPBS_SITES)]
    d = d[[(p, s) not in SRPBS_DUPLICATE_CELLS for p, s in zip(d.person, d.site)]]
    cells = d.groupby(["person", "site"]).method.nunique()
    keep = set(cells[cells == 2].index)
    d = d[[(p, s) in keep for p, s in zip(d.person, d.site)]].copy()
    n = len(keep)
    if n != SRPBS_EXPECTED_CELLS:
        raise ValueError(f"SRPBS: {n} person-site cells with both segmenters, expected {SRPBS_EXPECTED_CELLS}")
    d["y"] = 100 * np.log(d.ml)
    return d


def load_onharmony(tsv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = pd.read_csv(tsv, sep="\t")
    rows = [{"person": r.person, "scanner": r.group, "rep": r.rep, "structure": k, "y": 100 * np.log(r[f"{k}_ml"])}
            for _, r in o.iterrows() for k in SITE_STRUCT]
    d = pd.DataFrame(rows)
    first = d[d.rep == 1].copy()
    repeats = d.groupby(["person", "scanner"]).rep.transform("nunique")
    return first, d[repeats > 1].copy()


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bgr", [BLUE, GRAY, RED])


def simon_figures(d: pd.DataFrame, out: Path, plt) -> dict:
    summary = {}
    n_meth = d.groupby(["session", "structure"]).method.nunique().groupby("session").min()
    sess9 = sorted(n_meth[n_meth == len(RQ4_METHODS)].index)
    info = d.drop_duplicates("session").set_index("session")
    fig, axes = plt.subplots(1, len(SIMON_STRUCT), figsize=(4.1 * len(SIMON_STRUCT), 4.6), constrained_layout=True)
    resid_rows, vmax = [], 0
    mats = {}
    for k in SIMON_STRUCT:
        sub = d[(d.structure == k) & d.session.isin(sess9)]
        a, b, res, _ = two_way(sub, "method", "session", "y")
        sub = sub.assign(resid=res)
        mats[k] = sub.pivot(index="method", columns="session", values="resid").loc[RQ4_METHODS, sess9]
        vmax = max(vmax, np.abs(mats[k].to_numpy()).max())
        for _, r in sub.iterrows():
            resid_rows.append({"structure": k, "method": r.method, "session": r.session, "residual_logpct": r.resid,
                               "session_effect_logpct": b[r.session]})
        summary[f"simon_{k}_residual_sd"] = float(res.std(ddof=1))
        summary[f"simon_{k}_session_effect_sd"] = float(b.std(ddof=1))
    vmax = float(np.ceil(vmax))
    for ax, k in zip(axes, SIMON_STRUCT):
        m = mats[k]
        im = ax.imshow(m.to_numpy(), cmap=diverging_cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if abs(v) > 0.6 * vmax else INK)
        ax.set_xticks(range(len(sess9)))
        ax.set_xticklabels([f"{info.at[s, 'date'][:4]}\n{info.at[s, 'scanner'].split()[-1]}" for s in sess9], fontsize=6.5)
        ax.set_yticks(range(len(RQ4_METHODS)))
        ax.set_yticklabels([METHOD_LABEL[x] for x in RQ4_METHODS] if k == list(SIMON_STRUCT)[0] else [])
        ax.set_title(SIMON_STRUCT[k], color=INK)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Residual after segmenter and session means (log %)")
    fig.suptitle("SIMON, one person: segmenter x session residual (9 sessions where all 9 segmenters ran)", color=INK)
    fig.savefig(out / "simon_residual_heatmap.png")
    plt.close(fig)
    pd.DataFrame(resid_rows).to_csv(out / "simon_residuals.tsv", sep="\t", index=False, float_format="%.4f")

    # volume vs age, all available sessions; each segmenter centred on its own mean
    fig, axes = plt.subplots(1, len(SIMON_STRUCT), figsize=(4.1 * len(SIMON_STRUCT), 3.8), constrained_layout=True)
    trend_rows = []
    for ax, k in zip(axes, SIMON_STRUCT):
        sub = d[d.structure == k].copy()
        sub["c"] = sub.y - sub.groupby("method").y.transform("mean")
        for meth in RQ4_METHODS:
            s = sub[sub.method == meth].sort_values("age")
            ax.plot(s.age, s.c, color="#b0b0b0", lw=1, marker="o", ms=2.5)
            slope = np.polyfit(s.age, s.c, 1)[0]
            r2 = np.corrcoef(s.age, s.c)[0, 1] ** 2
            trend_rows.append({"structure": k, "method": meth, "n_sessions": len(s), "slope_logpct_per_year": slope,
                               "r2_age": r2, "sd_over_sessions": s.c.std(ddof=1),
                               "sd_after_linear_age": detrended_sd(s.age.to_numpy(), s.c.to_numpy())})
        sub9 = sub[sub.session.isin(sess9)]
        _, b, _, _ = two_way(sub9, "method", "session", "y")
        ages = info.loc[b.index, "age"].astype(float)
        coef = np.polyfit(ages, b.to_numpy(), 1)
        r2 = np.corrcoef(ages, b.to_numpy())[0, 1] ** 2
        summary[f"simon_{k}_session_effect_age_slope"] = float(coef[0])
        summary[f"simon_{k}_session_effect_age_r2"] = float(r2)
        order = np.argsort(ages.to_numpy())
        ax.plot(ages.to_numpy()[order], b.to_numpy()[order], color=BLUE, lw=2, marker="o", ms=5,
                label="Session effect (mean of 9 segmenters)")
        xs = np.array([ages.min(), ages.max()])
        ax.plot(xs, np.polyval(coef, xs), color=INK, lw=1, ls="--", label=f"Straight line, R$^2$ = {r2:.2f}")
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.set_title(SIMON_STRUCT[k], color=INK)
        ax.set_xlabel("Age at scan (years)")
        if k == list(SIMON_STRUCT)[0]:
            ax.set_ylabel("Volume minus the segmenter's own mean (log %)")
        ax.legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("SIMON: volume against age; grey = each of the 9 segmenters, blue = session effect", color=INK)
    fig.savefig(out / "simon_volume_vs_age.png")
    plt.close(fig)
    pd.DataFrame(trend_rows).to_csv(out / "simon_age_trend_per_segmenter.tsv", sep="\t", index=False, float_format="%.4f")
    summary["simon_sessions_heatmap"] = sess9
    return summary


def offsets_by_group(d: pd.DataFrame, group: str) -> pd.DataFrame:
    rows = []
    for (meth, k), sub in d.groupby(["method", "structure"]):
        _, b, res, _ = two_way(sub, "person", group, "y")
        for g, v in b.items():
            rows.append({"method": meth, "structure": k, group: g, "offset_logpct": v,
                         "n_scans": int((sub[group] == g).sum())})
    return pd.DataFrame(rows)


def site_figures(srp: pd.DataFrame, onh: pd.DataFrame, onh_rep: pd.DataFrame, simon_trend: pd.DataFrame,
                 out: Path, plt) -> dict:
    summary = {}
    so = offsets_by_group(srp, "site")
    so.to_csv(out / "srpbs_site_offsets.tsv", sep="\t", index=False, float_format="%.4f")
    meths = ["fastsurfer", "fs8"]
    fig, axes = plt.subplots(1, len(SITE_STRUCT), figsize=(4.0 * len(SITE_STRUCT), 2.6), constrained_layout=True)
    vmax = float(np.ceil(so.offset_logpct.abs().max()))
    for ax, k in zip(axes, SITE_STRUCT):
        m = so[so.structure == k].pivot(index="method", columns="site", values="offset_logpct").loc[meths, SRPBS_SITES]
        im = ax.imshow(m.to_numpy(), cmap=diverging_cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if abs(v) > 0.6 * vmax else INK)
        r = np.corrcoef(m.iloc[0], m.iloc[1])[0, 1]
        summary[f"srpbs_{k}_r_fastsurfer_fs8_site_offsets"] = float(r)
        ax.set_xticks(range(len(SRPBS_SITES)))
        ax.set_xticklabels(SRPBS_SITES, fontsize=6.5, rotation=90)
        ax.set_yticks(range(2))
        ax.set_yticklabels(["FastSurfer", "FS 8"] if k == list(SITE_STRUCT)[0] else [])
        ax.set_title(f"{SITE_STRUCT[k]}  (r = {r:.2f})", color=INK)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.9, label="Site offset (log %)")
    fig.suptitle("SRPBS travelling subjects: site offsets per segmenter (9 people, 10 sites, 85 scans)", color=INK)
    fig.savefig(out / "srpbs_site_offset_heatmap.png")
    plt.close(fig)

    oo = offsets_by_group(onh.assign(method="fastsurfer"), "scanner")
    oo.to_csv(out / "onharmony_scanner_offsets_fastsurfer.tsv", sep="\t", index=False, float_format="%.4f")
    rep_sd = (onh_rep.groupby(["structure", "person", "scanner"]).y.var(ddof=1).groupby("structure").mean() ** 0.5)

    # summary SD figure: one panel per structure, rows = segmenters, dots = data sets
    sd_rows = []
    for k in SITE_STRUCT:
        for meth in meths:
            sd_rows.append({"structure": k, "method": meth, "set": "SRPBS, SD over 10 sites",
                            "sd": so[(so.structure == k) & (so.method == meth)].offset_logpct.std(ddof=1)})
        sd_rows.append({"structure": k, "method": "fastsurfer", "set": "ON-Harmony, SD over 8 scanners",
                        "sd": oo[oo.structure == k].offset_logpct.std(ddof=1)})
        sd_rows.append({"structure": k, "method": "fastsurfer", "set": "ON-Harmony, same-scanner repeat SD",
                        "sd": rep_sd[k]})
        sk = {"lateral_ventricles": "lat_ventricles"}.get(k, k)
        for _, r in simon_trend[simon_trend.structure == sk].iterrows():
            sd_rows.append({"structure": k, "method": r.method, "set": "SIMON, SD over sessions", "sd": r.sd_over_sessions})
            sd_rows.append({"structure": k, "method": r.method, "set": "SIMON, SD after straight-line age fit",
                            "sd": r.sd_after_linear_age})
    sd = pd.DataFrame(sd_rows)
    sd.to_csv(out / "sd_summary_all_sets.tsv", sep="\t", index=False, float_format="%.4f")
    sets = ["SIMON, SD over sessions", "SIMON, SD after straight-line age fit", "SRPBS, SD over 10 sites",
            "ON-Harmony, SD over 8 scanners", "ON-Harmony, same-scanner repeat SD"]
    marks = ["o", "o", "s", "D", "^"]
    fill = [SERIES[0], "none", SERIES[1], SERIES[2], SERIES[3]]
    edge = [SERIES[0], SERIES[0], SERIES[1], SERIES[2], SERIES[3]]
    fig, axes = plt.subplots(1, len(SITE_STRUCT), figsize=(3.6 * len(SITE_STRUCT), 3.6), sharey=True, constrained_layout=True)
    for ax, k in zip(axes, SITE_STRUCT):
        s = sd[sd.structure == k]
        for si, (st, mk, fc, ec) in enumerate(zip(sets, marks, fill, edge)):
            t = s[s.set == st]
            ys = [RQ4_METHODS.index(m) + (si - 2) * 0.13 for m in t.method]
            ax.scatter(t.sd, ys, marker=mk, s=26, facecolors=fc, edgecolors=ec, linewidths=1.2,
                       label=st if k == list(SITE_STRUCT)[0] else None, zorder=3)
        ax.set_yticks(range(len(RQ4_METHODS)))
        ax.set_yticklabels([METHOD_LABEL[m] for m in RQ4_METHODS])
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_xlabel("SD (log %)")
        ax.set_title(SITE_STRUCT[k], color=INK)
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.suptitle("Spread per segmenter: SIMON sessions (with and without the age line), SRPBS sites, ON-Harmony scanners",
                 color=INK)
    fig.savefig(out / "sd_per_segmenter_all_sets.png")
    plt.close(fig)
    for st in sets:
        for k in SITE_STRUCT:
            v = sd[(sd.set == st) & (sd.structure == k)].set_index("method").sd
            summary[f"{st} | {k}"] = {m: round(float(x), 3) for m, x in v.items()}
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a in ["simon-tsv", "manifest", "srpbs-fastsurfer", "srpbs-fs8-dir", "onharmony", "out"]:
        ap.add_argument(f"--{a}", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    a.out.mkdir(parents=True)
    plt = setup_mpl()
    simon = load_simon(a.simon_tsv, a.manifest)
    summary = simon_figures(simon, a.out, plt)
    trend = pd.read_csv(a.out / "simon_age_trend_per_segmenter.tsv", sep="\t")
    srp = load_srpbs(a.srpbs_fastsurfer, a.srpbs_fs8_dir)
    onh, onh_rep = load_onharmony(a.onharmony)
    summary |= site_figures(srp, onh, onh_rep, trend, a.out, plt)
    summary["inputs"] = {k: str(v) for k, v in vars(a).items()}
    summary["command"] = sys.argv
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith(("inputs", "command"))}, indent=1, default=str))


if __name__ == "__main__":
    main()
