"""Exploratory analyses A (variance by factor) and B (segmenter x scanner) on table_v2. Plan: analysis_v1/ANALYSIS_PLAN.md.

A: REML variance components (statsmodels MixedLM, crossed random intercepts via variance components) on log volume,
   reported as SD in % (100 x SD of log volume), FastSurfer 2.5.3 label voxel counts.
B: SIMON session x tool two-way table per structure (one value per cell): tool, session and interaction SD;
   tool x vendor F with a vendor-label permutation null. SRPBS FastSurfer vs FreeSurfer 8 by site: aggregates only.

usage: python -I analysis_ab.py --table <table_v2 folder> --out <analysis_v1 folder>
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
STRUCT = ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "cortex", "white_matter",
          "lateral_ventricles_incl_inf"]
RNG = np.random.default_rng(20261211)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.level == "composite") & df.structure.isin(STRUCT) & ~df.flag_zero_core_structure.astype(bool)]
    d = d[~d.flag_segmentation_failure.astype(str).eq("True")]
    return d


def effect_sd(d: pd.DataFrame, factors: list[str], fixed: list[str]) -> dict:
    """Additive OLS on log volume: y ~ sum C(factor) + fixed terms. For each factor, SD (in %) of its estimated
    level effects (sum-to-zero contrasts), corrected for estimation noise: sqrt(max(var(effects) - mean(se^2), 0)).
    Residual SD = OLS residual SD (repeat noise not explained by the factors). Transparent and stable on unbalanced
    crossed designs; a REML MixedLM attempt gave placebo components as large as the real ones and was dropped."""
    d = d.copy()
    d["y"] = np.log(d.volume_ml)
    terms = [f"C({f}, Sum)" for f in factors] + [f"C({f})" for f in fixed]
    m = smf.ols("y ~ " + " + ".join(terms), d).fit()
    out = {}
    for f in factors:
        names = [k for k in m.params.index if k.startswith(f"C({f}, Sum)")]
        b = m.params[names].values
        cov = m.cov_params().loc[names, names].values
        eff = np.append(b, -b.sum())  # last level
        se2 = np.append(np.diag(cov), np.ones(len(b)) @ cov @ np.ones(len(b)))
        v = eff.var(ddof=1) - se2.mean()
        out[f] = 100 * np.sqrt(max(v, 0.0))
    out["residual"] = 100 * np.sqrt(m.scale)
    out["residual_mad"] = 100 * 1.4826 * np.median(np.abs(m.resid - np.median(m.resid)))
    return out


def part_a(d: pd.DataFrame) -> pd.DataFrame:
    fs = d[(d.segmenter == "fastsurfer") & (d.value_definition == "label_voxel_count") & (d.augmentation == "none")]
    fs = fs[~fs.flag_not_volumetric_t1.astype(bool)]
    designs = {
        "ON-Harmony": (["subject", "scanner_code"], []),
        "THP": (["subject", "site"], []),
        "Maclaren": (["subject"], []),
        "MR-ART": (["subject"], ["condition"]),
        "ds004332": (["subject"], ["condition"]),
        "SIMON": (["session"], []),
        "MyConnectome": (["session"], []),
        "SRPBS": (["subject", "site"], []),
    }
    rows = []
    for ds, (fac, fixed) in designs.items():
        for s in STRUCT:
            x = fs[(fs.dataset == ds) & (fs.structure == s)].dropna(subset=["volume_ml"])
            if ds == "SRPBS":
                x = x[x.srpbs_in_paper_95.astype(float) == 1]
            if ds in ("SIMON", "MyConnectome"):  # one person: session = scanner occasion; no residual term
                v = np.log(x.groupby("session").volume_ml.mean())
                rows.append({"dataset": ds, "structure": s, "n": len(x), "session": 100 * v.std(ddof=1),
                             "residual": np.nan})
                continue
            r = effect_sd(x, fac, fixed)
            # placebo: the last factor's labels permuted (within subject when the factor is not subject)
            pf = fac[-1]
            if pf == "subject":
                x = x.assign(placebo=RNG.permutation(x[pf].values))
            else:
                x = x.assign(placebo=x.groupby("subject")[pf].transform(lambda v: RNG.permutation(v.values)))
            pl = effect_sd(x, [f for f in fac if f != pf] + ["placebo"], fixed).get("placebo", np.nan)
            rows.append({"dataset": ds, "structure": s, "n": len(x), **r, "placebo_factor": pf, "placebo_sd": pl})
    return pd.DataFrame(rows)


def part_b(d: pd.DataFrame, n_perm: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = d[(d.dataset == "SIMON") & d.augmentation.isin(["none", "r0"])
          & ~d.segmenter.isin(["fastsurfer_paper_rq1", "hdbet", "totalseg"])]
    # one value per session x tool: r0 when the tool has it (the figure's image set), else none
    s = s.assign(pri=s.augmentation.map({"r0": 0, "none": 1})).sort_values("pri")
    s = s.drop_duplicates(["segmenter", "session", "structure"])
    rows, cells = [], []
    for st in STRUCT:
        w = s[s.structure == st].pivot_table(index="session", columns="segmenter", values="volume_ml", aggfunc="first")
        w = np.log(w.dropna(axis=1, thresh=8).dropna(axis=0))
        if w.shape[0] < 5 or w.shape[1] < 3:
            continue
        vend = s.drop_duplicates("session").set_index("session").vendor_norm.reindex(w.index)
        tools, sess = w.columns.tolist(), w.index.tolist()
        mu = w.values.mean()
        t_eff = w.mean(0) - mu
        s_eff = w.mean(1) - mu
        res = w.values - mu - t_eff.values[None, :] - s_eff.values[:, None]
        df_res = (len(sess) - 1) * (len(tools) - 1)
        sd_int = 100 * np.sqrt((res ** 2).sum() / df_res)

        def tool_vendor_ss(v: pd.Series) -> float:
            ss = 0.0
            for g in v.dropna().unique():
                idx = (v == g).values
                if idx.sum() >= 2:
                    ss += idx.sum() * (res[idx].mean(0) ** 2).sum()
            return ss

        known = vend.notna()
        obs = tool_vendor_ss(vend.where(known))
        null = np.array([tool_vendor_ss(pd.Series(RNG.permutation(vend[known].values), index=vend[known].index)
                                        .reindex(vend.index)) for _ in range(n_perm)])
        frac = obs / (res[known.values] ** 2).sum()
        rows.append({"structure": st, "sessions": len(sess), "tools": len(tools), "tool_list": ",".join(tools),
                     "sd_tool_pct": 100 * t_eff.std(ddof=1), "sd_session_pct": 100 * s_eff.std(ddof=1),
                     "sd_interaction_pct": sd_int, "vendor_share_of_interaction": frac,
                     "perm_p_tool_x_vendor": (1 + (null >= obs).sum()) / (1 + n_perm),
                     "vendor_counts": vend.value_counts(dropna=False).to_dict()})
        for i, se in enumerate(sess):
            for j, t in enumerate(tools):
                cells.append({"structure": st, "session": se, "vendor": vend[se], "segmenter": t,
                              "interaction_pct": 100 * res[i, j], "log_volume": w.iloc[i, j]})
    return pd.DataFrame(rows), pd.DataFrame(cells)


def part_b_srpbs(d: pd.DataFrame) -> pd.DataFrame:
    """SRPBS FastSurfer (voxel) vs FS8 (stats) per site, paired scans; aggregates only, no ids."""
    s = d[(d.dataset == "SRPBS") & d.structure.isin(STRUCT) & (d.structure != "cortex")]
    w = s.pivot_table(index=["scan_key", "site", "structure"], columns="segmenter", values="volume_ml",
                      aggfunc="first").dropna()
    if not {"fastsurfer", "fs8"} <= set(w.columns):
        return pd.DataFrame()
    w["diff_pct"] = 100 * np.log(w.fs8 / w.fastsurfer)
    g = w.reset_index().groupby(["structure", "site"]).diff_pct.mean().unstack()
    r = w.reset_index()
    perm_p = {}
    for st, x in r.groupby("structure"):
        obs = x.groupby("site").diff_pct.mean().std(ddof=1)
        null = [x.assign(site=RNG.permutation(x.site.values)).groupby("site").diff_pct.mean().std(ddof=1)
                for _ in range(2000)]
        perm_p[st] = (1 + np.sum(np.array(null) >= obs)) / 2001
    out = pd.DataFrame({"n_paired_scans": w.reset_index().groupby("structure").scan_key.nunique(),
                        "n_sites": g.notna().sum(1), "mean_fs8_minus_fastsurfer_pct": g.mean(1),
                        "sd_across_sites_pct": g.std(1, ddof=1),
                        "within_site_sd_pct": w.reset_index().groupby(["structure", "site"]).diff_pct.std()
                        .groupby("structure").median(), "perm_p_site_dependent_offset": pd.Series(perm_p)})
    return out.reset_index()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = clean(pd.read_parquet(a.table / "unified_volumes_long.parquet"))
    a.out.mkdir(parents=True, exist_ok=True)
    A = part_a(d)
    A.to_csv(a.out / "A_variance_components.tsv", sep="\t", index=False, float_format="%.3f")
    print(A.round(2).to_string(index=False), flush=True)
    B, cells = part_b(d)
    B.to_csv(a.out / "B_simon_tool_x_session.tsv", sep="\t", index=False, float_format="%.4f")
    cells.to_csv(a.out / "B_simon_interaction_cells.tsv", sep="\t", index=False, float_format="%.4f")
    print(B.drop(columns=["tool_list"]).round(3).to_string(index=False), flush=True)
    S = part_b_srpbs(d)
    S.to_csv(a.out / "B_srpbs_fs8_vs_fastsurfer_by_site.tsv", sep="\t", index=False, float_format="%.3f")
    print(S.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
