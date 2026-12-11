"""Smoke-set review of the v2 feature catalog (exploratory looks, explore 4). Non-SRPBS only.

Inputs: v2 smoke shards, the table-derived scan features, MR-ART MRIQC group table and radiologist scores.
Outputs (to --out):
  smoke_feature_summary.tsv  per feature: coverage, n unique, CoV-like spread, per-dataset medians,
                             ratio of between-dataset to within-dataset spread (does it mostly code the dataset?)
  mrart_vs_mriqc.tsv         Spearman of selected v2 features with their MRIQC counterparts and with the
                             radiologist score (37 MR-ART scans), plus within-subject score tracking
  redundancy_clusters.tsv    groups of features with |Spearman| >= 0.9 on the smoke set
  figures/smoke_strips_*.png per-feature strip plots by dataset (robust z within feature)
usage: python -I smoke_review_v2.py --features <dir> --table-features <tsv> --mriqc <group_T1w.tsv>
       --scores <scores.tsv> --out <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAIRS = [  # v2 feature, MRIQC column, expected sign of agreement
    ("inu_poly_range", "inu_range", 1), ("inu_poly_cov", "inu_range", 1), ("inu_range", "inu_range", 1),
    ("inu_centre_brightening", "inu_range", 1), ("qi1_like", "qi_1", 1), ("bg_ks_rayleigh", "qi_2", 1),
    ("bg_kurt", "summary_bg_k", 1), ("sigma_immerkaer_wm", "summary_wm_stdv", 1),
    ("snr_wm_immerkaer", "snr_wm", 1), ("ambig_putamen", "rpve_gm", 1), ("pvf_cortex", "rpve_gm", 1),
    ("edge_sigma_wmgm_mm", "fwhm_avg", 1), ("efc", "efc", 1), ("fber", "fber", 1), ("cjv", "cjv", 1),
    ("bpf_hull", "icvs_csf", -1), ("sulcal_csf_frac", "icvs_csf", 1), ("gwc_boundary", "cnr", 1),
]


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    return (x - med) / mad if mad > 0 else x * 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--table-features", type=Path, required=True)
    p.add_argument("--mriqc", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f = pd.concat([pd.read_csv(x, sep="\t") for x in sorted(a.features.glob("features_v2_shard*.tsv"))])
    assert not f.dataset.eq("SRPBS").any()
    ok = f[f.error.isna() | (f.error == "")]
    print(f"{len(f)} scans, {len(f) - len(ok)} errors: {f.error.dropna().unique()[:5]}")
    t = pd.read_csv(a.table_features, sep="\t")
    t = t[t.scan_key.isin(ok.scan_key)]
    tcols = [c for c in t.columns if c not in ok.columns or c == "scan_key"]
    m = ok.merge(t[tcols], on="scan_key", how="left")
    m.to_csv(a.out / "smoke_features_merged.tsv", sep="\t", index=False)
    num = [c for c in m.columns if pd.api.types.is_numeric_dtype(m[c]) and c not in ("sec",)]
    for c in num:  # boolean flags from the table (quantile cannot subtract bools)
        if pd.api.types.is_bool_dtype(m[c]):
            m[c] = m[c].astype(float)
    rows = []
    for c in num:
        x = m[c]
        cov = x.notna().mean()
        g = m.groupby("dataset")[c]
        within = g.std().pow(2).mean() if x.notna().sum() > 3 else np.nan
        between = g.mean().var() if x.notna().sum() > 3 else np.nan
        rows.append({
            "feature": c, "coverage": round(cov, 2), "n_unique": int(x.nunique()),
            "median": x.median(), "iqr": x.quantile(.75) - x.quantile(.25),
            "between_over_within_var": between / within if within and within > 0 else np.nan,
            **{f"med_{d}": v for d, v in g.median().items()},
        })
    pd.DataFrame(rows).to_csv(a.out / "smoke_feature_summary.tsv", sep="\t", index=False)
    # MR-ART vs MRIQC and radiologist score
    q = pd.read_csv(a.mriqc, sep="\t")
    q["scan_key"] = q.bids_name.str.replace("_T1w", "", regex=False)
    sc = pd.read_csv(a.scores, sep="\t")
    sc["scan_key"] = sc.bids_name.str.replace("_T1w", "", regex=False)
    mr = m[m.dataset == "MR-ART"].merge(q, on="scan_key", how="left", suffixes=("", "_mriqc")).merge(
        sc[["scan_key", "score"]], on="scan_key", how="left")
    mr["subject_"] = mr.scan_key.str.split("_").str[0]
    out = []
    for ours, theirs, sign in PAIRS:
        oc = ours if ours in mr else None
        tc = theirs + "_mriqc" if theirs + "_mriqc" in mr else theirs
        if oc is None or tc not in mr:
            continue
        r_q = stats.spearmanr(mr[oc], mr[tc], nan_policy="omit").statistic
        r_s = stats.spearmanr(mr[oc], mr["score"], nan_policy="omit").statistic
        r_qs = stats.spearmanr(mr[tc], mr["score"], nan_policy="omit").statistic
        out.append({"ours": ours, "mriqc": theirs, "expected_sign": sign, "rho_ours_mriqc": r_q,
                    "rho_ours_score": r_s, "rho_mriqc_score": r_qs, "n": int(mr[[oc, tc]].dropna().shape[0])})
    # every v2 numeric feature vs the radiologist score, raw and within subject (demeaned ranks)
    allr = []
    for c in num:
        if c not in mr or mr[c].nunique() < 4:
            continue
        r = stats.spearmanr(mr[c], mr["score"], nan_policy="omit").statistic
        dm = mr[c] - mr.groupby("subject_")[c].transform("mean")
        sdm = mr["score"] - mr.groupby("subject_")["score"].transform("mean")
        rw = stats.spearmanr(dm, sdm, nan_policy="omit").statistic
        allr.append({"feature": c, "rho_score": r, "rho_score_within_subject": rw})
    pd.DataFrame(out).to_csv(a.out / "mrart_vs_mriqc.tsv", sep="\t", index=False)
    pd.DataFrame(allr).sort_values("rho_score_within_subject", key=np.abs, ascending=False).to_csv(
        a.out / "mrart_features_vs_score.tsv", sep="\t", index=False)
    # redundancy clusters
    use = [c for c in num if m[c].notna().mean() > 0.8 and m[c].nunique() > 5]
    R = m[use].rank().corr().abs()
    seen, cl = set(), []
    for c in use:
        if c in seen:
            continue
        grp = [d for d in use if R.loc[c, d] >= 0.9 and d not in seen]
        seen.update(grp)
        if len(grp) > 1:
            cl.append({"anchor": c, "size": len(grp), "members": ",".join(grp)})
    pd.DataFrame(cl).to_csv(a.out / "redundancy_clusters.tsv", sep="\t", index=False)
    # strip plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (a.out / "figures").mkdir(exist_ok=True)
    dsets = sorted(m.dataset.unique())
    per = 24
    for k in range(0, len(use), per):
        cols = use[k:k + per]
        fig, axs = plt.subplots(4, 6, figsize=(18, 11))
        for ax, c in zip(axs.ravel(), cols):
            z = m[c]
            for i, d in enumerate(dsets):
                y = z[m.dataset == d]
                ax.scatter(np.full(len(y), i) + np.random.default_rng(0).uniform(-.2, .2, len(y)), y, s=6)
            ax.set_title(c, fontsize=8)
            ax.set_xticks(range(len(dsets)))
            ax.set_xticklabels([d[:6] for d in dsets], fontsize=6, rotation=45)
            ax.tick_params(axis="y", labelsize=6)
        for ax in axs.ravel()[len(cols):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(a.out / "figures" / f"smoke_strips_{k // per:02d}.png", dpi=80)
        plt.close(fig)
    print(f"features {len(num)} numeric; {len(use)} with coverage > 0.8; {len(cl)} redundancy clusters")


if __name__ == "__main__":
    main()
