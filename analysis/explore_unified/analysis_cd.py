"""Exploratory analyses C (image features -> volume discrepancy) and D (clustering of scans in feature space).
Plan: analysis_v1/ANALYSIS_PLAN.md. Non-SRPBS only (no native-image features exist for SRPBS).

Discrepancy: FastSurfer 2.5.3 voxel-count log volume minus the median of the same person (SIMON, MyConnectome: the
one person over sessions), x100 (%). |discrepancy| is the size of the shift.
C1 per dataset x structure x feature: Spearman rho of the feature with |discrepancy|; null = feature shuffled within
   dataset (1,000 permutations) -> p; Benjamini-Hochberg q over all tests.
C2 leave-one-dataset-out random forest |discrepancy| ~ features; R2 on the held-out dataset vs the same model fitted on
   within-dataset-shuffled features.
C3 MR-ART: partial Spearman of each feature with |discrepancy| after the radiologist score (rank residuals).
D  scale-free features, robust z per feature, PCA; k-means k = 2..8 by silhouette; adjusted mutual information of the
   clusters with dataset, vendor, scanner_model, field, geometry_source, acq_type, condition.

usage: python -I analysis_cd.py --table <table_v2> --features <image_features.tsv> --out <analysis folder>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import adjusted_mutual_info_score, r2_score, silhouette_score

RNG = np.random.default_rng(20261211)
STRUCT = ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "cortex", "white_matter",
          "lateral_ventricles_incl_inf"]
# scale-free features only: raw intensities and sigmas depend on the file's scaling (rival explanation 4)
FEAT = ["snr_wm", "snr_gm", "snrd_wm", "cnr", "cjv", "efc", "fber", "wm2max", "fwhm_avg_mm", "inu_range",
        "hf_power_frac", "spec_slope", "spec_knee_frac", "gm_wm_contrast", "csf_wm_contrast", "zero_frac_air"]
LOGF = ["snr_wm", "snr_gm", "snrd_wm", "cnr", "fber", "inu_range"]


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def discrepancy(table: Path) -> pd.DataFrame:
    d = pd.read_parquet(table / "unified_volumes_long.parquet")
    d = d[(d.segmenter == "fastsurfer") & (d.value_definition == "label_voxel_count") & (d.level == "composite")
          & d.structure.isin(STRUCT) & (d.dataset != "SRPBS") & ~d.flag_zero_core_structure.astype(bool)
          & ~d.flag_not_volumetric_t1.astype(bool) & ~d.flag_segmentation_failure.astype(str).eq("True")]
    d = d[(d.augmentation == "none") | d.scan_key.str.endswith("_orig")]
    d = d.assign(y=100 * np.log(d.volume_ml))
    d["disc"] = d.y - d.groupby(["dataset", "subject", "structure"]).y.transform("median")
    meta = ["dataset", "scan_key", "subject", "structure", "disc", "vendor_norm", "scanner_model", "field_T",
            "geometry_source", "acq_type", "condition", "motion_score", "voxel_vol_mm3", "anisotropy"]
    return d[meta]


def prep_features(f: pd.DataFrame) -> pd.DataFrame:
    f = f[f.error.isna() | (f.error.astype(str) == "")].copy()
    for c in LOGF:
        f[c] = np.log(f[c].where(f[c] > 0))
    return f


def part_c(m: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for (ds, st), x in m.groupby(["dataset", "structure"]):
        if x.subject.nunique() < 1 or len(x) < 15:
            continue
        a = x.disc.abs().values
        for f in FEAT + ["voxel_vol_mm3"]:
            v = x[f].values.astype(float)
            ok = np.isfinite(v) & np.isfinite(a)
            if ok.sum() < 15 or np.nanstd(v[ok]) == 0:
                continue
            rho = stats.spearmanr(v[ok], a[ok]).correlation
            null = np.array([stats.spearmanr(RNG.permutation(v[ok]), a[ok]).correlation for _ in range(1000)])
            rows.append({"dataset": ds, "structure": st, "feature": f, "n": int(ok.sum()), "rho_abs_disc": rho,
                         "p_perm": (1 + np.sum(np.abs(null) >= abs(rho))) / 1001,
                         "rho_signed_disc": stats.spearmanr(v[ok], x.disc.values[ok]).correlation})
    r = pd.DataFrame(rows)
    r["q_bh"] = bh(r.p_perm.values)
    r.to_csv(out / "C1_feature_vs_discrepancy.tsv", sep="\t", index=False, float_format="%.4f")
    return r


def part_c2(m: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for st in ["hippocampus", "thalamus", "cortex", "white_matter", "lateral_ventricles_incl_inf"]:
        x = m[m.structure == st].dropna(subset=FEAT)
        dss = [d for d in x.dataset.unique() if (x.dataset == d).sum() >= 20]
        for held in dss:
            tr, te = x[x.dataset != held], x[x.dataset == held]
            y_tr, y_te = tr.disc.abs(), te.disc.abs()
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=1)
            r2 = r2_score(y_te, rf.fit(tr[FEAT], y_tr).predict(te[FEAT]))
            sh = tr[FEAT].copy()
            for _, idx in tr.groupby("dataset").groups.items():
                sh.loc[idx] = sh.loc[idx].sample(frac=1, random_state=int(RNG.integers(1e9))).values
            r2_null = r2_score(y_te, rf.fit(sh, y_tr).predict(te[FEAT]))
            rows.append({"structure": st, "held_out": held, "n_train": len(tr), "n_test": len(te), "r2": r2,
                         "r2_shuffled_features": r2_null})
    r = pd.DataFrame(rows)
    r.to_csv(out / "C2_lodo_random_forest.tsv", sep="\t", index=False, float_format="%.3f")
    return r


def part_c3(m: pd.DataFrame, out: Path) -> pd.DataFrame:
    x = m[(m.dataset == "MR-ART") & m.motion_score.notna()]
    rows = []
    for st, g in x.groupby("structure"):
        ra = stats.rankdata(g.disc.abs())
        rs = stats.rankdata(g.motion_score)
        res_a = ra - np.polyval(np.polyfit(rs, ra, 1), rs)
        rows.append({"structure": st, "feature": "motion_score", "rho": stats.spearmanr(g.motion_score, g.disc.abs())
                     .correlation, "partial_rho_given_score": np.nan})
        for f in FEAT:
            v = g[f].values.astype(float)
            ok = np.isfinite(v)
            rv = stats.rankdata(v[ok])
            res_f = rv - np.polyval(np.polyfit(rs[ok], rv, 1), rs[ok])
            rows.append({"structure": st, "feature": f, "rho": stats.spearmanr(v[ok], g.disc.abs().values[ok])
                         .correlation, "partial_rho_given_score": stats.pearsonr(res_f, res_a[ok])[0]})
    r = pd.DataFrame(rows)
    r.to_csv(out / "C3_mrart_beyond_score.tsv", sep="\t", index=False, float_format="%.3f")
    return r


def part_d(f: pd.DataFrame, meta: pd.DataFrame, out: Path) -> pd.DataFrame:
    x = f.merge(meta, on=["dataset", "scan_key"], how="left").dropna(subset=FEAT).reset_index(drop=True)
    z = x[FEAT].astype(float)
    z = (z - z.median()) / (1.4826 * (z - z.median()).abs().median()).replace(0, 1)
    z = z.clip(-6, 6)
    pc = PCA(n_components=5, random_state=0).fit(z)
    xy = pc.transform(z)
    best = max(range(2, 9), key=lambda k: silhouette_score(z, KMeans(k, n_init=10, random_state=0).fit_predict(z)))
    lab = KMeans(best, n_init=10, random_state=0).fit_predict(z)
    x["cluster"], x["pc1"], x["pc2"] = lab, xy[:, 0], xy[:, 1]
    rows = []
    for c in ["dataset", "vendor_norm", "scanner_model", "field_T", "geometry_source", "acq_type", "condition"]:
        g = x[c].astype(str)
        rows.append({"variable": c, "levels": g.nunique(), "ami_with_clusters": adjusted_mutual_info_score(g, lab)})
    # placebo: the same clustering on features shuffled independently per column
    zs = z.apply(lambda col: RNG.permutation(col.values))
    lab0 = KMeans(best, n_init=10, random_state=0).fit_predict(zs)
    rows.append({"variable": "placebo: dataset vs clusters of column-shuffled features", "levels": best,
                 "ami_with_clusters": adjusted_mutual_info_score(x.dataset, lab0)})
    r = pd.DataFrame(rows)
    r.to_csv(out / "D_cluster_ami.tsv", sep="\t", index=False, float_format="%.3f")
    x[["dataset", "scan_key", "cluster", "pc1", "pc2"] + FEAT].to_csv(out / "D_scan_clusters.tsv", sep="\t",
                                                                      index=False, float_format="%.4f")
    pd.crosstab([x.dataset, x.vendor_norm.astype(str)], x.cluster).to_csv(out / "D_crosstab.tsv", sep="\t")
    pd.DataFrame(pc.components_[:2], columns=FEAT, index=["pc1", "pc2"]).T.to_csv(out / "D_pca_loadings.tsv",
                                                                                   sep="\t", float_format="%.3f")
    print(f"k = {best}; PCA explained {np.round(pc.explained_variance_ratio_[:3], 3)}", flush=True)
    return r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    disc = discrepancy(a.table)
    f = prep_features(pd.read_csv(a.features, sep="\t"))
    m = disc.merge(f[["dataset", "scan_key"] + FEAT], on=["dataset", "scan_key"], how="inner")
    print("scans with features and discrepancy:", m.drop_duplicates(["dataset", "scan_key"]).groupby("dataset")
          .size().to_dict(), flush=True)
    c1 = part_c(m, a.out)
    print(c1[c1.q_bh < 0.05].sort_values("q_bh").head(40).round(3).to_string(index=False), flush=True)
    print(part_c2(m, a.out).round(3).to_string(index=False), flush=True)
    c3 = part_c3(m, a.out)
    print(c3[c3.structure.isin(["cortex", "white_matter", "hippocampus"])].round(3).to_string(index=False), flush=True)
    meta = disc.drop_duplicates(["dataset", "scan_key"]).drop(columns=["structure", "disc"])
    print(part_d(f, meta, a.out).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
