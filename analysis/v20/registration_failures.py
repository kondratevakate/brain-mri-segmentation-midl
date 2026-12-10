"""Counts of skull-registration failures across the saved v1 skull-fit runs (2026-12-10). Read-only on all inputs.

Two flags per fit:
  unstable = the saved 3-seed flag (scale range over 3 sampling seeds > 0.002), as written by the run itself;
  skull_brain_mismatch = |skull cap volume change % - brain volume change %| > 5 percentage points, the definition of
      analysis/skull_bone_vs_brain_v2.py (MISMATCH_PCT = 5.0; skull = skull_cap_scale_volume_pct = 100 (scale^3 - 1);
      brain = brain_labels_pct, i.e. FastSurfer label voxels x voxel volume). MR-ART has no label volume: its saved
      column brain_mask_pct is used (not the same estimator, see README). QC flag only, nothing is refitted.

SD definitions (the paper's, analysis/budget_sources_v2.py + analysis/onharmony_bone_summary.scanner_means):
  scanner  y = 100 ln(scale^3) = 300 ln(scale), minus the person's mean over all scans (reference scan y = 0 is a row),
           mean per site/scanner with >= 2 rows, SD (ddof=1) of those means.   THP, SRPBS, ON-Harmony.
  pooled   pooled within-person SD of y over groups with >= 2 rows (reference y = 0 is a row).   Maclaren, M4Raw.
  sim_scanner  SD of scanner-model means of y (no person centring, one person); SIMON, 54 saved skull-ok scans.
  per_score    SD (ddof=1) of skull_cap_scale_volume_pct per radiologist score (as sources_long.tsv); MR-ART.
A variant is only reported when the all-fits value reproduces the number the run or paper reports to < 0.01.

Usage (all arguments required; paths are the saved run folders / files):
  python -I registration_failures.py <data_root> <mrart_summary_tsv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MISMATCH_PCT = 5.0
TOL = 0.01


def y_of(scale):
    return 300.0 * np.log(np.asarray(scale, float))


def scanner_sd(d):
    """d: person, group, y (reference rows included). SD of per-group means of person-centred y, groups >= 2 rows."""
    if len(d) < 3:
        return np.nan
    y = d["y"] - d.groupby("person")["y"].transform("mean")
    big = d["group"].value_counts()
    m = y.groupby(d["group"]).mean().loc[sorted(big[big >= 2].index)]
    return float(m.std(ddof=1)) if len(m) >= 2 else np.nan


def pooled_sd(d):
    num = den = 0.0
    for _, g in d.groupby("person"):
        if len(g) >= 2:
            y = g["y"].to_numpy(float)
            num += ((y - y.mean()) ** 2).sum()
            den += len(g) - 1
    return float(np.sqrt(num / den)) if den else np.nan


def boolcol(s):
    return s.astype(str).str.lower().eq("true")


def with_refs(fits):
    refs = pd.DataFrame({"key": fits["reference"].unique()})
    refs["reference"] = refs["key"]
    refs["skull_cap_scale"], refs["is_ref"], refs["unstable"], refs["mismatch"] = 1.0, True, False, False
    f = fits.assign(is_ref=False)
    return pd.concat([f, refs], ignore_index=True)


def flag(d, brain_col):
    d["skull_pct"] = d["skull_cap_scale_volume_pct"].astype(float)
    d["unstable"] = boolcol(d["unstable"]) if "unstable" in d else False
    if brain_col:
        d["brain_pct"] = d[brain_col].astype(float)
        d["mismatch"] = (d["skull_pct"] - d["brain_pct"]).abs() > MISMATCH_PCT
    else:
        d["brain_pct"], d["mismatch"] = np.nan, np.nan
    return d


def variants(allrows, fits_mask_unst, fits_mask_mis, sd_fn):
    """allrows includes references; masks are over allrows (True = drop)."""
    sd_all = sd_fn(allrows)
    return sd_all, sd_fn(allrows[~fits_mask_unst]), (sd_fn(allrows[~fits_mask_mis]) if fits_mask_mis is not None else np.nan)


def load_glob(folder, pattern):
    files = sorted(Path(folder).glob(pattern))
    if not files:
        raise SystemExit(f"no files {folder}/{pattern}")
    d = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    if d["key"].duplicated().any():
        raise SystemExit(f"duplicate keys in {folder}")
    return d


def run_folder_dataset(name, folder, pattern, kind, anchor, anchor_nounst, note=""):
    fits = load_glob(folder, pattern)
    fits = flag(fits, "brain_labels_pct")
    a = with_refs(fits)
    a["person"] = a["key"].str.split("_").str[0]
    a["y"] = y_of(a["skull_cap_scale"])
    if kind == "thp":
        p = a["key"].str.extract(r"^sub-(THP\d+)_ses-\1([A-Za-z]+)\d+_run-\d+$")
        if p.isna().any().any():
            raise SystemExit("unparsed THP key")
        a["group"] = p[1].str.upper()
        fn = scanner_sd
    elif kind == "srpbs":
        a["group"] = a["key"].str.split("ses-site").str[1]
        if a["group"].isna().any():
            raise SystemExit("unparsed SRPBS key")
        fn = scanner_sd
    elif kind == "pooled":
        fn = pooled_sd
    return fits, a, fn, finish(name, folder, fits, a, fn, anchor, anchor_nounst, note)


def finish(name, folder, fits, a, fn, anchor, anchor_nounst, note, brain_ok=True, sd_label=""):
    n, nu = len(fits), int(fits["unstable"].sum())
    nm = int(fits["mismatch"].sum()) if brain_ok else None
    ncw = int((fits["mismatch"] & ~fits["unstable"]).sum()) if brain_ok else None
    either = int((fits["unstable"] | (fits["mismatch"] if brain_ok else False)).sum())
    sd_all = fn(a)
    sd_u = fn(a[~a["unstable"]])
    sd_m = fn(a[~(a["mismatch"].fillna(False).astype(bool))]) if brain_ok else np.nan
    ok = abs(sd_all - anchor) < TOL
    ok_u = anchor_nounst is None or abs(sd_u - anchor_nounst) < TOL
    row = dict(dataset=name, run_folder=str(folder), n_fits=n, n_unstable=nu, n_consistent_wrong=ncw, n_mismatch=nm,
               n_unstable_or_mismatch=either, sd_all=sd_all, sd_without_unstable=sd_u if ok else np.nan,
               sd_without_mismatch=sd_m if ok else np.nan, reported_sd=anchor, reproduced=ok,
               reported_sd_without_unstable=anchor_nounst if anchor_nounst is not None else np.nan,
               reproduced_without_unstable=ok_u if anchor_nounst is not None else np.nan, notes=note)
    ch = [abs(v - sd_all) for v in (sd_u, sd_m) if ok and not np.isnan(v)]
    row["largest_sd_change_pts"] = max(ch) if ch else np.nan
    if not ok:
        row["notes"] = (note + " | NOT REPRODUCED: computed all-fits SD %.4f vs reported %.4f; variants withheld" %
                        (sd_all, anchor)).strip(" |")
    return row


def per_fit(name, fits):
    out = fits[["key", "skull_pct", "brain_pct", "unstable", "mismatch"]].copy()
    out.insert(0, "dataset", name)
    return out.rename(columns={"key": "scan_id"})


def main(root, mrart_tsv, out_dir):
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    rows, flags = [], []

    # THP v1
    f = root / "skull_thp_v1_20261209"
    fits, a, fn, r = run_folder_dataset("THP v1", f, "sub-*/bone_vs_brain.tsv", "thp", 2.7791, 2.7740,
                                        "scanner SD (site means, person-centred); reference = CCF1 run-01")
    rows.append(r); flags.append(per_fit("THP v1", fits))

    # SRPBS, two references
    for tag, folder, anc, anc_u in (("SRPBS ref ATTd1 (primary)", "skull_srpbs_full_v1_20261209", 2.6355, 2.7013),
                                    ("SRPBS ref YC1 (sensitivity, same scans)", "skull_srpbs_full_v1_refYC1_20261209", 2.6653, 2.6849)):
        fits, a, fn, r = run_folder_dataset(tag, root / folder, "sub-*/bone_vs_brain.tsv", "srpbs", anc, anc_u,
                                            "scanner SD (11 sites, person-centred); reported = budget_sources_v18 sources_long.tsv")
        rows.append(r); flags.append(per_fit(tag, fits))

    # Maclaren
    fits, a, fn, r = run_folder_dataset("Maclaren", root / "skull_maclaren_v1_20261209", "sub-*/bone_vs_brain.tsv", "pooled",
                                        0.3094, 0.3094, "same-scanner repeat SD, pooled within person; one scanner")
    rows.append(r); flags.append(per_fit("Maclaren", fits))

    # M4Raw: no brain column in skull_fit.tsv, so no mismatch flag
    full = load_glob(root / "skull_m4raw_full_v1_20261209", "m4raw*/skull_fit.tsv")
    rer = load_glob(root / "skull_m4raw_rerun2_identity_v1_20261209", "*_norigid/skull_fit.tsv")
    full = flag(full, None)
    a = with_refs(full)
    a["person"] = a["key"].str.split("_").str[0]
    a["y"] = y_of(a["skull_cap_scale"])
    unst_keys = sorted(full.loc[full["unstable"], "key"])
    # paper value: the 2 failed fits replaced by their reruns without the rigid step
    rer = flag(rer, None)
    rer = rer[rer["key"].isin(unst_keys)]
    paper = pd.concat([a[~a["key"].isin(unst_keys)], with_refs(rer).assign(person=lambda x: x["key"].str.split("_").str[0])
                       .loc[lambda x: ~x["is_ref"]].assign(y=lambda x: y_of(x["skull_cap_scale"]))], ignore_index=True)
    sd_paper = pooled_sd(paper)
    row = finish("M4Raw", root / "skull_m4raw_full_v1_20261209", full, a, pooled_sd, sd_paper, None,
                 "pooled within-person SD; no brain volume saved in skull_fit.tsv, mismatch flag not computable (NA). "
                 "sd_all here = the v1 fits as saved INCLUDING the 2 failed fits; reported_sd (0.1271) = the 2 failed fits "
                 "replaced by reruns without the rigid step (computed %.4f from the rerun files); failed: %s" %
                 (sd_paper, ", ".join(unst_keys)), brain_ok=False)
    # for M4Raw the 'reproduced' test is on the paper (rerun-replaced) number
    row["reported_sd"] = 0.1271
    row["reproduced"] = abs(sd_paper - 0.1271) < TOL
    row["sd_without_unstable"] = pooled_sd(a[~a["unstable"]]) if row["reproduced"] else np.nan
    row["sd_without_mismatch"] = np.nan
    ch = abs(row["sd_without_unstable"] - row["sd_all"])
    row["largest_sd_change_pts"] = ch
    rows.append(row); flags.append(per_fit("M4Raw", full))

    # ON-Harmony (saved table: 165 rows = 145 fits + 20 reference rows)
    oh_path = root / "onharmony_skull_summary_v1_20261208" / "skull_cap_all_scans.tsv"
    oh = pd.read_csv(oh_path, sep="\t")
    oh["is_ref"] = oh["key"] == oh["reference"]
    oh["unstable"] = boolcol(oh["unstable"])
    oh["skull_pct"] = oh["skull_cap_scale_volume_pct"].astype(float)
    oh["brain_pct"] = oh["brain_labels_pct"].astype(float)
    oh["mismatch"] = ((oh["skull_pct"] - oh["brain_pct"]).abs() > MISMATCH_PCT) & ~oh["is_ref"]
    oh["y"] = 100 * np.log(oh["skull_cap"].astype(float))
    ohf = oh[~oh["is_ref"]]
    sd_all = scanner_sd(oh)
    sd_u = scanner_sd(oh[~oh["unstable"]])
    sd_m = scanner_sd(oh[~oh["mismatch"]])
    ok = abs(sd_all - 0.7643) < TOL and abs(sd_u - 0.7487) < TOL
    nm, nu = int(ohf["mismatch"].sum()), int(ohf["unstable"].sum())
    rows.append(dict(dataset="ON-Harmony", run_folder=str(oh_path.parent), n_fits=len(ohf), n_unstable=nu,
                     n_consistent_wrong=int((ohf["mismatch"] & ~ohf["unstable"]).sum()), n_mismatch=nm,
                     n_unstable_or_mismatch=int((ohf["mismatch"] | ohf["unstable"]).sum()), sd_all=sd_all,
                     sd_without_unstable=sd_u if ok else np.nan, sd_without_mismatch=sd_m if ok else np.nan,
                     reported_sd=0.7643, reproduced=abs(sd_all - 0.7643) < TOL, reported_sd_without_unstable=0.7487,
                     reproduced_without_unstable=abs(sd_u - 0.7487) < TOL,
                     largest_sd_change_pts=max(abs(sd_u - sd_all), abs(sd_m - sd_all)) if ok else np.nan,
                     notes="scanner SD (8 scanners, person-centred); reported = skull_cap_spreads.tsv 'table formulas' rows"))
    flags.append(per_fit("ON-Harmony", ohf.assign(key=ohf["key"])))

    # SIMON: only the 54 skull-ok scans are saved with their fits
    sm_path = root / "bone_affine_v1" / "scans_merged.tsv"
    sm = flag(pd.read_csv(sm_path, sep="\t"), "brain_labels_pct")
    sm["y"] = y_of(sm["skull_cap_scale"])
    big = sm["scanner"].value_counts()

    def sim_sd(d):
        b = d["scanner"].value_counts()
        m = d.groupby("scanner")["y"].mean().loc[sorted(b[b >= 2].index)]
        return float(m.std(ddof=1))
    sd_all, sd_u, sd_m = sim_sd(sm), sim_sd(sm[~sm["unstable"]]), sim_sd(sm[~sm["mismatch"]])
    ok = abs(sd_all - 0.9379) < TOL
    rows.append(dict(dataset="SIMON (54 skull-ok scans only)", run_folder=str(sm_path.parent), n_fits=len(sm),
                     n_unstable=int(sm["unstable"].sum()), n_consistent_wrong=int((sm["mismatch"] & ~sm["unstable"]).sum()),
                     n_mismatch=int(sm["mismatch"].sum()), n_unstable_or_mismatch=int((sm["mismatch"] | sm["unstable"]).sum()),
                     sd_all=sd_all, sd_without_unstable=sd_u if ok else np.nan, sd_without_mismatch=sd_m if ok else np.nan,
                     reported_sd=0.9379, reproduced=ok, reported_sd_without_unstable=np.nan, reproduced_without_unstable=np.nan,
                     largest_sd_change_pts=max(abs(sd_u - sd_all), abs(sd_m - sd_all)) if ok else np.nan,
                     notes="scanner-model SD of 100 ln(scale^3), no person centring. The other 31 of 85 scans failed the skull "
                           "fit (ok=False / affine unstable) and their fit table is NOT saved: counts are for the 54 passing scans only"))
    flags.append(per_fit("SIMON (54 skull-ok)", sm))

    # MR-ART (no unstable flag saved; brain_mask_pct instead of label volume)
    mr = pd.read_csv(mrart_tsv, sep="\t")
    mr["skull_pct"] = mr["skull_cap_scale_volume_pct"].astype(float)
    mr["brain_pct"] = mr["brain_mask_pct"].astype(float)
    mr["mismatch"] = (mr["skull_pct"] - mr["brain_pct"]).abs() > MISMATCH_PCT
    mr["unstable"] = np.nan
    anchors = {1: 0.1333, 2: 0.1964, 3: 0.2484}
    for sc, g in mr.groupby("radiologist_score"):
        sd_all, sd_m = float(g["skull_pct"].std(ddof=1)), float(g.loc[~g["mismatch"], "skull_pct"].std(ddof=1))
        ok = abs(sd_all - anchors[sc]) < TOL
        rows.append(dict(dataset=f"MR-ART score {sc}", run_folder=str(Path(mrart_tsv).parent), n_fits=len(g), n_unstable=np.nan,
                         n_consistent_wrong=np.nan, n_mismatch=int(g["mismatch"].sum()), n_unstable_or_mismatch=np.nan,
                         sd_all=sd_all, sd_without_unstable=np.nan, sd_without_mismatch=sd_m if ok else np.nan,
                         reported_sd=anchors[sc], reproduced=ok, reported_sd_without_unstable=np.nan,
                         reproduced_without_unstable=np.nan, largest_sd_change_pts=abs(sd_m - sd_all) if ok else np.nan,
                         notes="SD of skull change per score; no 3-seed flag saved (unstable = NA); brain = brain_mask_pct; "
                               "motion changes the brain estimate for real, so mismatch is not only registration failure"))
    mf = mr.rename(columns={"sid": "key"})
    flags.append(per_fit("MR-ART", mf))

    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "registration_failures.tsv", sep="\t", index=False, float_format="%.4f")
    pf = pd.concat(flags, ignore_index=True)
    pf.to_csv(out_dir / "per_fit_flags.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40)
    print(tab.drop(columns=["run_folder", "notes"]).round(4).to_string(index=False))
    print(len(pf), "per-fit rows")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
