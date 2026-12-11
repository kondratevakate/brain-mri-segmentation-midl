"""Validate the unified long table against the tables the paper uses, and write scan-level flags.

Checks (each prints max |difference| and the number of matched scans; aggregates only, no SRPBS IDs):
  1. ON-Harmony  unified FastSurfer voxel-count composites vs contrast_offset_onharmony_v3_figfix/contrast_volumes.tsv
  2. MR-ART      unified partial-volume label sums vs summary_v4_flags14/volumes_wide.tsv (the paper's motion table)
  3. ds004332    unified partial-volume labels vs gpu_l4_full/volumes_ds004332.csv
  4. SIMON, MyConnectome: placebo_exposures_v1/scans.tsv vs the unified FastSurfer 2.5.3 rows, both ventricle recipes
  5. SRPBS       unified FastSurfer voxel-count composites vs contrast_offset_srpbs_v1/contrast_volumes.tsv, and the
                 95-scan set from analysis/identical_images.drop_identical_images (the paper's rule)
Writes <table folder>/validation.tsv and scan_flags.tsv (one row per dataset x scan_key; SRPBS keys inside: file only).

usage:
    python -I validate_unified.py --table <folder with unified_volumes_long.parquet> --analysis <repo analysis dir>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PRJ = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
NI = Path("C:/Projects/data/datasets/neuroimaging")
SIX = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter"]
RES: list[dict] = []


def report(check: str, structure: str, a: pd.Series, b: pd.Series, unit: str = "ml") -> None:
    d = (a - b).abs()
    rel = (100 * (a / b - 1)).abs()
    RES.append({"check": check, "structure": structure, "n_matched": int(d.notna().sum()),
                "max_abs_diff": float(d.max()), "max_abs_diff_pct": float(rel.max()), "unit": unit})
    print(f"{check:28s} {structure:30s} n={int(d.notna().sum()):4d} max|diff|={d.max():.5f} {unit} "
          f"({rel.max():.4f} %)", flush=True)


def wide(df: pd.DataFrame, ds: str, seg: str, value: str) -> pd.DataFrame:
    s = df[(df.dataset == ds) & (df.segmenter == seg) & (df.level == "composite")]
    return s.pivot_table(index="scan_key", columns="structure", values=value, aggfunc="first")


def key_from_lab(p: str) -> str:
    m = re.search(r"out/([^/\\]+)/mri", p.replace("\\", "/"))
    if m:
        return m.group(1)
    return Path(p).name.replace("_aparcDKT+aseg.mgz", "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--analysis", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.analysis))
    import identical_images as ii  # the paper's rule, imported, not re-implemented

    df = pd.read_parquet(a.table / "unified_volumes_long.parquet")

    # 1. ON-Harmony
    c = pd.read_csv(PRJ / "contrast_offset_onharmony_v3_figfix_20261207/contrast_volumes.tsv", sep="\t")
    c["scan_key"] = c.lab.map(key_from_lab)
    u = wide(df, "ON-Harmony", "fastsurfer", "volume_ml")
    m = c.set_index("scan_key").join(u, how="inner")
    for s in SIX:
        report("ON-H vs contrast_volumes", s, m[s], m[f"{s}_ml"])
    report("ON-H vs contrast_volumes", "lat_vent incl inferior horn", m["lateral_ventricles_incl_inf"],
           m["lateral_ventricles_ml"])
    report("ON-H vs contrast_volumes", "lat_vent without inferior horn", m["lateral_ventricles"],
           m["lateral_ventricles_ml"])

    # 2. MR-ART (paper reads Volume_mm3, i.e. partial-volume)
    w = pd.read_csv(NI / "mr-art-ds004173/1.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/"
                         "summary_v4_flags14_20261208/volumes_wide.tsv", sep="\t").set_index("sid")
    u = wide(df, "MR-ART", "fastsurfer", "volume_pv_ml")
    m = w.join(u, how="inner")
    for s, t in (("thalamus", "Thalamus"), ("hippocampus", "Hippocampus"), ("amygdala", "Amygdala"),
                 ("white_matter", "Cerebral white matter"), ("cortex", "Cerebral cortex (DKT sum)"),
                 ("lateral_ventricles_incl_inf", "Lateral ventricles")):
        report("MR-ART vs volumes_wide (PV)", s, m[s], m[t])
    RES.append({"check": "MR-ART scans", "structure": "", "n_matched": len(m), "max_abs_diff": len(w) - len(m),
                "max_abs_diff_pct": np.nan, "unit": "paper scans not in unified table"})

    # 3. ds004332 (csv in mm3, PV)
    v = pd.read_csv(PRJ / "ds004332-fastsurfer-gpu-t4-v1-20261208/gpu_l4_full/volumes_ds004332.csv").set_index("sid")
    lab = df[(df.dataset == "ds004332") & (df.level == "label")].pivot_table(
        index="scan_key", columns="structure", values="volume_pv_ml", aggfunc="first")
    m = v.join(lab, how="inner", rsuffix="_u")
    for s in ("Left-Hippocampus", "Right-Thalamus", "Left-Lateral-Ventricle"):
        report("ds004332 vs csv (PV)", s, m[f"{s}_u"], m[s] / 1000.0)

    # 4. placebo scans.tsv vs unified FastSurfer 2.5.3
    sc = pd.read_csv(PRJ / "placebo_exposures_v1/scans.tsv", sep="\t")
    # SIMON: scans.tsv keys (ses-XXX_run-1) are not FastSurfer 2.5.3 keys (ses-XXX_orig); join by session instead.
    # The paper rows are the earlier FastSurfer run (version unrecorded); compare with the 2.5.3 floor run.
    pr = df[(df.dataset == "SIMON") & (df.segmenter == "fastsurfer_paper_rq1") & (df.level == "composite")]
    pr = pr.pivot_table(index="session", columns="structure", values="volume_ml", aggfunc="first")
    fl = df[(df.dataset == "SIMON") & (df.segmenter == "fastsurfer") & (df.level == "composite")
            & (df.augmentation == "none") & df.label_file.astype(str).str.contains("floor-fastsurfer")]
    for val in ("volume_ml", "volume_pv_ml"):
        u = fl.pivot_table(index="session", columns="structure", values=val, aggfunc="first")
        m = pr.join(u, how="inner", rsuffix="_u")
        for s in SIX:
            report(f"SIMON paper run vs FS2.5.3 {val}", s, m[f"{s}_u"], m[s])
        report(f"SIMON paper run vs FS2.5.3 {val}", "lat_vent incl inf", m["lateral_ventricles_incl_inf"],
               m["lateral_ventricles"])
    for ds, keyf in (("MyConnectome", lambda k: f"sub-01_{k}"),):
        t = sc[sc.dataset == ds].copy()
        t["scan_key"] = t.key.map(keyf)
        for val in ("volume_ml", "volume_pv_ml"):
            u = wide(df, ds, "fastsurfer", val)
            m = t.set_index("scan_key").join(u, how="inner", rsuffix="_u")
            if not len(m):
                RES.append({"check": f"{ds} scans.tsv vs FS2.5.3 {val}", "structure": "", "n_matched": 0,
                            "max_abs_diff": np.nan, "max_abs_diff_pct": np.nan, "unit": "no key match"})
                print(f"{ds}: no key match between scans.tsv and unified FastSurfer rows", flush=True)
                continue
            for s in SIX:
                report(f"{ds} scans.tsv vs FS2.5.3 {val}", s, m[f"{s}_u"], m[s])
            report(f"{ds} scans.tsv vs FS2.5.3 {val}", "lat_vent incl inf", m["lateral_ventricles_incl_inf"],
                   m["lateral_ventricles"])
            report(f"{ds} scans.tsv vs FS2.5.3 {val}", "lat_vent without inf", m["lateral_ventricles_u"],
                   m["lateral_ventricles"])

    # 5. SRPBS (restricted: aggregates only)
    cs = pd.read_csv(PRJ / "contrast_offset_srpbs_v1/contrast_volumes.tsv", sep="\t")
    cs["scan_key"] = cs.lab.map(key_from_lab)
    kept, n = ii.drop_identical_images(cs, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
    print(f"SRPBS identical-image rule: {len(cs)} rows -> kept {n['kept']} "
          f"(shared {n['shared_between_people']}, repeated {n['repeated_copies']}); paper constant "
          f"{ii.SRPBS_SCANS_AFTER_RULE}", flush=True)
    RES.append({"check": "SRPBS 95-scan rule", "structure": "", "n_matched": n["kept"],
                "max_abs_diff": n["kept"] - ii.SRPBS_SCANS_AFTER_RULE, "max_abs_diff_pct": np.nan,
                "unit": "kept minus paper constant"})
    u = wide(df, "SRPBS", "fastsurfer", "volume_ml")
    m = cs.set_index("scan_key").join(u, how="inner")
    for s in SIX:
        report("SRPBS vs contrast_volumes", s, m[s], m[f"{s}_ml"])
    report("SRPBS vs contrast_volumes", "lat_vent incl inferior horn", m["lateral_ventricles_incl_inf"],
           m["lateral_ventricles_ml"])

    # scan-level flags
    scans = df.drop_duplicates(["dataset", "scan_key", "segmenter"])[
        [c for c in ("dataset", "scan_key", "segmenter", "acq_type", "vox_z_mm", "vox_x_mm", "matrix_z",
                     "flag_segmentation_failure", "flag_status", "skull_unstable") if c in df.columns]].copy()
    vmax = scans[["vox_x_mm", "vox_z_mm"]].max(axis=1)
    scans["flag_not_volumetric_t1"] = (scans.get("acq_type").astype(str).eq("2D") | (vmax > 3.0)
                                       | (scans.matrix_z.fillna(999) < 40))
    kept_keys = set(kept.scan_key)
    srp = scans.dataset.eq("SRPBS")
    scans["srpbs_in_paper_95"] = np.where(srp, scans.scan_key.isin(kept_keys), np.nan)
    scans.to_csv(a.table / "scan_flags.tsv", sep="\t", index=False)
    pd.DataFrame(RES).to_csv(a.table / "validation.tsv", sep="\t", index=False)
    print("not-volumetric scans by dataset:", scans[scans.flag_not_volumetric_t1].groupby("dataset").size().to_dict())
    print("SRPBS FastSurfer scans in the paper's 95:", int(scans[srp & scans.segmenter.eq("fastsurfer")]
                                                         .srpbs_in_paper_95.astype(bool).sum()))


if __name__ == "__main__":
    main()
