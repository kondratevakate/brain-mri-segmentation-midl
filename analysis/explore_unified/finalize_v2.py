"""table_v2: the v1 long table with provenance fixes, metadata joins and scan flags. v1 is left untouched.

Changes against table_v1 (each found by validate_unified.py or by reading the source tables):
  1. source_table: which file every row came from (stats file, label map, csv, or a summary table).
  2. value_definition: what volume_ml holds in that row.
       label_voxel_count   voxels of the label map x voxel volume (FastSurfer rows of the builder, incl. SRPBS)
       tool_stats_file     the tool's own stats/csv value as written by fig2_extract.py (FreeSurfer-style stats are
                           partial-volume corrected); NOT comparable 1:1 with label_voxel_count. SRPBS fs8 rows
                           are aseg.stats Volume_mm3, and their cortex is the surface-based CortexVol measure
       synthseg_csv        SynthSeg --vol output (M4Raw)
       paper_scans_tsv     placebo_exposures_v1/scans.tsv values used by the paper's RQ1/RQ2
  3. SIMON FastSurfer: the fig2 summary table re-read the same floor-run stats files that the builder also read from
     the label maps. Those duplicate rows (same scan_key) are dropped; the fig2 rows of the other 11 SIMON sessions stay,
     marked tool_stats_file. Check: on the 54 duplicated scan x structure pairs the fig2 value equals the builder's
     volume_pv_ml within 0.32 % (white matter) and 0.11 % elsewhere, while it differs from volume_ml by up to 17 %.
  4. SIMON scanner metadata: copied to every segmenter row of a session from (a) the FastSurfer rows of that session
     (BIDS sidecar fields) and (b) placebo_exposures_v1/scans.tsv (scanner, site, date, software).
  5. participants.tsv age and sex where the dataset ships one (MR-ART, Maclaren, ON-Harmony, ds004332).
  6. scan flags from table_v1/scan_flags.tsv (not-volumetric T1, SRPBS paper-95 membership).

SRPBS: no IDs are printed; only counts.

usage: python -I finalize_v2.py --v1 <table_v1 folder> --out <table_v2 folder>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRJ = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
NI = Path("C:/Projects/data/datasets/neuroimaging")
PARTICIPANTS = {
    "MR-ART": NI / "mr-art-ds004173/1.0.2/raw/participants.tsv",
    "Maclaren": NI / "maclaren-test-retest-ds000239/00001/raw/participants.tsv",
    "ON-Harmony": NI / "on-harmony-ds004712/2.0.1/raw/participants.tsv",
    "ds004332": NI / "pmc-motion-ds004332/1.3.0/raw/participants.tsv",
}
SESSION_META = ["vendor", "vendor_norm", "scanner_model", "field_T", "tr_s", "te_s", "ti_s", "flip_deg",
                "pixel_bw_hz", "scanner_software", "accel_inplane", "acq_type", "station", "institution", "coil",
                "vox_x_mm", "vox_y_mm", "vox_z_mm", "voxel_vol_mm3", "anisotropy", "acq_date", "site"]


def source_table(lf: pd.Series) -> pd.Series:
    s = lf.astype(str).str.replace("\\", "/", regex=False)
    out = np.select([s.str.endswith(".mgz"), s.str.endswith(".stats"), s.str.endswith(".csv"),
                     s.str.contains("fig2_segmenters"), s.str.contains("scans.tsv")],
                    ["label_map", "stats_file", "csv", "fig2_segmenters_simon_v1/v2", "placebo_exposures_v1/scans.tsv"],
                    default="other")
    return pd.Series(out, index=lf.index)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v1", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = pd.read_parquet(a.v1 / "unified_volumes_long.parquet")
    n0 = len(df)
    df["source_table"] = source_table(df.label_file)

    # 3. SIMON FastSurfer duplicates
    simon_fs = (df.dataset == "SIMON") & (df.segmenter == "fastsurfer")
    floor_keys = set(df.loc[simon_fs & (df.source_table == "stats_file"), "scan_key"])
    dup = simon_fs & (df.source_table == "fig2_segmenters_simon_v1/v2") & df.scan_key.isin(floor_keys)
    df = df[~dup].copy()
    print(f"SIMON FastSurfer: dropped {int(dup.sum())} fig2 rows that duplicate floor-run scans "
          f"({len(floor_keys)} scan keys)", flush=True)

    # 2. value definition
    df["value_definition"] = np.select(
        [df.source_table.isin(["stats_file", "label_map"]) & (df.segmenter != "fs8"),
         (df.dataset == "SRPBS") & (df.segmenter == "fs8"),
         df.source_table.eq("fig2_segmenters_simon_v1/v2"),
         df.dataset.eq("M4Raw"),
         df.source_table.eq("placebo_exposures_v1/scans.tsv")],
        ["label_voxel_count", "tool_stats_file", "tool_stats_file", "synthseg_csv", "paper_scans_tsv"],
        default="unknown")

    # 4. SIMON session metadata
    sim = df.dataset == "SIMON"
    have = df[sim & df.vendor.notna()].drop_duplicates("session").set_index("session")
    cols = [c for c in SESSION_META if c in df.columns]
    for c in cols:
        fill = df.loc[sim, "session"].map(have[c]) if c in have.columns else None
        if fill is not None:
            df.loc[sim, c] = df.loc[sim, c].where(df.loc[sim, c].notna(), fill)
    sc = pd.read_csv(PRJ / "placebo_exposures_v1/scans.tsv", sep="\t")
    sc = sc[sc.dataset == "SIMON"].drop_duplicates("session").set_index("session")
    for c, src in (("scanner_model", "scanner"), ("site", "site"), ("acq_date", "date"),
                   ("scanner_software", "software"), ("scanner_device", "device")):
        df.loc[sim, c] = df.loc[sim, c].where(df.loc[sim, c].notna() & (df.loc[sim, c].astype(str) != ""),
                                              df.loc[sim, "session"].map(sc[src]))
    df.loc[sim, "vendor_norm"] = df.loc[sim, "vendor_norm"].where(
        df.loc[sim, "vendor_norm"].notna(), df.loc[sim, "scanner_model"].astype(str).str.split().str[0].str.lower())
    df["vendor_norm"] = df.vendor_norm.astype(str).str.lower().replace({"nan": np.nan, "none": np.nan, "": np.nan})
    print("SIMON rows with scanner_model:", round(float(df.loc[sim, "scanner_model"].notna().mean()), 3),
          "field_T:", round(float(df.loc[sim, "field_T"].notna().mean()), 3), flush=True)

    # 5. participants
    df["age"], df["sex"] = np.nan, ""
    for ds, f in PARTICIPANTS.items():
        t = pd.read_csv(f, sep="\t").rename(columns={"gender": "sex"}).set_index("participant_id")
        m = df.dataset == ds
        df.loc[m, "age"] = df.loc[m, "subject"].map(t["age"]).astype(float)
        df.loc[m, "sex"] = df.loc[m, "subject"].map(t["sex"]).fillna("")
        print(f"participants {ds}: age for {df.loc[m, 'age'].notna().mean():.2f} of rows", flush=True)

    # 6. scan flags
    fl = pd.read_csv(a.v1 / "scan_flags.tsv", sep="\t")
    fl = fl[["dataset", "scan_key", "segmenter", "flag_not_volumetric_t1", "srpbs_in_paper_95"]]
    df = df.merge(fl.drop_duplicates(["dataset", "scan_key", "segmenter"]),
                  on=["dataset", "scan_key", "segmenter"], how="left")
    assert len(df) == n0 - int(dup.sum()), "row count changed in the flag join"

    # 7. zero-volume subcortical/cortical/WM composite = failed segmentation (e.g. one ds004332 scan, which the paper's csv has as NaN)
    core = df[(df.level == "composite") & df.structure.isin(
        ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "white_matter", "cortex"])]
    bad = core[core.volume_ml.fillna(1) <= 0].groupby(["dataset", "scan_key", "segmenter"]).size().index
    key3 = pd.MultiIndex.from_frame(df[["dataset", "scan_key", "segmenter"]])
    df["flag_zero_core_structure"] = key3.isin(bad)
    print("scans with a zero-volume core structure, by dataset x segmenter:",
          pd.Series([b[0] + "/" + b[2] for b in bad]).value_counts().to_dict(), flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out / "unified_volumes_long.parquet", index=False)
    cov = (df[df.level == "composite"].groupby(["dataset", "segmenter", "value_definition"])
           .agg(scans=("scan_key", "nunique"), rows=("scan_key", "size")).reset_index())
    cov.to_csv(a.out / "coverage_by_dataset_segmenter.tsv", sep="\t", index=False)
    print(cov.to_string(index=False), flush=True)
    print(f"rows: v1 {n0} -> v2 {len(df)}", flush=True)


if __name__ == "__main__":
    main()
