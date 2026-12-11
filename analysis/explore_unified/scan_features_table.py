"""Per-scan features that come from table_v2 and the BIDS sidecars, not from the image (exploratory, explore 4).

One row per scan_key, non-SRPBS by default (SRPBS only with --include-srpbs, never printed). Families:
  subject      age, sex
  acquisition  vendor, normalised model, field, TR/TE/TI/flip, bandwidth, acceleration, coil, coil channels,
               software version and a within-vendor software ordinal (parsed from the version string; release
               dates NOT verified), geometry (voxel size, anisotropy, matrix, FOV, orientation), native file type
  novelty      scanner model first-introduction year: only from a verified table passed with --intro-years
               (columns model_norm, intro_year, source); otherwise empty
  design       condition, motion condition, radiologist motion score, test-retest block id and size,
               repeat index, scan order within the session (from AcquisitionTime), time of day,
               days since the subject's first scan (SIMON, acq_date)
  metrology    skull-cap scale (gradient-calibration proxy) and its stability flags, registration metric
  segmentation FastSurfer PV-vs-voxel-count gap per structure; across-segmenter SD of log volume per structure
               where a scan has >= 4 tools (SIMON); icv_seg_sd = SD of log intracranial volume across tools that
               report one (eTIV / tiv_seg; brain masks excluded), >= 3 tools (explore 6)
  defacing     defaced_method per dataset, only from a sourced tsv passed with --defacing (dataset, defaced_method,
               source); otherwise empty (explore 6)

usage: python -I scan_features_table.py --table <table_v2 parquet> --out <tsv> [--intro-years tsv] [--defacing tsv]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CORE = ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "cortex", "white_matter",
        "lateral_ventricles_incl_inf"]
ICV_STRUCTS = ["eTIV", "tiv_seg"]  # intracranial volume as reported by the tool; brain masks are not ICV


def model_norm(m: str) -> str:
    if not isinstance(m, str) or not m:
        return ""
    s = m.lower().replace("_", " ")
    for pre in ("siemens ", "philips ", "ge ", "magnetom "):
        s = s.replace(pre, "")
    s = s.replace("discovery ", "")
    return re.sub(r"\s+", " ", s).strip()


def sw_ordinal(vendor: str, sw: str) -> float:
    """Within-vendor ordinal parsed from the version string. Heuristic, release dates not verified."""
    if not isinstance(sw, str) or not sw:
        return np.nan
    s = sw.replace("_", " ")
    if vendor == "siemens":
        m = re.search(r"\b(XA|[A-E])\s?(\d{2})", s)
        if not m:
            return np.nan
        letter = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "XA": 6}[m.group(1)]
        return letter * 100 + int(m.group(2))
    if vendor == "ge":
        m = re.search(r"(DV|PX|RX|HD|MR)(\d{2}(?:\.\d)?)", s)
        return float(m.group(2)) if m else np.nan
    if vendor == "philips":
        m = re.match(r"(\d+)\.(\d+)\.(\d+)", s)
        return int(m.group(1)) * 100 + int(m.group(2)) * 10 + int(m.group(3)) if m else np.nan
    return np.nan


def coil_channels(c: str) -> float:
    """Channel count only where the coil name states it (HeadMatrix and 'H' are left empty)."""
    if not isinstance(c, str):
        return np.nan
    m = re.search(r"(\d+)", c)
    return float(m.group(1)) if m else np.nan


def acq_time_h(sidecar: str) -> float:
    try:
        t = json.loads(Path(sidecar).read_text(encoding="utf-8")).get("AcquisitionTime")
        hh, mm, ss = str(t).split(":")[:3]
        return int(hh) + int(mm) / 60 + float(ss) / 3600
    except Exception:  # noqa: BLE001
        return np.nan


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--intro-years", type=Path)
    p.add_argument("--defacing", type=Path)
    p.add_argument("--include-srpbs", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit("output exists")
    d = pd.read_parquet(a.table)
    if not a.include_srpbs:
        d = d[d.dataset != "SRPBS"]
    first = (d.sort_values("segmenter").groupby("scan_key", as_index=False).first())
    keep = ["dataset", "scan_key", "subject", "session", "run", "site", "scanner_code", "condition",
            "motion_condition", "motion_score", "age", "sex", "vendor_norm", "scanner_model", "field_T", "tr_s",
            "te_s", "ti_s", "flip_deg", "pixel_bw_hz", "accel_inplane", "acq_type", "coil", "sequence_name",
            "scanner_software", "vox_x_mm", "vox_y_mm", "vox_z_mm", "voxel_vol_mm3", "anisotropy", "matrix_x",
            "matrix_y", "matrix_z", "fov_x_mm", "fov_y_mm", "fov_z_mm", "orientation", "geometry_source",
            "skull_cap_scale", "skull_cap_scale_volume_pct", "skull_unstable", "skull_visibly_broken",
            "registration_metric", "acq_date", "sidecar", "flag_not_volumetric_t1", "flag_zero_core_structure",
            "flag_segmentation_failure"]
    s = first[[c for c in keep if c in first.columns]].copy()
    s["model_norm"] = s.scanner_model.map(model_norm)
    s["sw_ordinal_within_vendor"] = [sw_ordinal(v, w) for v, w in zip(s.vendor_norm, s.scanner_software)]
    s["coil_channels"] = s.coil.map(coil_channels)
    s["ti_over_tr"] = s.ti_s / s.tr_s.where(s.tr_s > 0.1)
    s["age_missing"] = s.age.isna().astype(int)
    # novelty: verified introduction years only
    if a.intro_years and a.intro_years.exists():
        iy = pd.read_csv(a.intro_years, sep="\t")
        s = s.merge(iy[["model_norm", "intro_year"]], on="model_norm", how="left")
    else:
        s["intro_year"] = np.nan
    # design: test-retest blocks
    s["block_id"] = s.dataset + "|" + s.subject.astype(str) + "|" + s.scanner_code.fillna("").astype(str) + "|" \
        + s.session.fillna("").astype(str)
    s["block_size"] = s.groupby("block_id").scan_key.transform("size")
    s["scans_per_subject"] = s.groupby(["dataset", "subject"]).scan_key.transform("size")
    s["time_of_day_h"] = [acq_time_h(x) if isinstance(x, str) and x else np.nan for x in s.sidecar]
    s["order_in_block"] = s.groupby("block_id").time_of_day_h.rank(method="first")
    s["order_in_subject_day"] = s.groupby(["dataset", "subject"]).time_of_day_h.rank(method="first")
    dt = pd.to_datetime(s.acq_date, errors="coerce")
    s["acq_year"] = dt.dt.year
    s["days_since_first_scan"] = (dt - dt.groupby([s.dataset, s.subject]).transform("min")).dt.days
    if "intro_year" in s:
        s["scanner_age_at_scan_y"] = s.acq_year - s.intro_year  # lower bound on unit age; acq_year mostly SIMON
    # segmentation-derived from the table
    core = d[d.structure.isin(CORE)]
    fs = core[core.segmenter == "fastsurfer"]
    gap = (fs.volume_pv_ml / fs.volume_ml - 1).groupby([fs.scan_key, fs.structure]).first().unstack()
    gap.columns = [f"pv_gap_{c}" for c in gap.columns]
    s = s.merge(gap, left_on="scan_key", right_index=True, how="left")
    c2 = core[(core.augmentation.isin(["none", "r0"])) & (core.volume_ml > 0)]
    c2 = c2.assign(lv=np.log(c2.volume_ml))
    g = c2.groupby(["scan_key", "structure"])
    sd = g.lv.std().where(g.segmenter.nunique() >= 4).unstack()
    sd.columns = [f"seg_sd_{c}" for c in sd.columns]
    nseg = c2.groupby("scan_key").segmenter.nunique().rename("n_segmenters")
    s = s.merge(sd, left_on="scan_key", right_index=True, how="left").merge(nseg, left_on="scan_key",
                                                                            right_index=True, how="left")
    icv = d[d.structure.isin(ICV_STRUCTS) & d.augmentation.isin(["none", "r0"]) & (d.volume_ml > 0)]
    icv = icv.assign(lv=np.log(icv.volume_ml)).groupby(["scan_key", "segmenter"]).lv.first().groupby("scan_key")
    icv_sd = icv.std().where(icv.count() >= 3).rename("icv_seg_sd")
    s = s.merge(icv_sd, left_on="scan_key", right_index=True, how="left")
    if a.defacing and a.defacing.exists():
        dm = pd.read_csv(a.defacing, sep="\t")[["dataset", "defaced_method"]]
        s = s.merge(dm, on="dataset", how="left")
    else:
        s["defaced_method"] = ""
    s = s.drop(columns=["sidecar"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(a.out, sep="\t", index=False)
    print(f"wrote {len(s)} rows x {s.shape[1]} columns; datasets: {s.dataset.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
