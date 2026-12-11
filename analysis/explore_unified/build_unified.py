"""Build one long-format table of every brain-structure volume measured for the MIDL 2027 discrepancy study.

Exploratory, separate from the paper. Reads existing segmentation outputs (read only) and writes a NEW folder.
One row = dataset x subject x session x run/condition x segmenter x structure, with acquisition metadata
(vendor, model, field, TR/TE/TI/flip, native voxel size, matrix, orientation) and, where it exists, the skull
scale of the rigid-reference fit and its stability flag.

Restricted data: SRPBS (data/AGENTS.md rule 3). SRPBS rows are written to the output files only; this script
prints aggregate counts, never subject identifiers or values.

usage:
    python -I build_unified.py --out <new folder>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

DATA = Path("C:/Projects/data")
NI = DATA / "datasets/neuroimaging"
PRJ = DATA / "projects/brain-mri-segmentation-midl"

FS_OUT = {  # FastSurfer 2.5.3 seg-only output folders (one subfolder per scan, stats/aseg+DKT.stats present)
    "ON-Harmony": NI / "on-harmony-ds004712/2.0.1/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/out",
    "MyConnectome": NI / "myconnectome-ds000031/2.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/out",
    "MR-ART": NI / "mr-art-ds004173/1.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/out",
    "ds004332": PRJ / "ds004332-fastsurfer-gpu-t4-v1-20261208/gpu_l4_full/out",
    "Maclaren": PRJ / "maclaren-fastsurfer-gpu-l4-v1-20261209/out",
    "THP": PRJ / "thp-fastsurfer-gpu-v1-20261208",
    "SIMON": PRJ / "floor-fastsurfer-simon-20261130/out",
}
RAW = {
    "ON-Harmony": NI / "on-harmony-ds004712/2.0.1/raw",
    "MyConnectome": NI / "myconnectome-ds000031/2.0.2/raw",
    "MR-ART": NI / "mr-art-ds004173/1.0.2/raw",
    "ds004332": NI / "pmc-motion-ds004332/1.3.0/raw",
    "Maclaren": NI / "maclaren-test-retest-ds000239/00001/raw",
    "THP": NI / "traveling-human-phantom-ds000206/1.0.0/raw",
    "SIMON": DATA / "brain_images/SIMON_data/SIMON_BIDS",
}
SRPBS_FS = NI / "srpbs-traveling-subjects/version-unverified/derived/fastsurfer-bucket-20251210-version-unverified/files"
SRPBS_FS8 = NI / "srpbs-traveling-subjects/version-unverified/derived/freesurfer8-bucket-version-unverified/stats_only/freesurfer"
M4RAW_SS = NI / "m4raw/1.6/derived/t1_nifti_avg_v1_synthseg_v1/out_ss"
M4RAW_NII = NI / "m4raw/1.6/derived/t1_nifti_avg_v1"

# Composite structures used in the paper (recipe of budget_covariance / rq4_onh). The lateral ventricles are kept
# in two variants because the paper's tables differ by analysis (see data dictionary).
COMPOSITES = {
    "hippocampus": ["Left-Hippocampus", "Right-Hippocampus"],
    "amygdala": ["Left-Amygdala", "Right-Amygdala"],
    "thalamus": ["Left-Thalamus", "Right-Thalamus", "Left-Thalamus-Proper", "Right-Thalamus-Proper"],
    "white_matter": ["Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter"],
    "lateral_ventricles": ["Left-Lateral-Ventricle", "Right-Lateral-Ventricle"],
    "lateral_ventricles_incl_inf": ["Left-Lateral-Ventricle", "Right-Lateral-Ventricle",
                                    "Left-Inf-Lat-Vent", "Right-Inf-Lat-Vent"],
    "caudate": ["Left-Caudate", "Right-Caudate"],
    "putamen": ["Left-Putamen", "Right-Putamen"],
    "pallidum": ["Left-Pallidum", "Right-Pallidum"],
}
SIDECAR_KEYS = {"Manufacturer": "vendor", "ManufacturersModelName": "scanner_model",
                "MagneticFieldStrength": "field_T", "RepetitionTime": "tr_s", "EchoTime": "te_s",
                "InversionTime": "ti_s", "FlipAngle": "flip_deg", "PixelBandwidth": "pixel_bw_hz",
                "SoftwareVersions": "scanner_software", "ReceiveCoilName": "coil",
                "ParallelReductionFactorInPlane": "accel_inplane", "MRAcquisitionType": "acq_type",
                "PulseSequenceType": "sequence_type", "SequenceName": "sequence_name",
                "StationName": "station", "InstitutionName": "institution",
                "AcquisitionDate": "acq_date"}


# ----------------------------------------------------------------------------- parsers

class StatsFileError(ValueError):
    """A .stats file that cannot be parsed. The message never carries the path (SRPBS paths hold IDs)."""


def read_stats(p: Path) -> tuple[pd.DataFrame, dict]:
    """FreeSurfer-style .stats -> (rows: name, nvox, vol_mm3, norm_mean, norm_sd; measures dict in mm3)."""
    rows, meas, cols = [], {}, None
    text = p.read_text()
    if not text.strip():
        raise StatsFileError("empty stats file (0 bytes or whitespace only)")
    for line in text.splitlines():
        if line.startswith("# Measure"):
            parts = [x.strip() for x in line[len("# Measure"):].split(",")]
            try:
                meas[parts[1]] = float(parts[3])
            except (IndexError, ValueError):
                pass
        elif line.startswith("# ColHeaders"):
            cols = line.split()[2:]
        elif line and not line.startswith("#"):
            f = line.split()
            r = dict(zip(cols, f))
            rows.append({"label": r["StructName"], "nvox": float(r["NVoxels"]), "vol_mm3": float(r["Volume_mm3"]),
                         "norm_mean": float(r.get("normMean", "nan")), "norm_sd": float(r.get("normStdDev", "nan"))})
    if cols is None:
        raise StatsFileError("no ColHeaders line")
    return pd.DataFrame(rows), meas


def composites(rows: pd.DataFrame, value: str) -> dict[str, float]:
    by = rows.set_index("label")[value]
    out = {}
    for name, labs in COMPOSITES.items():
        hit = [x for x in labs if x in by.index]
        out[name] = float(by[hit].sum()) if hit else np.nan
    ctx = by[[x for x in by.index if x.startswith("ctx-")]]
    out["cortex"] = float(ctx.sum()) if len(ctx) else np.nan
    return out


def geometry(img_path: Path) -> dict:
    """Native geometry from a NIfTI/MGZ header (no voxel data read)."""
    try:
        img = nib.load(str(img_path))
    except Exception as e:  # noqa: BLE001 - recorded, not hidden
        return {"geom_error": f"{type(e).__name__}"}
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    shape = [int(s) for s in img.shape[:3]]
    ax = "".join(nib.aff2axcodes(img.affine))
    return {"vox_x_mm": zooms[0], "vox_y_mm": zooms[1], "vox_z_mm": zooms[2],
            "voxel_vol_mm3": float(np.prod(zooms)), "matrix_x": shape[0], "matrix_y": shape[1],
            "matrix_z": shape[2], "orientation": ax, "fov_x_mm": zooms[0] * shape[0],
            "fov_y_mm": zooms[1] * shape[1], "fov_z_mm": zooms[2] * shape[2],
            "anisotropy": max(zooms) / min(zooms)}


def sidecar(p: Path | None) -> dict:
    if p is None or not p.exists():
        return {"sidecar": ""}
    d = json.loads(p.read_text())
    out = {v: d.get(k) for k, v in SIDECAR_KEYS.items() if k in d}
    out["sidecar"] = str(p)
    return out


def find_sidecar(ds: str, scan: str) -> Path | None:
    raw = RAW.get(ds)
    if raw is None:
        return None
    if ds == "Maclaren":
        return raw / "T1w.json"
    if ds == "SIMON":
        m = re.match(r"(ses-\d+)", scan)
        hits = sorted(raw.glob(f"sub-*/{m.group(1)}/anat/*_run-1_T1w.json")) if m else []
        return hits[0] if hits else None
    sub = scan.split("_")[0]
    hits = [h for h in raw.glob(f"{sub}/**/anat/{scan}_T1w.json") if "derivatives" not in h.parts]
    return hits[0] if hits else None


# ----------------------------------------------------------------------------- scan identity per dataset

def ident(ds: str, scan: str) -> dict:
    d = {"dataset": ds, "scan_key": scan, "subject": scan.split("_")[0], "session": "", "run": "",
         "site": "", "condition": "", "augmentation": "none"}
    if ds == "ON-Harmony":
        ses = scan.split("_ses-")[1]
        d.update(session=ses, site=ses[:3], scanner_code=re.sub(r"\d+$", "", ses), run=re.findall(r"\d+$", ses)[0])
    elif ds == "MyConnectome":
        d.update(session=scan.split("_")[1])
    elif ds == "MR-ART":
        acq = scan.split("_acq-")[1]
        d.update(condition={"standard": "still", "headmotion1": "motion_1", "headmotion2": "motion_2"}.get(acq, acq))
    elif ds == "ds004332":
        m = re.match(r"(sub-\d+)_acq-mprage(pmcon|pmcoff)_rec-(\w+?)_run-(\d+)", scan)
        if m:
            d.update(condition=f"{m.group(2)}_{m.group(3)}", run=m.group(4))
    elif ds == "Maclaren":
        d.update(run=scan.split("_run-")[1])
    elif ds == "THP":
        m = re.match(r"(sub-THP\d+)_ses-THP\d{4}([A-Z]+)(\d+)_run-(\d+)", scan)
        if m:
            d.update(site=m.group(2), session=m.group(3), run=m.group(4))
    elif ds == "SIMON":
        m = re.match(r"(ses-\d+)(?:_(\w+))?", scan)
        d.update(subject="sub-SIMON", session=m.group(1),
                 augmentation={"orig": "none", None: "none"}.get(m.group(2), m.group(2)))
    return d


# ----------------------------------------------------------------------------- collectors

# Stats file names, in order of preference. FastSurfer 2.5.3 seg-only writes aseg+DKT.VINN.stats; some runs also
# have aseg+DKT.stats (identical rows, checked on MR-ART). The MR-ART paper script reads aseg+DKT.VINN.stats.
STATS_NAMES = ("aseg+DKT.stats", "aseg+DKT.VINN.stats")
# Extra output folders that belong to the same run (MR-ART: one scan re-run without the CC module).
FS_EXTRA = {"MR-ART": [NI / "mr-art-ds004173/1.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/out_nocc"]}


def native_image(ds: str, scan: str, sd: Path) -> tuple[Path | None, str]:
    """Native (pre-conform) image for geometry: orig/001.mgz if kept, else the raw NIfTI next to the sidecar."""
    o = sd / "mri/orig/001.mgz"
    if o.exists():
        return o, "orig/001.mgz"
    sc = find_sidecar(ds, scan)
    if sc is not None and ds not in ("Maclaren", "SIMON"):
        for ext in (".nii.gz", ".nii"):
            nii = sc.with_name(sc.name.replace(".json", ext))
            if nii.exists():
                return nii, "raw NIfTI"
    return None, "none"


def collect_fastsurfer() -> list[dict]:
    recs = []
    for ds, root in FS_OUT.items():
        n_ok = n_missing = 0
        kinds: dict[str, int] = {}
        dirs = [p for r in [root, *FS_EXTRA.get(ds, [])] for p in r.iterdir()
                if p.is_dir() and not p.name.startswith("_")]
        for sd in sorted(dirs, key=lambda p: p.name):
            st = next((sd / "stats" / n for n in STATS_NAMES if (sd / "stats" / n).exists()), None)
            if st is None:
                n_missing += 1
                continue
            kinds[st.name] = kinds.get(st.name, 0) + 1
            rows, meas = read_stats(st)
            base = ident(ds, sd.name)
            nat, nat_src = native_image(ds, sd.name, sd)
            g = geometry(nat) if nat is not None else {"geom_error": "no native image found"}
            conf = geometry(sd / "mri/orig.mgz")
            base.update(g)
            base["geometry_source"] = nat_src
            base["conformed_vox_mm"] = conf.get("vox_x_mm")
            base.update(sidecar(find_sidecar(ds, sd.name)))
            base.update(segmenter="fastsurfer", segmenter_version="2.5.3 seg-only", label_file=str(st),
                        stats_file=st.name, fs_out_folder=sd.parent.name)
            vc = composites(rows, "nvox")
            vp = composites(rows, "vol_mm3")
            nm = composites(rows.assign(w=rows.norm_mean * rows.nvox), "w")
            cvox = float(base["conformed_vox_mm"] or 1.0) ** 3
            for s in vc:
                recs.append({**base, "structure": s, "level": "composite",
                             "volume_ml": vc[s] * cvox / 1000.0, "volume_pv_ml": vp[s] / 1000.0,
                             "norm_mean": nm[s] / vc[s] if vc[s] else np.nan})
            for _, r in rows.iterrows():
                recs.append({**base, "structure": r["label"], "level": "label",
                             "volume_ml": r["nvox"] * cvox / 1000.0, "volume_pv_ml": r["vol_mm3"] / 1000.0,
                             "norm_mean": r["norm_mean"], "norm_sd": r["norm_sd"]})
            for k in ("eTIV", "BrainSegVol", "MaskVol"):
                if k in meas:
                    recs.append({**base, "structure": k, "level": "global", "volume_ml": meas[k] / 1000.0})
            n_ok += 1
        print(f"FastSurfer {ds}: {n_ok} scans, {n_missing} without stats; files {kinds}", flush=True)
    return recs


LUT_FS = None


def lut() -> dict[int, str]:
    """FreeSurfer label id -> name, built from one FastSurfer stats file (SegId column)."""
    global LUT_FS
    if LUT_FS is None:
        st = next(FS_OUT["ON-Harmony"].glob("*/stats/aseg+DKT.stats"))
        m = {}
        for line in st.read_text().splitlines():
            if line and not line.startswith("#"):
                f = line.split()
                m[int(f[1])] = f[4]
        LUT_FS = m
    return LUT_FS


def collect_srpbs() -> list[dict]:
    """SRPBS: FastSurfer label maps (voxel count) and FreeSurfer 8 aseg.stats. Restricted: no printing of IDs."""
    recs, names = [], lut()
    n_fs = 0
    for seg in sorted(SRPBS_FS.glob("*_aparcDKT+aseg.mgz")):
        key = seg.name.replace("_aparcDKT+aseg.mgz", "")
        sub, ses = key.split("_")[:2]
        img = nib.load(str(seg))
        lab = np.asarray(img.dataobj).astype(np.int32)
        vox = float(np.prod(img.header.get_zooms()[:3]))
        bc = np.bincount(lab.ravel())  # faster than np.unique on 256^3 label maps
        ids = np.nonzero(bc)[0]
        rows = pd.DataFrame({"label": [names.get(int(i), f"label_{int(i)}") for i in ids], "nvox": bc[ids]})
        rows = rows[rows.label != "label_0"]
        base = {"dataset": "SRPBS", "scan_key": key, "subject": sub, "session": ses.replace("ses-", ""),
                "site": re.sub(r"^ses-(site)?", "", ses), "condition": "", "augmentation": "none",
                "segmenter": "fastsurfer", "segmenter_version": "unrecorded (bucket 2025-12-10)",
                "label_file": str(seg), "conformed_vox_mm": vox ** (1 / 3)}
        orig = SRPBS_FS / f"{key}_orig.mgz"
        if orig.exists():
            base.update({k: v for k, v in geometry(orig).items()})
            base["geometry_source"] = "conformed orig.mgz (native header not available here)"
        vc = composites(rows, "nvox")
        for s, v in vc.items():
            recs.append({**base, "structure": s, "level": "composite", "volume_ml": v * vox / 1000.0})
        n_fs += 1
    n_fs8, bad = 0, []
    for st in sorted(SRPBS_FS8.glob("*/stats/aseg.stats")):
        key = st.parent.parent.name
        sub, ses = key.split("_")[:2]
        try:
            rows, meas = read_stats(st)
        except StatsFileError as e:  # flagged and skipped; key goes to a restricted file, never to stdout
            bad.append({"scan_key": key, "segmenter": "fs8", "problem": str(e), "bytes": st.stat().st_size})
            continue
        base = {"dataset": "SRPBS", "scan_key": key, "subject": sub, "session": ses.replace("ses-", ""),
                "site": re.sub(r"^ses-(site)?", "", ses), "condition": "", "augmentation": "none",
                "segmenter": "fs8", "segmenter_version": "FreeSurfer 8.0.0 (bucket)", "label_file": str(st)}
        vp = composites(rows, "vol_mm3")
        vp["cortex"] = meas.get("Cortex", np.nan)  # aseg.stats has no ctx- rows; CortexVol measure
        for s, v in vp.items():
            recs.append({**base, "structure": s, "level": "composite", "volume_ml": v / 1000.0,
                         "volume_pv_ml": v / 1000.0})
        n_fs8 += 1
    print(f"SRPBS: FastSurfer {n_fs} label maps, FreeSurfer 8 {n_fs8} stats files, "
          f"{len(bad)} FS8 stats files skipped ({sorted({b['problem'] for b in bad})})", flush=True)
    SRPBS_SKIPPED.extend(bad)
    return recs


SRPBS_SKIPPED: list[dict] = []


def safe_srpbs() -> list[dict]:
    """Run the SRPBS collector so that no traceback (paths carry IDs) can reach stdout or a log."""
    try:
        return collect_srpbs()
    except Exception as e:  # noqa: BLE001 - re-raised without the message, which may hold a path
        raise RuntimeError(f"SRPBS collector failed: {type(e).__name__} (message suppressed: restricted IDs)") from None


SYNTHSEG_COLS = {
    "hippocampus": ["left hippocampus", "right hippocampus"],
    "amygdala": ["left amygdala", "right amygdala"],
    "thalamus": ["left thalamus", "right thalamus"],
    "white_matter": ["left cerebral white matter", "right cerebral white matter"],
    "lateral_ventricles": ["left lateral ventricle", "right lateral ventricle"],
    "lateral_ventricles_incl_inf": ["left lateral ventricle", "right lateral ventricle",
                                    "left inferior lateral ventricle", "right inferior lateral ventricle"],
    "cortex": ["left cerebral cortex", "right cerebral cortex"],
    "caudate": ["left caudate", "right caudate"],
    "putamen": ["left putamen", "right putamen"],
    "pallidum": ["left pallidum", "right pallidum"],
}


def collect_m4raw() -> list[dict]:
    recs = []
    for f in sorted(M4RAW_SS.glob("m4raw*_*_vol.csv")):
        key = f.name.replace("_vol.csv", "")
        sub, rep = key.split("_", 1)
        v = pd.read_csv(f).iloc[0]
        cols = {c.lower().strip(): c for c in v.index}
        base = {"dataset": "M4Raw", "scan_key": key, "subject": sub, "session": "", "run": rep,
                "site": "", "condition": "average" if rep.startswith("mean") else "single",
                "augmentation": "none", "segmenter": "synthseg", "segmenter_version": "SynthSeg (see out_ss)",
                "label_file": str(f), "field_T": 0.3}
        nii = next(iter(M4RAW_NII.rglob(f"{key}*.nii*")), None)
        if nii is not None:
            base.update(geometry(nii))
        for s, labs in SYNTHSEG_COLS.items():
            hit = [cols[x] for x in labs if x in cols]
            recs.append({**base, "structure": s, "level": "composite",
                         "volume_ml": float(v[hit].sum()) / 1000.0 if len(hit) == len(labs) else np.nan})
        if "total intracranial" in cols:
            recs.append({**base, "structure": "TIV", "level": "global",
                         "volume_ml": float(v[cols["total intracranial"]]) / 1000.0})
    print(f"M4Raw SynthSeg: {len({r['scan_key'] for r in recs})} scans", flush=True)
    return recs


SIMON_MEASURE = {"hippocampus": "hippocampus", "amygdala": "amygdala", "thalamus": "thalamus",
                 "cortex_voxel": "cortex", "lat_ventricles": "lateral_ventricles_incl_inf",
                 "lat_ventricles_no_inf": "lateral_ventricles", "cerebral_wm": "white_matter",
                 "cerebral_wm_label": "white_matter_label", "tiv_etiv": "eTIV", "brain_mask": "brain_mask",
                 "skull": "skull", "soft_nonbrain": "soft_nonbrain", "brain_tissue": "brain_tissue"}


def collect_simon_segmenters() -> list[dict]:
    a = pd.read_csv(PRJ / "fig2_segmenters_simon_v1_20261208/volumes_long.tsv", sep="\t")
    b = pd.read_csv(PRJ / "fig2_segmenters_simon_v2_20261208/volumes_v2_extra.tsv", sep="\t")
    d = pd.concat([a, b], ignore_index=True).drop_duplicates(["method", "case", "image", "measure"])
    recs = []
    for _, r in d.iterrows():
        recs.append({"dataset": "SIMON", "scan_key": f"{r['case']}_{r['image']}", "subject": "sub-SIMON",
                     "session": r["session"], "augmentation": "none" if r["image"] == "orig" else r["image"],
                     "segmenter": r["method"], "segmenter_version": "see fig2_segmenters_simon_v1 versions",
                     "label_file": "fig2_segmenters_simon_v1/v2 volumes tables",
                     "structure": SIMON_MEASURE.get(r["measure"], r["measure"]),
                     "level": "composite" if r["measure"] in SIMON_MEASURE else "measure",
                     "volume_ml": float(r["ml"])})
    print(f"SIMON multi-segmenter: {d.method.nunique()} methods, {d.case.nunique()} cases", flush=True)
    return recs


def collect_simon_paper() -> list[dict]:
    """SIMON + MyConnectome volumes used by the paper's RQ1/RQ2 (earlier FastSurfer run, version not recorded)."""
    d = pd.read_csv(PRJ / "placebo_exposures_v1/scans.tsv", sep="\t")
    d = d[d.dataset == "SIMON"]
    recs = []
    for _, r in d.iterrows():
        base = {"dataset": "SIMON", "scan_key": r["key"], "subject": "sub-SIMON", "session": r["session"],
                "site": r["site"], "scanner_model": r["scanner"], "scanner_device": r["device"],
                "acq_date": r["date"], "scanner_software": r["software"], "augmentation": "none",
                "segmenter": "fastsurfer_paper_rq1", "segmenter_version": "unrecorded (paper RQ1/RQ2 labels)",
                "label_file": "placebo_exposures_v1/scans.tsv", "vox_x_mm": r["voxel_mm"]}
        for s in ("hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"):
            recs.append({**base, "structure": s, "level": "composite", "volume_ml": float(r[s])})
    return recs


def collect_skull() -> pd.DataFrame:
    """All per-scan skull fits with the bone_vs_brain.tsv layout (key, reference, skull_cap_scale, unstable)."""
    srcs = {
        "MR-ART": [NI / "mr-art-ds004173/1.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/bone_full_v1/summary/bone_vs_brain_all.tsv"],
        "MyConnectome": [NI / "myconnectome-ds000031/2.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/bone_ref012_v1_20261208/bone_vs_brain.tsv"],
        "ON-Harmony": [PRJ / "onharmony_skull_summary_v1_20261208/skull_cap_all_scans.tsv"],
        "SIMON": [PRJ / "bone_affine_v1/scans_merged.tsv"],
        "THP": sorted((PRJ / "skull_thp_v2_20261210").glob("sub-*/bone_vs_brain.tsv")),
        "Maclaren": sorted((PRJ / "skull_maclaren_v1_20261209").glob("sub-*/bone_vs_brain.tsv")),
        "SRPBS": sorted((PRJ / "skull_srpbs_full_v1_20261209").glob("sub-*/bone_vs_brain.tsv")),
        "M4Raw": sorted((PRJ / "skull_m4raw_full_v1_20261209").glob("*/skull_fit.tsv")),
        "ds004332": sorted((PRJ / "skull_ds004332_v1_20261210/fits").glob("**/*.tsv")),
    }
    out = []
    for ds, files in srcs.items():
        parts = []
        for f in files:
            if not f.exists():
                continue
            t = pd.read_csv(f, sep="\t")
            if "key" not in t.columns and "sid" in t.columns:
                t = t.rename(columns={"sid": "key"})
            if "key" not in t.columns or "skull_cap_scale" not in t.columns:
                continue
            if ds == "M4Raw" and "key" in t.columns:
                pass
            t["skull_source"] = str(f)
            parts.append(t)
        if not parts:
            print(f"skull {ds}: no per-scan table in the expected layout", flush=True)
            continue
        t = pd.concat(parts, ignore_index=True)
        keep = [c for c in ("key", "reference", "skull_cap_scale", "skull_cap_scale_volume_pct", "unstable",
                            "scale_range_3_seeds", "registration_metric", "registration_start",
                            "visibly_broken", "skull_source") if c in t.columns]
        t = t[keep].copy()
        t["dataset"] = ds
        out.append(t)
        print(f"skull {ds}: {len(t)} fits", flush=True)
    s = pd.concat(out, ignore_index=True)
    s = s.rename(columns={"key": "skull_key", "reference": "skull_reference",
                          "unstable": "skull_unstable", "visibly_broken": "skull_visibly_broken"})
    return s


def collect_rq4_reruns() -> list[dict]:
    """RQ4 reruns (ON-Harmony GCP, SRPBS local) once their aggregated volumes_long.tsv exists; else nothing."""
    recs = []
    for ds, folder in (("ON-Harmony", PRJ / "rq4_onharmony_segmenters_v1_20261210"),
                       ("SRPBS", PRJ / "rq4_srpbs_segmenters_v1_20261210")):
        hits = sorted(folder.glob("**/volumes_long.tsv"))
        if not hits:
            print(f"RQ4 rerun {ds}: no aggregated volumes_long.tsv yet (run in progress); not included", flush=True)
            continue
        d = pd.read_csv(hits[0], sep="\t")
        print(f"RQ4 rerun {ds}: {len(d)} rows from {hits[0].name}", flush=True)
        for _, r in d.iterrows():
            recs.append({"dataset": ds, "scan_key": str(r.get("case", r.get("scan", ""))), **{
                "segmenter": r.get("tool", r.get("method")), "structure": r.get("structure", r.get("measure")),
                "volume_ml": r.get("ml", r.get("volume_ml")), "level": "composite",
                "label_file": str(hits[0])}})
    return recs


# ----------------------------------------------------------------------------- joins

def attach_mrart(df: pd.DataFrame) -> pd.DataFrame:
    ch = pd.read_csv(NI / "mr-art-ds004173/1.0.2/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/summary_v4_flags14_20261208/change_long.tsv", sep="\t")
    sc = ch.drop_duplicates("sid")[["sid", "sub", "score", "still_score", "kate_failure"]]
    m = dict(zip(sc.sid, sc.score))
    still = dict(zip(sc["sub"], sc.still_score))
    fail = dict(zip(sc.sid, sc.kate_failure))
    is_m = df.dataset == "MR-ART"
    df.loc[is_m, "motion_score"] = [m.get(k, still.get(s) if c == "still" else np.nan)
                                   for k, s, c in zip(df.loc[is_m, "scan_key"], df.loc[is_m, "subject"],
                                                      df.loc[is_m, "condition"])]
    df.loc[is_m, "flag_segmentation_failure"] = [bool(fail.get(k, False)) for k in df.loc[is_m, "scan_key"]]
    return df


def attach_ds004332(df: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_csv(PRJ / "ds004332_motion_v1_20261210/volumes_wide.tsv", sep="\t")
    st = dict(zip(w.sid, w.status))
    cond = dict(zip(w.sid, w.condition))
    is_d = df.dataset == "ds004332"
    df.loc[is_d, "motion_condition"] = [cond.get(k) for k in df.loc[is_d, "scan_key"]]
    df.loc[is_d, "flag_status"] = [st.get(k) for k in df.loc[is_d, "scan_key"]]
    return df


def attach_skull(df: pd.DataFrame, sk: pd.DataFrame) -> pd.DataFrame:
    sk = sk.drop_duplicates(["dataset", "skull_key"])
    keyed = df.merge(sk, left_on=["dataset", "scan_key"], right_on=["dataset", "skull_key"], how="left")
    # SIMON skull keys are "ses-003_run-1": match on session for the paper rows
    miss = keyed.skull_key.isna() & (keyed.dataset == "SIMON")
    if miss.any():
        s2 = sk[sk.dataset == "SIMON"].copy()
        s2["session"] = s2.skull_key.str.extract(r"(ses-\d+)")[0]
        s2 = s2.drop_duplicates("session").set_index("session")
        for c in s2.columns:
            if c in ("dataset",):
                continue
            keyed.loc[miss, c] = keyed.loc[miss, "session"].map(s2[c]).values
    return keyed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import psutil  # low priority: the laptop runs the SRPBS SynthSeg job at the same time
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if a.out.exists() and any(a.out.glob("unified_volumes_long.*")):
        sys.exit(f"{a.out} already holds a unified table; write to a new folder")
    a.out.mkdir(parents=True, exist_ok=True)

    recs = collect_fastsurfer() + safe_srpbs() + collect_m4raw() + collect_simon_segmenters() \
        + collect_simon_paper() + collect_rq4_reruns()
    df = pd.DataFrame.from_records(recs)
    df = attach_mrart(df)
    df = attach_ds004332(df)
    df = attach_skull(df, collect_skull())
    for c in ("field_T", "tr_s", "te_s", "ti_s", "flip_deg", "pixel_bw_hz"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["vendor_norm"] = df.get("vendor", pd.Series(index=df.index, dtype=object)).astype(str).str.lower() \
        .str.extract(r"(siemens|philips|ge|general electric|toshiba|hitachi|canon)", expand=False) \
        .replace({"general electric": "ge"})
    order = ["dataset", "subject", "session", "run", "site", "scanner_code", "condition", "augmentation",
             "segmenter", "segmenter_version", "structure", "level", "volume_ml", "volume_pv_ml", "norm_mean",
             "norm_sd"]
    df = df[[c for c in order if c in df.columns] + [c for c in df.columns if c not in order]]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda x: x if x is None or isinstance(x, (str, float, int, bool)) else str(x))
    if SRPBS_SKIPPED:  # restricted: holds SRPBS keys; file only
        pd.DataFrame(SRPBS_SKIPPED).to_csv(a.out / "srpbs_skipped_RESTRICTED.tsv", sep="	", index=False)
    df.to_parquet(a.out / "unified_volumes_long.parquet", index=False)
    df.to_csv(a.out / "unified_volumes_long.csv", index=False)
    summ = (df[df.level == "composite"].groupby(["dataset", "segmenter"])
            .agg(scans=("scan_key", "nunique"), rows=("volume_ml", "size"),
                 with_skull=("skull_cap_scale", lambda x: int(x.notna().sum())))
            .reset_index())
    summ.to_csv(a.out / "coverage_by_dataset_segmenter.tsv", sep="\t", index=False)
    print(summ.to_string(index=False))
    print(f"rows {len(df)}; columns {len(df.columns)}")


if __name__ == "__main__":
    main()
