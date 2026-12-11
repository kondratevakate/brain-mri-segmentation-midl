"""Explore 7. Which acquisition factors vary within subject, per dataset: read every sidecar JSON and NIfTI/MGZ header of the
full-run manifest now (not the derived table). Prints aggregates only (no scan keys, no IDs)."""
import json, re, sys
from pathlib import Path
import nibabel as nib, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
D = Path(sys.argv[1])
man = pd.read_csv(D / "image_features_full_v2_inputs/manifest.tsv", sep="\t")
tab = pd.read_csv(D / "scan_features_table_v3/scan_features_table.tsv", sep="\t", low_memory=False,
                  usecols=["scan_key", "subject"])
man = man.merge(tab.drop_duplicates("scan_key"), on="scan_key", how="left")

def seqfam(j):
    t = " ".join(str(j.get(k, "")) for k in ("SeriesDescription", "ProtocolName", "SequenceName", "PulseSequenceDetails",
                                               "ScanningSequence", "SequenceVariant")).upper()
    for pat, n in ((r"MP2RAGE|UNI", "MP2RAGE"), (r"BRAVO|SPGR|FSPGR", "SPGR/BRAVO"), (r"TFE|T1TFE", "TFE"),
                   (r"MPRAGE|MPR|TFL|MP-RAGE", "MPRAGE"), (r"FLASH|FL2D|FL3D", "FLASH")):
        if re.search(pat, t):
            return n
    return "unknown"

rows = []
for r in man.itertuples():
    j = {}
    try:
        j = json.loads(Path(r.sidecar).read_text(encoding="utf-8"))
    except Exception:
        pass
    try:
        z = nib.load(r.native).header.get_zooms()[:3]
    except Exception:
        z = (np.nan,) * 3
    it = " ".join(j.get("ImageType", []) if isinstance(j.get("ImageType"), list) else [str(j.get("ImageType", ""))]).upper()
    rnd = lambda v, k=3: (round(float(v), k) if isinstance(v, (int, float)) else (v if v not in (None, "") else np.nan))
    rows.append(dict(
        dataset=r.dataset, subject=r.subject,
        field_T=rnd(j.get("MagneticFieldStrength"), 1),
        vendor=str(j.get("Manufacturer", "")).split()[0].upper() if j.get("Manufacturer") else np.nan,
        model=j.get("ManufacturersModelName", np.nan),
        unit=hash((j.get("Manufacturer"), j.get("DeviceSerialNumber"))) if j.get("DeviceSerialNumber") else np.nan,
        gradient=j.get("GradientSet", np.nan) if "GradientSet" in j else np.nan,
        software=j.get("SoftwareVersions", np.nan),
        voxel=tuple(round(float(x), 2) for x in sorted(z)) if np.all(np.isfinite(z)) else np.nan,
        acq_2d3d=j.get("MRAcquisitionType", np.nan),
        seq_family=seqfam(j) if j else np.nan,
        TR=rnd(j.get("RepetitionTime")), TE=rnd(j.get("EchoTime"), 4), TI=rnd(j.get("InversionTime")),
        flip=rnd(j.get("FlipAngle"), 1),
        coil=j.get("ReceiveCoilName", np.nan),
        coil_elements=j.get("ReceiveCoilActiveElements", np.nan),
        pixel_bw=rnd(j.get("PixelBandwidth"), 0),
        pe_dir=j.get("PhaseEncodingDirection", j.get("InPlanePhaseEncodingDirectionDICOM", np.nan)),
        accel=rnd(j.get("ParallelReductionFactorInPlane"), 1),
        partial_fourier=rnd(j.get("PartialFourier"), 3),
        distortion_corr=("DIS" if re.search(r"DIS[23]D", it) else ("ND" if re.search(r"\bND\b", it) else np.nan)) if it.strip() else np.nan,
        prescan_norm=("NORM" in it) if it.strip() else np.nan,
        has_sidecar=bool(j)))
f = pd.DataFrame(rows)
F = [c for c in f.columns if c not in ("dataset", "subject", "has_sidecar")]
out = []
for ds, g in f.groupby("dataset"):
    multi = g.groupby("subject").filter(lambda x: len(x) >= 2)
    nsub = multi.subject.nunique()
    rec = {"dataset": ds, "scans": len(g), "subj_ge2": nsub}
    for c in F:
        cov = g[c].notna().mean()
        if cov < 0.5:
            rec[c] = f"n/a({cov:.0%})"; continue
        nvals = g[c].astype(str).nunique()
        wv = multi.groupby("subject")[c].apply(lambda s: s.astype(str).nunique() > 1).sum() if nsub else 0
        # varies within subject AND within subject x model cell -> separable from scanner model
        wm = (multi.groupby(["subject", "model"])[c].apply(lambda s: s.astype(str).nunique() > 1).sum()
              if nsub and c not in ("model", "vendor", "field_T") else np.nan)
        rec[c] = f"{nvals}|{wv}" + (f"|{wm}" if isinstance(wm, (int, np.integer)) else "")
    out.append(rec)
o = pd.DataFrame(out).set_index("dataset").T
print("cell = distinct values in dataset | subjects (with >=2 scans) where it varies | subject x model cells where it varies")
print(o.to_string())
