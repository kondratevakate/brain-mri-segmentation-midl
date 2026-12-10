"""Left-right asymmetry index under repeat scanning, scanner change and motion (Peters' items 15 and 16).

Asymmetry index of a structure per scan: AI = 100 * (L - R) / (L + R), in percentage points (pp). The same
estimators as Table 2 are applied to AI in place of y = 100 * ln(L + R); the bilateral y is computed alongside
and must reproduce the Table 2 cells (anchor), otherwise the script stops.

  repeat, ON-Harmony   SD inside each person x scanner cell with >= 2 scans, median over the 9 cells
                       (onharmony_bone_summary.repeat_sd_per_cell)
  repeat, MyConnectome SD (ddof 1) over the 20 Skyra sessions; also the within-voxel-size part
                       (budget_sources_v2.protocol_split, within sum of squares over n - 1)
  repeat, Maclaren     pooled within-person SD over 40 scans per person (budget_sources_v2.pooled_within)
  scanner, ON-Harmony  value minus the person's mean over all scans, mean per scanner (>= 2 scans), SD (ddof 1)
                       of the scanner means (contrast_offset_multi.cmd_test, offset_sd_raw); also without MR750
  scanner, SRPBS       same, on the 95 scans left by identical_images.drop_identical_images, 11 sites
  scanner, SIMON       SD of scanner-model means (>= 2 scans) over the 54 scans of bone_affine_v1/scans_merged.tsv
                       (simon_bone_affine.cmd_compare); one person, so no centring is needed
  motion, ds004332     SD (ddof 1) of the change from the still scan (run-01, same person and PMC setting) over
                       the 22 nodding scans per cell; for AI the change is AI_motion - AI_still in pp
                       (bilateral: 100 (V_motion - V_still) / V_still, as ds004332_motion.py)

Volumes: label counts (NVoxels x voxel volume) from FastSurfer aseg+DKT.stats for ON-Harmony, MyConnectome and
Maclaren, as Table 2; voxel counts of labels 17/53, 18/54, 10/49 in the aparcDKT+aseg.mgz label files for SRPBS
and SIMON (contrast_offset_multi.cmd_measure and simon_bone_vs_brain count the same labels); ds004332 uses
Volume_mm3 of aseg+DKT.VINN.stats (the column of its motion table; checked by the anchor).
SRPBS is credentialed: only dataset-level SDs are written; no person or scan rows leave memory.

Usage (all arguments required):
  python -I asymmetry.py --onh-stats DIR --myc-stats DIR --scans TSV --maclaren-out DIR --srpbs-volumes TSV
      --simon-scans TSV --simon-files DIR --ds004332-volumes TSV --ds004332-out DIR --out NEW_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import identical_images as ii  # noqa: E402

STRUCT = {"hippocampus": ("Left-Hippocampus", "Right-Hippocampus", 17, 53),
          "amygdala": ("Left-Amygdala", "Right-Amygdala", 18, 54),
          "thalamus": ("Left-Thalamus", "Right-Thalamus", 10, 49)}
GE_MR750 = "NOT3GEM"
# Table 2 cells (bilateral, %) that the same code must reproduce
ANCHOR = {("repeat", "ON-Harmony"): {"hippocampus": 0.90, "amygdala": 1.46, "thalamus": 0.84},
          ("repeat", "MyConnectome"): {"hippocampus": 1.11, "amygdala": 2.47, "thalamus": 1.51},
          ("repeat_within_voxel_size", "MyConnectome"): {"hippocampus": 0.95},
          ("repeat", "Maclaren"): {"hippocampus": 1.05, "amygdala": 1.60, "thalamus": 1.47},
          ("scanner", "ON-Harmony"): {"hippocampus": 2.91, "amygdala": 3.17, "thalamus": 1.59},
          ("scanner_without_MR750", "ON-Harmony"): {"hippocampus": 0.82, "amygdala": 0.97, "thalamus": 1.01},
          ("scanner", "SRPBS"): {"hippocampus": 2.23, "amygdala": 3.76, "thalamus": 4.85},
          ("scanner", "SIMON"): {"hippocampus": 1.79, "amygdala": 3.31, "thalamus": 3.89},
          ("motion_nod_pmc_off", "ds004332"): {"hippocampus": 9.92, "amygdala": 20.41}}
ANCHOR_TOL = 0.006


# ----------------------------------------------------------------------------------------------- estimators
def asym(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if (left <= 0).any() or (right <= 0).any():
        raise ValueError("non-positive hemisphere volume")
    return 100.0 * (left - right) / (left + right)


def median_cell_sd(v: pd.Series, cell: pd.Series) -> tuple[float, int]:
    many = cell.map(cell.value_counts()) >= 2
    sd = v[many].groupby(cell[many]).std(ddof=1)
    return float(sd.median()), int(len(sd))


def pooled_within(v: pd.Series, group: pd.Series) -> tuple[float, int]:
    num = den = 0.0
    n = 0
    for _, g in v.groupby(group):
        if len(g) >= 2:
            num += ((g - g.mean()) ** 2).sum()
            den += len(g) - 1
            n += 1
    return float(np.sqrt(num / den)), n


def within_part(v: pd.Series, group: pd.Series) -> float:
    m = v.groupby(group).transform("mean")
    return float(np.sqrt(((v - m) ** 2).sum() / (len(v) - 1)))


def scanner_sd(v: pd.Series, scanner: pd.Series, person: pd.Series | None) -> tuple[float, int]:
    y = v - v.groupby(person).transform("mean") if person is not None else v
    g = y.groupby(scanner)
    m = g.mean()[g.size() >= 2]
    return float(m.std(ddof=1)), int(len(m))


# ----------------------------------------------------------------------------------------------- loaders
def read_stats(path: Path, column: str) -> dict[str, float]:
    """name -> volume in mm3; column 'label' = NVoxels x VoxelVolume_mm3, 'pv' = Volume_mm3."""
    vv, out = None, {}
    for line in path.read_text().splitlines():
        if line.startswith("# VoxelVolume_mm3"):
            vv = float(line.split()[2])
        elif line.strip() and not line.startswith("#"):
            f = line.split()
            out[f[4]] = (int(f[2]) * vv) if column == "label" else float(f[3])
    if vv is None or not out:
        raise SystemExit(f"{path}: no VoxelVolume_mm3 or no rows")
    return out


def hemis_from_stats(path: Path, column: str) -> dict:
    s = read_stats(path, column)
    return {f"{k}_{h}": s[n] for k, (ln, rn, _, _) in STRUCT.items() for h, n in (("L", ln), ("R", rn))}


def hemis_from_labels(path: Path) -> dict:
    import nibabel as nib
    img = nib.load(str(path))
    lab = np.asarray(img.dataobj).astype(np.int32)
    vox = float(np.prod(img.header.get_zooms()[:3]))
    return {f"{k}_{h}": float((lab == code).sum()) * vox for k, (_, _, lc, rc) in STRUCT.items()
            for h, code in (("L", lc), ("R", rc))}


def load_onh(stats_dir: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in stats_dir.iterdir() if p.is_dir()):
        person, ses = d.name.split("_ses-")
        rows.append({"person": person, "scanner": ses[:-3], **hemis_from_stats(d / "stats" / "aseg+DKT.stats", "label")})
    t = pd.DataFrame(rows)
    if len(t) != 165 or t.person.nunique() != 20 or t.scanner.nunique() != 8:
        raise SystemExit(f"ON-Harmony: {len(t)} scans, {t.person.nunique()} people, {t.scanner.nunique()} scanners")
    return t


def load_myc(stats_dir: Path, scans: Path) -> pd.DataFrame:
    s = pd.read_csv(scans, sep="\t")
    s = s[(s.dataset == "MyConnectome") & (s.scanner == "Skyra") & (s.hippocampus > 0)]
    t = pd.DataFrame([{"session": r.session, "voxel_mm": r.voxel_mm,
                       **hemis_from_stats(stats_dir / f"sub-01_{r.session}" / "stats" / "aseg+DKT.stats", "label")}
                      for r in s.itertuples()])
    if len(t) != 20:
        raise SystemExit(f"MyConnectome: {len(t)} sessions, expected 20")
    return t


def load_maclaren(out_dir: Path) -> pd.DataFrame:
    t = pd.DataFrame([{"person": d.name.split("_")[0], **hemis_from_stats(d / "stats" / "aseg+DKT.stats", "label")}
                      for d in sorted(p for p in out_dir.iterdir() if p.is_dir())])
    if len(t) != 120 or set(t.groupby("person").size()) != {40}:
        raise SystemExit("Maclaren: expected 3 people x 40 scans")
    return t


def load_srpbs(volumes_tsv: Path) -> pd.DataFrame:
    s = pd.read_csv(volumes_tsv, sep="\t")
    s, n = ii.drop_identical_images(s, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
    if len(s) != ii.SRPBS_SCANS_AFTER_RULE:
        raise SystemExit(f"SRPBS: {len(s)} scans after the identical-image rule, expected {ii.SRPBS_SCANS_AFTER_RULE}")
    rows = []
    for r in s.itertuples():
        h = hemis_from_labels(Path(r.lab))
        for k in STRUCT:   # the label counts must equal the bilateral volume of the table input
            if abs((h[f"{k}_L"] + h[f"{k}_R"]) / 1000 - getattr(r, f"{k}_ml")) > 1e-3:
                raise SystemExit(f"SRPBS: hemisphere sum differs from {k}_ml of the input table")
        rows.append({"person": r.person, "scanner": r.group, **h})
    return pd.DataFrame(rows)


def load_simon(scans_merged: Path, files_dir: Path) -> pd.DataFrame:
    s = pd.read_csv(scans_merged, sep="\t")
    if len(s) != 54:
        raise SystemExit(f"SIMON: {len(s)} scans in {scans_merged.name}, expected 54")
    rows = []
    for r in s.itertuples():
        hits = [p for p in files_dir.glob(f"{r.key}*_aparcDKT+aseg.mgz")
                if p.name in (f"{r.key}_aparcDKT+aseg.mgz", f"{r.key}_T1w_aparcDKT+aseg.mgz")]
        if len(hits) != 1:
            raise SystemExit(f"SIMON {r.key}: {len(hits)} label files")
        h = hemis_from_labels(hits[0])
        for k in STRUCT:
            if abs((h[f"{k}_L"] + h[f"{k}_R"]) / 1000 - getattr(r, f"{k}_ml")) > 2e-3:
                raise SystemExit(f"SIMON {r.key}: hemisphere sum differs from {k}_ml")
        rows.append({"scanner": r.scanner, **h})
    return pd.DataFrame(rows)


def load_ds004332(volumes_wide: Path, out_dir: Path) -> pd.DataFrame:
    v = pd.read_csv(volumes_wide, sep="\t")
    v = v[v.status == "DONE"]
    rows = []
    for r in v.itertuples():
        rows.append({"sid": r.sid, "sub": r.sub, "condition": r.condition, "pmc": r.pmc, "rec": r.rec,
                     **hemis_from_stats(out_dir / r.sid / "stats" / "aseg+DKT.VINN.stats", "pv")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- table
def add_measures(t: pd.DataFrame, k: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    L, R = t[f"{k}_L"], t[f"{k}_R"]
    return (pd.Series(asym(L, R), index=t.index), 100 * np.log(L + R), 100 * np.log(L), 100 * np.log(R))


def row(source, dataset, k, n_scans, n_units, unit, ai, bil, left, right, segmenter, how):
    return {"source": source, "dataset": dataset, "structure": k, "ai_sd_pp": ai, "bilateral_sd_pct": bil,
            "left_sd_pct": left, "right_sd_pct": right, "n_scans": n_scans, "n_units": n_units, "unit": unit,
            "segmenter": segmenter, "how": how}


def compute(onh, myc, mac, srp, sim, ds4) -> pd.DataFrame:
    out = []
    FS = "FastSurfer 2.5.3"
    for k in STRUCT:
        # repeat, ON-Harmony
        ai, bil, lft, rgt = add_measures(onh, k)
        cell = onh.person + "|" + onh.scanner
        vals = [median_cell_sd(x, cell) for x in (ai, bil, lft, rgt)]
        out.append(row("repeat", "ON-Harmony", k, int((cell.map(cell.value_counts()) >= 2).sum()), vals[0][1],
                       "person x scanner cells", *[x[0] for x in vals], FS, "median over cells of the cell SD"))
        for src, sub in (("scanner", onh), ("scanner_without_MR750", onh[onh.scanner != GE_MR750])):
            ai, bil, lft, rgt = add_measures(sub, k)
            vals = [scanner_sd(x, sub.scanner, sub.person) for x in (ai, bil, lft, rgt)]
            out.append(row(src, "ON-Harmony", k, len(sub), vals[0][1], "scanners", *[x[0] for x in vals], FS,
                           "SD of person-centred scanner means"))
        # repeat, MyConnectome
        ai, bil, lft, rgt = add_measures(myc, k)
        out.append(row("repeat", "MyConnectome", k, len(myc), 1, "person (20 sessions)",
                       *[float(x.std(ddof=1)) for x in (ai, bil, lft, rgt)], FS, "SD over sessions"))
        out.append(row("repeat_within_voxel_size", "MyConnectome", k, len(myc), myc.voxel_mm.nunique(), "voxel sizes",
                       *[within_part(x, myc.voxel_mm) for x in (ai, bil, lft, rgt)], FS,
                       "within-voxel-size part (sum of squares over n - 1)"))
        # repeat, Maclaren
        ai, bil, lft, rgt = add_measures(mac, k)
        vals = [pooled_within(x, mac.person) for x in (ai, bil, lft, rgt)]
        out.append(row("repeat", "Maclaren", k, len(mac), vals[0][1], "people", *[x[0] for x in vals], FS,
                       "pooled within-person SD"))
        # scanner, SRPBS and SIMON
        ai, bil, lft, rgt = add_measures(srp, k)
        vals = [scanner_sd(x, srp.scanner, srp.person) for x in (ai, bil, lft, rgt)]
        out.append(row("scanner", "SRPBS", k, len(srp), vals[0][1], "sites", *[x[0] for x in vals],
                       "FastSurfer (bucket run, version not recorded)", "SD of person-centred site means"))
        ai, bil, lft, rgt = add_measures(sim, k)
        vals = [scanner_sd(x, sim.scanner, None) for x in (ai, bil, lft, rgt)]
        out.append(row("scanner", "SIMON", k, int(sim.scanner.map(sim.scanner.value_counts()).ge(2).sum()),
                       vals[0][1], "scanner models", *[x[0] for x in vals],
                       "FastSurfer (earlier run, version not recorded)", "SD of scanner-model means (one person)"))
        # motion, ds004332
        still = ds4[ds4.condition == "still"].set_index(["sub", "pmc"])
        for pmc, rec, src in (("off", "wore", "motion_nod_pmc_off"), ("on", "wre", "motion_nod_pmc_on_reacq")):
            m = ds4[(ds4.condition == "nod") & (ds4.pmc == pmc) & (ds4.rec == rec)]
            s = still.loc[list(zip(m["sub"], m["pmc"]))]
            ai_c = asym(m[f"{k}_L"], m[f"{k}_R"]) - asym(s[f"{k}_L"], s[f"{k}_R"])
            bil_c = 100 * ((m[f"{k}_L"] + m[f"{k}_R"]).to_numpy() / (s[f"{k}_L"] + s[f"{k}_R"]).to_numpy() - 1)
            l_c = 100 * (m[f"{k}_L"].to_numpy() / s[f"{k}_L"].to_numpy() - 1)
            r_c = 100 * (m[f"{k}_R"].to_numpy() / s[f"{k}_R"].to_numpy() - 1)
            out.append(row(src, "ds004332", k, len(m), len(m), "people",
                           *[float(np.std(x, ddof=1)) for x in (ai_c, bil_c, l_c, r_c)], FS,
                           "SD of the change from the still scan"))
    return pd.DataFrame(out)


def check_anchor(t: pd.DataFrame) -> list[str]:
    bad = []
    for (src, ds), cells in ANCHOR.items():
        for k, want in cells.items():
            got = t[(t.source == src) & (t.dataset == ds) & (t.structure == k)]["bilateral_sd_pct"].iloc[0]
            if abs(got - want) > ANCHOR_TOL:
                bad.append(f"{src} {ds} {k}: {got:.3f} vs table {want}")
    return bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("onh-stats", "myc-stats", "scans", "maclaren-out", "srpbs-volumes", "simon-scans", "simon-files",
              "ds004332-volumes", "ds004332-out", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    t = compute(load_onh(a.onh_stats), load_myc(a.myc_stats, a.scans), load_maclaren(a.maclaren_out),
                load_srpbs(a.srpbs_volumes), load_simon(a.simon_scans, a.simon_files),
                load_ds004332(a.ds004332_volumes, a.ds004332_out))
    bad = check_anchor(t)
    if bad:
        raise SystemExit("anchor failed (bilateral SD does not reproduce Table 2):\n" + "\n".join(bad))
    a.out.mkdir(parents=True)
    t.to_csv(a.out / "asymmetry_sd.tsv", sep="\t", index=False, float_format="%.4f")
    (a.out / "run_config.json").write_text(json.dumps({"inputs": {k: str(v) for k, v in vars(a).items()},
                                                       "command": sys.argv, "anchor_tolerance": ANCHOR_TOL}, indent=1))
    pd.set_option("display.width", 220)
    print(t.drop(columns=["how"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
