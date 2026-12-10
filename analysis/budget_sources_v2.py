"""Per-source SDs for v2 of the budget main figure (exploratory; computed from saved tables, no new segmentation).

Writes sources_long.tsv: one row per (dataset, panel structure, source) with sd_pct, how it was computed,
the input file, and a status (measured | partial | inside_repeat). Values copied from Table tab:budget are
re-derived where the input table exists, and the copy is checked against the table (anchor).

Definitions (all in percent of the structure volume):
- repeat (SIMON): same-session repeats, pooled within-session SD of 100 ln(volume), sessions with >= 2 scans in
  scans.tsv (claim C2 reports 1.4% for the hippocampus).
- scanner (SIMON): SD of scanner-model means of 100 ln(volume) over models with >= 2 scans, on the 54 scans with a
  valid skull fit (bone_affine_v1), as simon_bone_affine.py; this is the set of Table tab:budget (anchor checked).
- motion (MR-ART): SD (ddof=1) of change_pct per radiologist score, computed from change_long.tsv; NOT converted
  from the median absolute change. A change is the difference of two scans, so it also holds the repeat noise
  of both scans; the mean change (systematic shift) is written next to it and is not part of the SD.
- segmenter (SIMON, partial): SD over 5 methods (FastSurfer = 0 and the 4 mean offsets of rq4_fixed_offsets.tsv)
  of the mean offset from FastSurfer. 4 of the 10 planned methods; PARTIAL.
- rotation (SIMON, FastSurfer; replaces the older "floor" RMS): the same image rotated by 0, 1, 3 and 5 degrees and
  segmented again. Per session the SD (ddof=1) of 100 ln(summed volume) over the 4 copies around their mean, pooled
  as the root mean square over 10 sessions (bilateral sum; cortex = the ctx- rows). Drawn as a bar of its own
  under the SIMON bar, not in the total.
- skull: the skull-cap scale measure (skull_cap_scale_volume_pct). SIMON: skull_cap_scale^3 (volume factor), same
  repeat/scanner definitions on bone_affine_v1. MR-ART: SD of the change per score from bone_vs_brain_all.tsv.
- rounding (exploratory; definition approved by Kate 2026-12-07): voxel discretization. Per scan and structure,
  d = 100 ln(partial-volume volume / label-count volume), with label count = NVoxels x VoxelVolume_mm3 and the
  partial-volume volume = Volume_mm3, both summed over the structure's rows of FastSurfer stats/aseg+DKT.stats
  (cortex = the 62 ctx- rows). Two numbers per structure: the mean offset (mean_pct) and the pooled within-person
  SD of d (sd_pct). ON-Harmony (165 scans, 20 people) also gets the pooled SD within person x scanner (source
  rounding_same_scanner), the part comparable with a same-scanner repeat. MyConnectome: the 20 Skyra sessions with
  a non-empty segmentation (ses-001 excluded, hippocampus 0), as Table tab:budget. The table volumes are label
  counts, so rounding is part of what a repeat measures: drawn inside the repeat part, never added. SIMON and
  SRPBS have no FastSurfer stats files for their table scans: not measured there. SIMON has stats for the 10
  unrotated floor inputs (source rounding_10_sessions): other sessions and scanners, so it is not a part of the
  same-session repeat and is not drawn.
- repeat (M4Raw, SynthSeg robust, 0.3 T): pooled within-person SD of 100 ln(volume) over the 3 single
  repetitions without repositioning (as pilot_volumes.py; hippocampus anchor 2.32%). Cortex is SynthSeg's
  "cerebral cortex", not the DKT sum of the FastSurfer rows.
- skull (ON-Harmony): the "table formulas" row of onharmony_bone_summary.py (repeat = median over person x
  scanner cells; scanner = all 8 scanners). MyConnectome: SD (ddof=1) of 100 ln(scale^3) over the 20 Skyra
  sessions, reference session = 0. MyConnectome rows are written only when --bone-myc is given.
- protocol split (MyConnectome; Kate 2026-12-08: keep all 20 sessions, split by voxel spacing): groups = voxel size
  (0.9 mm n=4, 0.8 mm n=14, 0.7 and 1.0 mm n=1 each). The sum of squares of the 20 sessions is split into a within-
  group and a between-group part, both over n - 1, so the two squared add up to the squared SD of all 20 exactly.
  The between part is not corrected for chance differences of group means. TR, TI, water excitation and the period
  change together with the voxel size, so it is a protocol-and-time difference, not an effect of spacing alone.
- skull, head position (MyConnectome; exploratory, post hoc, Kate's variant B 2026-12-09; only with --position-myc):
  the 20 sessions' skull values (reference = 0) are fitted linearly on cz, the brain-centre superior-inferior
  scanner position. repeat_position_adjusted = SD of the residuals (ddof=2); head_position = sqrt(raw^2 -
  adjusted^2). The raw row "repeat" is kept. This is an empirical association in
  MyConnectome only; the cause is not established.
- skull, SRPBS scanner (v0.15; --skull-srpbs): the ON-Harmony scanner formula on 100 ln(scale^3) of 86 fits plus the
  9 reference scans (= 0), site means person-centred; reference ATTd1 (post hoc; the first reference KUT gave
  unstable fits in a 2-person trial). A second reference (YC1) is written as scanner_sensitivity, not drawn.
  Anchor: the same formula on the brain volumes of these 95 scans gives the SRPBS row of Table tab:budget.
- skull, M4Raw repeat (v0.15; --skull-m4raw): pooled within-person SD of 100 ln(scale^3) over 3 repetitions
  (rep1 = 0). The slab misses the top of the head, so the shell is the side walls of the upper skull; the 2 fits
  that failed at the rigid step are replaced by reruns without it.
- skull, Maclaren repeat (v0.18; --skull-maclaren): pooled within-person SD of 100 ln(scale^3) over 40 scans per
  person (run-01 = 0), one scanner.
- skull, THP scanner (v0.18; --skull-thp; exploratory, post hoc: computed after the pre-specified RQ5 test): the
  ON-Harmony scanner formula, reference CCF1 run-01 (= 0), unstable fits kept. The drawn value excludes the 2
  THP0004 JHU1 fits whose registration failed on visual QC (post hoc); the all-scans value is written as
  scanner_all_scans (not drawn).

    python -I budget_sources_v2.py --scans TSV --mrart TSV --mrart-bone TSV --segmenters TSV --floor TSV
        --skull-simon TSV --stats-onh DIR --stats-myc DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRUCT = ["hippocampus", "amygdala", "thalamus", "cortex"]
MRART = {"Hippocampus": "hippocampus", "Amygdala": "amygdala", "Thalamus": "thalamus",
         "Cerebral cortex (DKT sum)": "cortex"}
FLOOR = {"hippocampus": ("Left-Hippocampus", "Right-Hippocampus"), "amygdala": ("Left-Amygdala", "Right-Amygdala"),
         "thalamus": ("Left-Thalamus", "Right-Thalamus"), "cortex": ("ctx-",)}
ROUND = {"hippocampus": lambda n: n.isin(["Left-Hippocampus", "Right-Hippocampus"]),
         "amygdala": lambda n: n.isin(["Left-Amygdala", "Right-Amygdala"]),
         "thalamus": lambda n: n.isin(["Left-Thalamus", "Right-Thalamus"]),
         "cortex": lambda n: n.str.startswith("ctx-")}
ROUND_NROWS = {"hippocampus": 2, "amygdala": 2, "thalamus": 2, "cortex": 62}
CLAIM_C2_SIMON_HIP_REPEAT = 1.40  # claim C2 of extension_draft.tex (same-session pairs)
TABLE_SIMON_SCANNER = {"hippocampus": 1.79, "amygdala": 3.31, "thalamus": 3.89, "cortex": 2.15}  # tab:budget


def pooled_within(df: pd.DataFrame, group: str, col: str) -> tuple[float, int]:
    """Pooled within-group SD of 100 * ln(value), over groups with >= 2 rows."""
    num = den = 0.0
    n = 0
    for _, g in df.groupby(group):
        if len(g) >= 2:
            y = 100.0 * np.log(g[col].to_numpy(float))
            num += ((y - y.mean()) ** 2).sum()
            den += len(g) - 1
            n += 1
    return (float(np.sqrt(num / den)) if den else np.nan), n


def sd_of_means(df: pd.DataFrame, group: str, col: str) -> tuple[float, int]:
    """SD of group means of 100 * ln(value), groups with >= 2 rows (as simon_bone_affine.py cmd_compare)."""
    y = 100.0 * np.log(df[col].to_numpy(float))
    g = pd.Series(y, index=df.index).groupby(df[group])
    m = g.mean()[g.size() >= 2]
    return float(m.std(ddof=1)), len(m)


def read_stats(path: Path) -> pd.DataFrame:
    """FastSurfer aseg+DKT.stats rows: name, label-count volume (NVoxels x voxel volume), partial-volume volume."""
    vv, rows = None, []
    for line in path.read_text().splitlines():
        if line.startswith("# VoxelVolume_mm3"):
            vv = float(line.split()[2])
        elif line.strip() and not line.startswith("#"):
            f = line.split()
            rows.append((f[4], int(f[2]), float(f[3])))
    if vv is None or not rows:
        raise SystemExit(f"{path}: no VoxelVolume_mm3 or no rows")
    d = pd.DataFrame(rows, columns=["name", "nvox", "pv"])
    d["lab"] = d["nvox"] * vv
    return d


def rounding_table(stats_onh: Path, stats_myc: Path, scans: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, person, session, structure): label-count and partial-volume volumes and d (%)."""
    myc = scans[(scans["dataset"] == "MyConnectome") & (scans["scanner"] == "Skyra") & (scans["hippocampus"] > 0)]
    keys = [("ON-Harmony", d) for d in sorted(stats_onh.iterdir()) if d.is_dir()]
    keys += [("MyConnectome", stats_myc / f"sub-01_{s}") for s in myc["session"]]
    rows = []
    for ds, d in keys:
        t = read_stats(d / "stats" / "aseg+DKT.stats")
        person, session = d.name.split("_", 1)
        for st, sel in ROUND.items():
            m = t[sel(t["name"])]
            if len(m) != ROUND_NROWS[st]:
                raise SystemExit(f"{d.name} {st}: {len(m)} stats rows, expected {ROUND_NROWS[st]}")
            rows.append(dict(dataset=ds, person=person, session=session, scanner=session[4:11] if ds == "ON-Harmony"
                             else "Skyra", structure=st, label_mm3=m["lab"].sum(), pv_mm3=m["pv"].sum()))
    r = pd.DataFrame(rows)
    r["d_pct"] = 100.0 * np.log(r["pv_mm3"] / r["label_mm3"])
    n = r[r["structure"] == "hippocampus"].groupby("dataset").size().to_dict()
    if n != {"ON-Harmony": 165, "MyConnectome": 20}:
        raise SystemExit(f"rounding: scan counts {n}, expected ON-Harmony 165, MyConnectome 20")
    # anchor: MyConnectome label counts must equal the table volumes (scans.tsv, ml)
    h = r[(r["dataset"] == "MyConnectome") & (r["structure"] == "hippocampus")].set_index("session")["label_mm3"]
    dev = (myc.set_index("session")["hippocampus"] - h / 1000.0).abs().max()
    if dev > 1e-4:
        raise SystemExit(f"anchor: MyConnectome label-count hippocampus differs from scans.tsv by {dev} ml")
    return r


def m4raw_repeat(out_ss: Path) -> dict[str, tuple[float, int]]:
    """Pooled within-person SD (%) of the 3 single repetitions, per structure, from SynthSeg *_vol.csv."""
    rows = []
    for f in sorted(out_ss.glob("m4raw*_rep[123]_vol.csv")):
        person, rep_, _ = f.name.split("_")
        r = pd.read_csv(f).iloc[0]
        r.index = [str(c).lower().strip() for c in r.index]
        for st in STRUCT:
            name = "cerebral cortex" if st == "cortex" else st
            rows.append(dict(person=person, rep=rep_, structure=st,
                             y=100.0 * np.log(float(r[f"left {name}"]) + float(r[f"right {name}"]))))
    d = pd.DataFrame(rows)
    if d.empty or not (d.groupby(["person", "structure"]).size() == 3).all():
        raise SystemExit(f"{out_ss}: every person needs exactly 3 single repetitions")
    return {st: pooled_sd_plain(g, "person", "y") for st, g in d.groupby("structure")}


def maclaren_repeat(out_dir: Path, csv: Path) -> dict[str, tuple[float, int]]:
    """Maclaren (v0.14): pooled within-person SD (%) of 100 ln(label-count volume) over all scans of a person
    (pooled_within, as SIMON and the other repeat rows), from FastSurfer aseg+DKT.stats (ROUND selectors; cortex =
    the 62 ctx- rows). Anchor: the partial-volume hippocampus equals Total-Hippocampus of the volumes CSV."""
    dirs = sorted(d for d in out_dir.iterdir() if d.is_dir())
    rows = []
    for d in dirs:
        t = read_stats(d / "stats" / "aseg+DKT.stats")
        row = dict(sid=d.name, person=d.name.split("_")[0])
        for st, sel in ROUND.items():
            m = t[sel(t["name"])]
            if len(m) != ROUND_NROWS[st]:
                raise SystemExit(f"Maclaren {d.name} {st}: {len(m)} stats rows, expected {ROUND_NROWS[st]}")
            row[st] = m["lab"].sum()
            if st == "hippocampus":
                row["hip_pv"] = m["pv"].sum()
        rows.append(row)
    v = pd.DataFrame(rows)
    if len(v) != 120 or v.groupby("person").size().to_dict() != {"sub-01": 40, "sub-02": 40, "sub-03": 40}:
        raise SystemExit(f"{out_dir}: expected 3 people x 40 scans, got {v.groupby('person').size().to_dict()}")
    c = pd.read_csv(csv).set_index("sid")
    dev = (v.set_index("sid")["hip_pv"] - c.loc[v["sid"], "Total-Hippocampus"]).abs().max()
    if dev > 0.01:
        raise SystemExit(f"anchor: Maclaren hippocampus differs from {csv.name} by {dev} mm3")
    return {st: pooled_within(v, "person", st) for st in STRUCT}


def thp_parts(components: Path) -> dict[str, dict[str, float]]:
    """THP (held out, v0.14): the RQ5 model components of thp_variance_components.tsv, no volumes read here.
    repeat = residual SD; scanner = sqrt(site^2 + person-by-site^2), so the two add up to the observed RQ5 SD."""
    c = pd.read_csv(components, sep="\t")
    out = {}
    for st in STRUCT:
        g = c[c["structure"] == st].set_index("component")["sd_pct"]
        if set(g.index) != {"person", "scanner", "ps", "residual"}:
            raise SystemExit(f"{components}: components for {st}: {sorted(g.index)}")
        out[st] = {"repeat": float(g["residual"]), "scanner": float(np.hypot(g["scanner"], g["ps"]))}
    return out


TABLE_SRPBS_SCANNER = {"hippocampus": 2.23, "amygdala": 3.76, "thalamus": 4.85, "cortex": 3.45}  # tab:budget
SRPBS_SKULL_FITS = 86  # 9 people; byte copies and shared images removed before the run (skull_check notes)
M4RAW_SKULL_FITS = 60  # 30 people x rep2, rep3 against rep1


def load_skull_fits(folder: Path, pattern: str, n_expected: int | None = None) -> pd.DataFrame:
    """Skull-cap fits (one TSV row per moving scan, as written by simon_bone_vs_brain.py and the M4Raw wrapper)
    plus one row per reference scan with scale 1 (its value is 0 by construction). Adds skull = scale^3 (the
    volume factor) and person = key before the first '_'. Stops on duplicates or a wrong number of fits."""
    files = sorted(folder.glob(pattern))
    if not files:
        raise SystemExit(f"{folder}: no files match {pattern}")
    fits = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    if fits["key"].duplicated().any() or (n_expected is not None and len(fits) != n_expected):
        raise SystemExit(f"{folder}: {len(fits)} fits ({fits['key'].nunique()} unique), expected {n_expected}")
    refs = fits.groupby("reference", as_index=False).first()[["reference"]]
    refs["key"], refs["skull_cap_scale"], refs["unstable"] = refs["reference"], 1.0, False
    if refs["key"].isin(fits["key"]).any():
        raise SystemExit(f"{folder}: a reference scan is also a moving scan")
    d = pd.concat([fits, refs], ignore_index=True)
    d["skull"] = d["skull_cap_scale"].astype(float) ** 3
    d["person"] = d["key"].str.split("_").str[0]
    return d


def srpbs_reference_volumes(fits: pd.DataFrame, structures) -> pd.DataFrame:
    """Brain volumes of each reference scan, recovered from <s>_ml / (1 + <s>_pct / 100) of its moving scans;
    the copies must agree (relative SD < 1e-3)."""
    rows = []
    for ref, g in fits.groupby("reference"):
        r = {"key": ref}
        for st in structures:
            v = g[f"{st}_ml"] / (1.0 + g[f"{st}_pct"] / 100.0)
            if len(v) > 1 and v.std() > 1e-3 * v.mean():
                raise SystemExit(f"SRPBS reference {ref}: {st} volumes disagree")
            r[f"{st}_ml"] = float(v.mean())
        rows.append(r)
    return pd.DataFrame(rows)


def srpbs_skull_scanner(folder: Path) -> dict:
    """SRPBS skull-cap scanner offset (v0.15): the ON-Harmony scanner formula of Fig 1 (onharmony_bone_summary.
    scanner_means: y = 100 ln(scale^3), minus the person's mean over all scans, mean per site with >= 2 scans,
    SD (ddof=1) of the site means), on the 86 fits plus the 9 reference scans (y = 0), unstable fits kept as in
    the ON-Harmony row. Anchor: the same formula on the brain volumes of the same 95 scans reproduces the SRPBS
    row of Table tab:budget for all four structures (to 0.005)."""
    from onharmony_bone_summary import scanner_means  # noqa: PLC0415  (imports budget_covariance)

    d = load_skull_fits(folder, "sub-*/bone_vs_brain.tsv", SRPBS_SKULL_FITS)
    d["group"] = d["key"].str.split("ses-site").str[1]
    if d["group"].isna().any() or d["person"].nunique() != 9:
        raise SystemExit(f"{folder}: unparsed site or not 9 people")
    fits = d[d["key"] != d["reference"]]
    vol = srpbs_reference_volumes(fits, STRUCT)
    b = pd.concat([fits[["key", "reference"] + [f"{s}_ml" for s in STRUCT]], vol], ignore_index=True)
    b["person"], b["group"] = b["key"].str.split("_").str[0], b["key"].str.split("ses-site").str[1]
    brain = scanner_means(b, [f"{s}_ml" for s in STRUCT]).std(ddof=1)
    for st in STRUCT:
        if abs(brain[f"{st}_ml"] - TABLE_SRPBS_SCANNER[st]) > 0.005:
            raise SystemExit(f"anchor: SRPBS {st} scanner SD {brain[f'{st}_ml']:.3f} vs table {TABLE_SRPBS_SCANNER[st]}")
    m = scanner_means(d, ["skull"])["skull"]
    stable = scanner_means(d[~d["unstable"].astype(bool)], ["skull"])["skull"]
    return dict(sd=float(m.std(ddof=1)), n_sites=len(m), n_scans=len(d), reference=d["reference"].iloc[0],
                n_unstable=int(d["unstable"].astype(bool).sum()), sd_stable=float(stable.std(ddof=1)),
                site_means=m.round(2).to_dict())


def m4raw_skull_repeat(full: Path, rerun: Path) -> dict:
    """M4Raw skull-cap repeat (v0.15): pooled within-person SD of 100 ln(scale^3) over the 3 repetitions
    (rep1 = reference = 0), pooled_within as the SIMON skull repeat and the M4Raw brain repeat. The 2 fits that
    failed at the rigid step (m4raw30_rep2, m4raw21_rep3) are replaced by their reruns without the rigid step
    (rerun/<key>_norigid); the control m4raw25_rep3 of that rerun is not used. Every fit used must be stable."""
    d = load_skull_fits(full, "m4raw*/skull_fit.tsv", M4RAW_SKULL_FITS)
    r = load_skull_fits(rerun, "*_norigid/skull_fit.tsv")
    r = r[(r["key"] != r["reference"]) & r["key"].isin(d.loc[d["unstable"].astype(bool), "key"])]
    if len(r) != int(d["unstable"].astype(bool).sum()) or len(r) != 2:
        raise SystemExit(f"M4Raw: {len(r)} reruns for {int(d['unstable'].astype(bool).sum())} unstable fits")
    d = pd.concat([d[~d["key"].isin(r["key"])], r[d.columns.intersection(r.columns)]], ignore_index=True)
    if d["unstable"].astype(bool).any() or len(d) != M4RAW_SKULL_FITS + 30:
        raise SystemExit("M4Raw: unstable fits left or wrong count after the reruns")
    x = d.loc[d["key"] != d["reference"], "skull_cap_scale_volume_pct"].astype(float)
    sd, n = pooled_within(d, "person", "skull")
    return dict(sd=sd, n_people=n, reruns=sorted(r["key"]), median=float(x.median()), sd_fits=float(x.std(ddof=1)),
                rms=float(np.sqrt((x ** 2).mean())), max_abs=float(x.abs().max()))


MACLAREN_SKULL_FITS = 117  # 3 people x 39 runs against each person's run-01
THP_SKULL_FITS = 48  # 53 RQ5 scans of 5 people minus the 5 reference scans (CCF1 run-01)
# Session label = person code + site letters + a digit (IOWA1-3 pool to IOWA, as in RQ5); e.g.
# sub-THP0005_ses-THP0005IOWA3_run-02 -> site IOWA.
THP_KEY_RE = r"^sub-(?P<pid>THP\d+)_ses-(?P=pid)(?P<group>[A-Za-z]+)\d+_run-\d+$"
# v0.18, post hoc: visual QC of sub-THP0004/qc_bone_alignment.png showed failed registrations (head shifted and
# enlarged against the reference skin outline; skull +31.5 / +32.0 % while brain +0.4 / +0.6 %). Excluded from
# the drawn THP skull value only; the all-scans value is written next to it. v0.20 (2026-12-10): this list belongs to
# skull_thp_v1_20261209 only and is no longer a default; the excluded keys are passed explicitly (--skull-thp-exclude).
# The v2 run (skull_thp_v2_20261210, repaired registration; Kate: exclude nothing) is used with 'none'.
THP_SKULL_EXCLUDED_V1 = ("sub-THP0004_ses-THP0004JHU1_run-01", "sub-THP0004_ses-THP0004JHU1_run-02")


def maclaren_skull_repeat(folder: Path, n_fits: int = MACLAREN_SKULL_FITS) -> tuple[float, int]:
    """Maclaren skull-cap repeat (v0.18): pooled within-person SD of 100 ln(scale^3) over each person's 40 scans,
    the reference scan (run-01) = 0 (keys sub-XX_run-YY); one scanner, so a same-scanner repeat only."""
    d = load_skull_fits(folder, "sub-*/bone_vs_brain.tsv", n_fits)
    return pooled_within(d, "person", "skull")


def thp_site(keys: pd.Series) -> pd.Series:
    """Site of a THP scan key (letters before the trailing digit of the session label, upper case); stops when any
    key does not parse, so a wrong pattern can never silently drop scans."""
    parts = keys.str.extract(THP_KEY_RE)
    if parts["group"].isna().any():
        raise SystemExit(f"unparsed THP key(s): {keys[parts['group'].isna()].tolist()[:3]}")
    return parts["group"].str.upper()


def thp_skull(folder: Path, excluded, n_fits: int = THP_SKULL_FITS, n_people: int = 5) -> dict:
    """THP skull-cap scanner offset (v0.18; exploratory, post hoc: computed after the pre-specified RQ5 test on
    THP). The ON-Harmony scanner formula of Fig 1 (as SRPBS): y = 100 ln(scale^3), minus the person's mean over
    all scans, mean per site with >= 2 scans, SD (ddof=1) of the site means; the 5 reference scans are 0 and the
    automatically flagged unstable fits are kept (as SRPBS). sd = without the excluded keys (drawn in Fig 1);
    sd_all = all 53 scans; sd_stable = without the excluded keys and without the unstable fits."""
    from onharmony_bone_summary import scanner_means  # noqa: PLC0415

    d = load_skull_fits(folder, "sub-*/bone_vs_brain.tsv", n_fits)
    d["group"] = thp_site(d["key"])
    if d["person"].nunique() != n_people:
        raise SystemExit(f"{folder}: {d['person'].nunique()} THP people, expected {n_people}")
    missing = set(excluded) - set(d["key"])
    if missing:
        raise SystemExit(f"{folder}: excluded THP keys not found: {sorted(missing)}")
    kept = d[~d["key"].isin(excluded)]
    unstable = kept["unstable"].astype(bool)
    m = scanner_means(kept, ["skull"])["skull"]
    return dict(sd=float(m.std(ddof=1)), n_sites=len(m), n_scans=len(kept),
                sd_all=float(scanner_means(d, ["skull"])["skull"].std(ddof=1)), n_scans_all=len(d),
                sd_stable=float(scanner_means(kept[~unstable], ["skull"])["skull"].std(ddof=1)),
                n_unstable=int(unstable.sum()), excluded=sorted(excluded), site_means=m.round(2).to_dict())


def protocol_split(y_pct, group) -> tuple[float, float]:
    """(within-group, between-group) parts of the SD (ddof=1) of y_pct; their squares add up to its square."""
    d = pd.DataFrame({"y": np.asarray(y_pct, float), "g": np.asarray(group)})
    if len(d) < 2 or d.isna().any().any():
        raise SystemExit("protocol split: need at least 2 complete rows")
    mean = d.groupby("g")["y"].transform("mean")
    within = ((d["y"] - mean) ** 2).sum() / (len(d) - 1)
    between = ((mean - d["y"].mean()) ** 2).sum() / (len(d) - 1)
    return float(np.sqrt(within)), float(np.sqrt(between))


def myc_skull_sd(bone_tsv: Path, n_sessions: int = 20) -> float:
    """SD (%) of the skull-cap volume factor over sessions; the reference session (not a row) is 0."""
    d = pd.read_csv(bone_tsv, sep="\t")
    if len(d) != n_sessions - 1 or d["key"].duplicated().any():
        raise SystemExit(f"{bone_tsv}: {len(d)} fits, expected {n_sessions - 1} unique")
    y = np.r_[0.0, 300.0 * np.log(d["skull_cap_scale"].to_numpy(float))]
    return float(y.std(ddof=1))


# Anchor: position_regression.tsv (myc_bone_diagnosis.py), all 20 Skyra, shell_vol, sd_after_position. That run
# uses simple percent, (scale^3 - 1) x 100, of a seed-1 refit; the budget uses 100 ln(scale^3) of the published
# median of 3 seeds. The anchor is therefore checked on the simple-percent values of the published scales.
MYC_SKULL_AFTER_POSITION_SIMPLE_PCT = 0.9523


def myc_skull_position_split(bone_tsv: Path, position_tsv: Path, n_sessions: int = 20) -> dict:
    """Split the MyConnectome skull SD into a head-position part and the rest (exploratory, post hoc; Kate's
    variant B, 2026-12-09).

    y = 100 ln(skull_cap_scale^3) per session, reference session = 0 (it is not a row of bone_tsv). y is fitted by
    least squares on cz, the brain-centre superior-inferior scanner position (mm) of head_position_scanner.tsv.
    Returns: raw = SD (ddof=1) of y; adjusted = SD of the residuals with ddof=2 (two fitted parameters), as
    position_regression.tsv; geometry = sqrt(raw^2 - adjusted^2), the part that keeps the drawn total equal to the
    raw SD; geometry_direct = SD (ddof=1) of the fitted values (= |r| raw; differs from geometry only by the ddof
    of the residual); slope (% per 10 mm), r and n. Every session must have exactly one fit (or be the reference)
    and exactly one position row. adjusted_simple_pct repeats the fit on (scale^3 - 1) x 100, only for the
    anchor against position_regression.tsv.
    """
    b = pd.read_csv(bone_tsv, sep="\t")
    if len(b) != n_sessions - 1 or b["key"].duplicated().any():
        raise SystemExit(f"{bone_tsv}: {len(b)} fits, expected {n_sessions - 1} unique")
    refs = b["reference"].unique()
    if len(refs) != 1 or refs[0] in set(b["key"]):
        raise SystemExit(f"{bone_tsv}: reference must be one session that is not a fitted row, got {list(refs)}")
    y = pd.Series(300.0 * np.log(b["skull_cap_scale"].to_numpy(float)), index=b["key"])
    y[refs[0]] = 0.0
    y_simple = pd.Series(100.0 * (b["skull_cap_scale"].to_numpy(float) ** 3 - 1.0), index=b["key"])
    y_simple[refs[0]] = 0.0
    pos = pd.read_csv(position_tsv, sep="\t")
    if pos["key"].duplicated().any() or set(pos["key"]) != set(y.index):
        raise SystemExit(f"{position_tsv}: position sessions differ from the {n_sessions} skull sessions "
                         f"(missing {sorted(set(y.index) - set(pos['key']))}, extra "
                         f"{sorted(set(pos['key']) - set(y.index))})")
    cz = pos.set_index("key")["cz"].loc[y.index].to_numpy(float)
    yy = y.to_numpy(float)
    slope, icpt = np.polyfit(cz, yy, 1)
    fitted = icpt + slope * cz
    raw = float(yy.std(ddof=1))
    adjusted = float(np.sqrt(((yy - fitted) ** 2).sum() / (len(yy) - 2)))
    ys = y_simple.loc[y.index].to_numpy(float)
    res_s = ys - np.polyval(np.polyfit(cz, ys, 1), cz)
    return dict(raw=raw, adjusted=adjusted, adjusted_simple_pct=float(np.sqrt((res_s ** 2).sum() / (len(ys) - 2))), geometry=float(np.sqrt(max(raw ** 2 - adjusted ** 2, 0.0))),
                geometry_direct=float(fitted.std(ddof=1)), slope_pct_per_10mm=float(10.0 * slope),
                r=float(np.corrcoef(cz, yy)[0, 1]), n=len(yy), reference=str(refs[0]))


def pooled_sd_plain(df: pd.DataFrame, group, col: str) -> tuple[float, int]:
    """Pooled within-group SD of an already-percent column, over groups with >= 2 rows."""
    num = den = 0.0
    n = 0
    for _, g in df.groupby(group):
        if len(g) >= 2:
            num += ((g[col] - g[col].mean()) ** 2).sum()
            den += len(g) - 1
            n += 1
    return (float(np.sqrt(num / den)) if den else np.nan), n


def rotation_sd(fl: pd.DataFrame, st: str) -> tuple[float, int]:
    """Pooled SD (%) of the 4 rotated copies (0, 1, 3, 5 degrees) of one image around their mean.

    fl has one row per (session, structure): r0 = volume of the unrotated copy, r1/r3/r5 = % change of the rotated
    copies from r0. The volume is summed over the structure's rows (bilateral; cortex = ctx- rows). Per session
    the SD (ddof=1) of 100 ln(volume) over the 4 copies; pooled as the root mean square over sessions.
    """
    keys = FLOOR[st]
    sub = fl[fl["structure"].str.startswith(keys)] if st == "cortex" else fl[fl["structure"].isin(keys)]
    if sub.empty:
        raise SystemExit(f"rotation: no rows for {st}")
    var = []
    for _, g in sub.groupby("session"):
        r0 = g["r0"].sum()
        vol = np.array([r0] + [(g["r0"] * (1 + g[c] / 100.0)).sum() for c in ("r1", "r3", "r5")])
        var.append(np.var(100.0 * np.log(vol), ddof=1))
    return float(np.sqrt(np.mean(var))), len(var)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("scans", "mrart", "mrart-bone", "segmenters", "floor", "skull-simon", "stats-onh", "stats-myc",
              "stats-simon", "m4raw", "bone-onh", "out"):
        p.add_argument(f"--{k}", required=True, type=Path)
    p.add_argument("--bone-myc", type=Path)
    p.add_argument("--position-myc", type=Path, help="head_position_scanner.tsv; needs --bone-myc")
    p.add_argument("--maclaren-out", type=Path, help="Maclaren FastSurfer out/ folder (v0.14); needs --maclaren-csv")
    p.add_argument("--maclaren-csv", type=Path, help="maclaren_fastsurfer_volumes.csv (anchor)")
    p.add_argument("--thp-components", type=Path, help="THP thp_variance_components.tsv of the RQ5 fit (v0.14)")
    p.add_argument("--skull-srpbs", type=Path, help="SRPBS skull run, primary reference (v0.15)")
    p.add_argument("--skull-srpbs-sensitivity", type=Path, help="SRPBS skull run, second reference (not drawn)")
    p.add_argument("--skull-m4raw", type=Path, help="M4Raw skull full run (v0.15); needs --skull-m4raw-rerun")
    p.add_argument("--skull-m4raw-rerun", type=Path, help="M4Raw reruns of the failed fits without the rigid step")
    p.add_argument("--skull-maclaren", type=Path, help="Maclaren skull run (v0.18)")
    p.add_argument("--skull-thp", type=Path, help="THP skull run (v0.18; exploratory, post hoc)")
    p.add_argument("--skull-thp-exclude", nargs="+", metavar="KEY",
                   help="required with --skull-thp (v0.20): THP fit keys left out of the drawn value, or 'none'")
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir; onharmony_bone_summary
    if bool(a.skull_m4raw) != bool(a.skull_m4raw_rerun):
        p.error("--skull-m4raw and --skull-m4raw-rerun go together")
    if a.skull_srpbs_sensitivity and not a.skull_srpbs:
        p.error("--skull-srpbs-sensitivity needs --skull-srpbs")
    if bool(a.maclaren_out) != bool(a.maclaren_csv):
        p.error("--maclaren-out and --maclaren-csv go together")
    if bool(a.skull_thp) != bool(a.skull_thp_exclude):
        p.error("--skull-thp and --skull-thp-exclude go together (pass 'none' to exclude nothing)")
    if a.skull_thp_exclude and "none" in a.skull_thp_exclude and len(a.skull_thp_exclude) > 1:
        p.error("--skull-thp-exclude: 'none' cannot be combined with keys")
    if a.position_myc and not a.bone_myc:
        p.error("--position-myc needs --bone-myc")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(ds, st, src, sd, how, src_file, status="measured", n=None, extra=None, mean=None):
        rows.append(dict(dataset=ds, structure=st, source=src, sd_pct=sd, mean_pct=mean, n=n, status=status,
                         how=how, input=str(src_file), extra=extra))

    sc = pd.read_csv(a.scans, sep="\t")
    s = sc[sc["dataset"] == "SIMON"]
    sk = pd.read_csv(a.skull_simon, sep="	")
    sk = sk[sk["ok"].astype(bool) & ~sk["unstable"].astype(bool)].copy()
    sk["skull"] = sk["skull_cap_scale"] ** 3  # volume factor of the skull-cap scale
    for st in STRUCT:
        v, n = pooled_within(s, "session", st)
        add("SIMON", st, "repeat", v, "pooled within-session SD, same-session repeats", a.scans, n=n)
        v, n = sd_of_means(sk, "scanner", f"{st}_ml")
        add("SIMON", st, "scanner", v, "SD of scanner-model means (models with >= 2 scans, skull-ok set)",
            a.skull_simon, n=n)
        if abs(v - TABLE_SIMON_SCANNER[st]) > 0.02:
            raise SystemExit(f"anchor: SIMON scanner SD {st} {v:.3f} vs table {TABLE_SIMON_SCANNER[st]}")
        # Kate's decision 2026-12-08 (post hoc): the repeat drawn for SIMON uses only the sessions whose scans
        # pass the skull fit (the same skull-ok set as the scanner SD); the all-sessions repeat above keeps
        # scans with a failed skull fit.
        v, n = pooled_within(sk, "session", f"{st}_ml")
        add("SIMON", st, "repeat_skull_ok", v, "pooled within-session SD, same-session repeats, sessions in the "
            "skull-ok set (post hoc)", a.skull_simon, n=n)
        if st == "hippocampus" and abs(v - CLAIM_C2_SIMON_HIP_REPEAT) > 0.06:
            raise SystemExit(f"anchor: SIMON hippocampus repeat (skull-ok) {v:.3f} vs claim C2 "
                             f"{CLAIM_C2_SIMON_HIP_REPEAT}")

    seg = pd.read_csv(a.segmenters, sep="\t")
    for st in STRUCT:
        off = np.r_[0.0, seg.loc[seg["structure"] == st, "mean_offset_pct"].to_numpy(float)]
        add("SIMON", st, "segmenter", float(np.std(off, ddof=1)),
            f"SD over {len(off)} methods of the mean offset from FastSurfer (FastSurfer = 0)", a.segmenters,
            status="partial", n=len(off))

    fl = pd.read_csv(a.floor, sep="	")
    for st in FLOOR:
        v, n = rotation_sd(fl, st)
        add("SIMON", st, "rotation", v, "RMS over sessions of the SD of 100 ln(volume) over 4 copies rotated "
            "0/1/3/5 degrees (FastSurfer)", a.floor, status="not_in_total", n=n)

    mr = pd.read_csv(a.mrart, sep="\t")
    mr = mr[mr["structure"].isin(MRART)]
    for (score, name), g in mr.groupby(["score", "structure"]):
        x = g["change_pct"].to_numpy(float)
        add(f"MR-ART score {score}", MRART[name], "motion", float(np.std(x, ddof=1)),
            "SD (ddof=1) of change_pct from the still scan, computed", a.mrart, n=len(x),
            extra=f"mean change {x.mean():+.2f}%; median |change| {np.median(np.abs(x)):.2f}%")
        if score == 3:  # comparison only (caption): without the scans Kate flagged as visibly broken
            y = g.loc[~g["kate_failure"].astype(bool), "change_pct"].to_numpy(float)
            add(f"MR-ART score {score}", MRART[name], "motion_without_flagged", float(np.std(y, ddof=1)),
                "SD (ddof=1) of change_pct, without kate_failure scans (comparison only, not drawn)", a.mrart,
                n=len(y), status="not_drawn", mean=float(y.mean()),
                extra=f"{len(x) - len(y)} flagged scans removed; mean change all scans {x.mean():+.2f}%")

    bone = pd.read_csv(a.mrart_bone, sep="\t")
    for score, g in bone.groupby("radiologist_score"):
        x = g["skull_cap_scale_volume_pct"].to_numpy(float)
        add(f"MR-ART score {score}", "skull", "motion", float(np.std(x, ddof=1)),
            "SD (ddof=1) of the skull measure change from the still scan", a.mrart_bone, n=len(x),
            extra=f"mean change {x.mean():+.3f}%; median |change| {np.median(np.abs(x)):.3f}%")
    v, n = pooled_within(sk, "session", "skull")
    add("SIMON", "skull", "repeat", v, "pooled within-session SD of the skull measure", a.skull_simon, n=n)
    v, n = sd_of_means(sk, "scanner", "skull")
    add("SIMON", "skull", "scanner", v, "SD of scanner-model means of the skull measure", a.skull_simon, n=n)

    rt = rounding_table(a.stats_onh, a.stats_myc, sc)
    rt.to_csv(a.out / "rounding_per_scan.tsv", sep="\t", index=False, float_format="%.4f")
    for (ds, st), g in rt.groupby(["dataset", "structure"]):
        src_dir = a.stats_onh if ds == "ON-Harmony" else a.stats_myc
        v, n = pooled_sd_plain(g, "person", "d_pct")
        add(ds, st, "rounding", v, "exploratory: pooled within-person SD of d = 100 ln(Volume_mm3 / (NVoxels x "
            "voxel volume)), FastSurfer aseg+DKT.stats", src_dir, status="inside_repeat", n=len(g),
            mean=float(g["d_pct"].mean()),
            extra=f"{n} people; mean offset {g['d_pct'].mean():+.2f}%; range {g['d_pct'].min():+.2f} to "
                  f"{g['d_pct'].max():+.2f}%")
        if ds == "ON-Harmony":
            v, n = pooled_sd_plain(g, ["person", "scanner"], "d_pct")
            add(ds, st, "rounding_same_scanner", v, "exploratory: pooled SD of d within person x scanner "
                "(same-scanner repeats)", src_dir, status="inside_repeat", n=n, mean=float(g["d_pct"].mean()),
                extra=f"{n} person x scanner groups with >= 2 scans")

    for st, (v, n) in m4raw_repeat(a.m4raw).items():
        if st == "hippocampus" and abs(v - 2.32) > 0.005:
            raise SystemExit(f"anchor: M4Raw hippocampus {v:.3f} vs 2.32")
        add("M4Raw", st, "repeat", v, "pooled within-person SD of 3 single repetitions, SynthSeg robust", a.m4raw, n=n)

    dirs = sorted(a.stats_simon.glob("*_orig"))
    if len(dirs) != 10:
        raise SystemExit(f"{a.stats_simon}: {len(dirs)} *_orig folders, expected 10")
    tabs = [read_stats(d / "stats" / "aseg+DKT.stats") for d in dirs]
    for st, sel in ROUND.items():
        x = []
        for t in tabs:
            m = t[sel(t["name"])]
            if len(m) != ROUND_NROWS[st]:
                raise SystemExit(f"SIMON {st}: {len(m)} stats rows, expected {ROUND_NROWS[st]}")
            x.append(100.0 * np.log(m["pv"].sum() / m["lab"].sum()))
        add("SIMON", st, "rounding_10_sessions", float(np.std(x, ddof=1)), "exploratory: SD of d over 10 sessions "
            "(mixed scanners)", a.stats_simon, status="not_drawn", n=len(x), mean=float(np.mean(x)))

    onh = pd.read_csv(a.bone_onh, sep="\t", index_col=0)
    onh = onh[(onh["definition"] == "table formulas") & (onh["scans"] == "all")]
    if len(onh) != 1:
        raise SystemExit(f"{a.bone_onh}: {len(onh)} 'table formulas / all' rows")
    for src, col in (("repeat", "repeat SD, median over cells"), ("scanner", "scanner SD, all scanners")):
        add("ON-Harmony", "skull", src, float(onh[col].iloc[0]), f"onharmony_bone_summary.py: {col}", a.bone_onh)
    if a.bone_myc:
        add("MyConnectome", "skull", "repeat", myc_skull_sd(a.bone_myc), "SD over 20 Skyra sessions of the skull "
            "measure", a.bone_myc, n=20)
    if a.position_myc:
        ps = myc_skull_position_split(a.bone_myc, a.position_myc)
        # tolerance 0.002: seed-1 refit vs median of 3 seeds (max 0.0002 in linear scale)
        if abs(ps["adjusted_simple_pct"] - MYC_SKULL_AFTER_POSITION_SIMPLE_PCT) > 0.002:
            raise SystemExit(f"anchor: MyConnectome skull after position (simple %) {ps['adjusted_simple_pct']:.4f} "
                             f"vs position_regression.tsv {MYC_SKULL_AFTER_POSITION_SIMPLE_PCT}")
        note = (f"reference {ps['reference']} = 0; slope {ps['slope_pct_per_10mm']:+.3f}% per 10 mm, r {ps['r']:+.3f}; "
                f"raw SD {ps['raw']:.4f}%; in simple percent as position_regression.tsv: after position "
                f"{ps['adjusted_simple_pct']:.4f}%")
        add("MyConnectome", "skull", "repeat_position_adjusted", ps["adjusted"], "exploratory, post hoc (variant B): "
            "SD of the residuals (ddof=2) of 100 ln(scale^3) after a linear fit on the head's superior-inferior "
            "scanner position cz", f"{a.bone_myc}; {a.position_myc}", n=ps["n"], extra=note)
        add("MyConnectome", "skull", "head_position", ps["geometry"], "exploratory, post hoc (variant B): head "
            "position / image geometry part, sqrt(raw^2 - adjusted^2), so the drawn total equals the raw SD",
            f"{a.bone_myc}; {a.position_myc}", n=ps["n"],
            extra=f"SD (ddof=1) of the fitted values {ps['geometry_direct']:.4f}%; {note}")

    myc = sc[(sc["dataset"] == "MyConnectome") & (sc["scanner"] == "Skyra") & (sc["hippocampus"] > 0)]
    spacing = myc.set_index("session")["voxel_mm"].round(2)
    series = {(st, "repeat"): 100.0 * np.log(myc.set_index("session")[st]) for st in STRUCT}
    for st, g in rt[rt["dataset"] == "MyConnectome"].groupby("structure"):
        series[(st, "rounding")] = g.set_index("session")["d_pct"]
    if a.bone_myc:
        b = pd.read_csv(a.bone_myc, sep="\t")
        y = pd.Series(300.0 * np.log(b["skull_cap_scale"].to_numpy(float)), index=b["key"].str.split("_").str[1])
        y[b["reference"].iloc[0].split("_")[1]] = 0.0
        if set(y.index) != set(spacing.index):
            raise SystemExit(f"{a.bone_myc}: sessions differ from the 20 table sessions")
        series[("skull", "repeat")] = y
    for (st, what), y in series.items():
        within, between = protocol_split(y, spacing.loc[y.index])
        add("MyConnectome", st, f"{what}_within_protocol", within, "within-voxel-size part of the SD of 20 sessions",
            a.scans, status="inside_repeat" if what == "rounding" else "measured", n=len(y))
        if what == "repeat":
            add("MyConnectome", st, "protocol", between, "between-voxel-size part of the SD of 20 sessions "
                "(protocol and period change together)", a.scans, n=len(y))

    if a.maclaren_out:
        for st, (v, n) in maclaren_repeat(a.maclaren_out, a.maclaren_csv).items():
            add("Maclaren", st, "repeat", v, "pooled within-person SD of 40 scans per person (label counts, "
                "FastSurfer aseg+DKT.stats)", a.maclaren_out, n=n)
    if a.thp_components:
        for st, p_ in thp_parts(a.thp_components).items():
            add("THP", st, "repeat", p_["repeat"], "RQ5 model: residual SD", a.thp_components, n=5)
            add("THP", st, "scanner", p_["scanner"], "RQ5 model: sqrt(site^2 + person-by-site^2)", a.thp_components,
                n=5)

    if a.skull_srpbs:
        for tag, folder, src_name, status in (("primary", a.skull_srpbs, "scanner", "measured"),
                                              ("sensitivity", a.skull_srpbs_sensitivity, "scanner_sensitivity",
                                               "not_drawn")):
            if folder is None:
                continue
            r = srpbs_skull_scanner(folder)
            add("SRPBS", "skull", src_name, r["sd"], f"{tag}: SD of site means of 100 ln(scale^3), person-centred "
                "(ON-Harmony scanner formula), reference scan = 0, unstable fits kept", folder, status=status,
                n=r["n_sites"], extra=f"reference {r['reference']}; {r['n_scans']} scans; {r['n_unstable']} unstable; "
                f"without unstable {r['sd_stable']:.4f}%; site means {r['site_means']}")
    if a.skull_m4raw:
        r = m4raw_skull_repeat(a.skull_m4raw, a.skull_m4raw_rerun)
        add("M4Raw", "skull", "repeat", r["sd"], "pooled within-person SD of 100 ln(scale^3) over 3 repetitions "
            "(rep1 = reference = 0); side walls of the upper skull only; 2 failed fits replaced by reruns without "
            "the rigid step", f"{a.skull_m4raw}; {a.skull_m4raw_rerun}", n=r["n_people"],
            extra=f"reruns {r['reruns']}; 60 fits: median {r['median']:+.3f}%, SD {r['sd_fits']:.3f}%, RMS "
                  f"{r['rms']:.3f}%, max |value| {r['max_abs']:.3f}%")
    if a.skull_maclaren:
        v, n = maclaren_skull_repeat(a.skull_maclaren)
        add("Maclaren", "skull", "repeat", v, "pooled within-person SD of 100 ln(scale^3) over 40 scans per person "
            "(run-01 = reference = 0); one scanner", a.skull_maclaren, n=n)
    if a.skull_thp:
        thp_excluded = () if a.skull_thp_exclude == ["none"] else tuple(a.skull_thp_exclude)
        r = thp_skull(a.skull_thp, excluded=thp_excluded)
        excl_txt = (f"; {len(r['excluded'])} fits excluded after visual QC (failed registration)" if r["excluded"]
                    else "; no fits excluded")
        how = ("exploratory, post hoc (after the RQ5 test): SD of site means of 100 ln(scale^3), person-centred "
               "(ON-Harmony scanner formula), reference CCF1 run-01 = 0, unstable fits kept")
        add("THP", "skull", "scanner", r["sd"], how + excl_txt, a.skull_thp, n=r["n_sites"],
            extra=f"{r['n_scans']} scans; excluded {r['excluded']}; {r['n_unstable']} unstable kept; without unstable "
                  f"{r['sd_stable']:.4f}%; site means {r['site_means']}")
        add("THP", "skull", "scanner_all_scans", r["sd_all"], how + "; all scans", a.skull_thp, status="not_drawn",
            n=r["n_sites"], extra=f"{r['n_scans_all']} scans")

    out = pd.DataFrame(rows)
    out.to_csv(a.out / "sources_long.tsv", sep="\t", index=False, float_format="%.4f")
    (a.out / "run_config_sources.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items() if v is not None}, indent=2))
    print(out.drop(columns=["input", "how"]).to_string())


if __name__ == "__main__":
    main()
