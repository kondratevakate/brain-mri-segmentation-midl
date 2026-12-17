"""RQ4 tool SD over sessions / sites / scanners for 7 more structures (v29), with the SAME estimators as the paper.

Extra structures (left + right where the atlas is lateralised): accumbens, brain_stem, caudate, cerebellar_cortex,
pallidum, putamen, ventral_dc. They are the structures of the motion profile (p1_motion_profile_v6) whose label means
the same region in every tool: the aseg label of FreeSurfer 7.4 / 8, FastSurfer and SAMSEG, and the same-named
label of SynthSeg 2.0, TigerBX (FreeSurfer label ids) and brainchop mindmap / mindsnap. Cerebral white matter is left
out: the FreeSurfer-family tools, FastSurfer and mindsnap carve the corpus callosum (and FreeSurfer / SAMSEG the WM
hypointensities) out of it, SynthSeg, TigerBX and mindmap do not, so the label is not the same region across tools.
A label a tool lacks would be n/a (no row), never 0; here every tool has all 7.

Raw inputs are the ones the existing extractions read (fig2_extract.py for SIMON, rq4_srpbs.py extract, rq4_onh.py
extract). Recipe check: for every case the 4 old structures (hippocampus, amygdala, thalamus, lateral ventricles)
recomputed here from the same raw file must equal the old long table (<= 1e-3 ml); this ties every extra row to the
exact case behind the old row. Estimators are the existing functions, unchanged:
  SIMON: SD (ddof=1) over the 9 sessions of the matrix run of 100 ln(volume) (fig_rq4_regions_by_motion_v28.simon).
  SRPBS: rq4_srpbs.common_cells + site_matrix: SD (ddof=1) of the tool's person-centred site means, set c7, 9 sites
         without UTO (variant A).
  ON-Harmony: rq4_onh.complete_scans + scanner_offsets: SD (ddof=1) of the 8 additive-fit scanner offsets, 6 tools.
The 5 old structures are re-run through the same code on the union table and asserted equal to the old SD tables
(3-decimal tables, tolerance 2e-3). Person-level SRPBS and ON-Harmony volumes stay in the output folder under
C:\\Projects\\data; only per-tool aggregates are printed.

    python -I rq4_extra_structures_v29.py --out NEW_DIR   (all input paths are constants below, from the old runs)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parents[0]
for p in ("v24_p1", "v23_rq4", "v24_rq4_srpbs", "v24_rq4_onh", ""):
    sys.path.insert(0, str(A / p) if p else str(A))
import rq4_confound_plots as rp  # noqa: E402
import rq4_onh as ro  # noqa: E402
import rq4_srpbs as rs  # noqa: E402

D = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
DS = Path("C:/Projects/data/datasets/neuroimaging")
IN = {
    "simon_per_session": D / "fig2_segmenters_simon_v2_20261208/fig2_v2_per_session.tsv",
    "simon_matrix_run": D / "p1_matrix_asym_v1_20261210/matrix_simon_v2",
    "simon_segprod_pull_tar": D / "segprod-simon-v1-20261203/pull.tar",
    "simon_fastsurfer_floor": D / "floor-fastsurfer-simon-20261130/out",
    "simon_segextra": D / "segextra-simon-v1-20261204",
    "srpbs_volumes_old": D / "rq4_srpbs_7seg_v26_20261212/volumes_long_c7.tsv",
    "srpbs_sd_old": D / "rq4_srpbs_7seg_v26_20261212/analysis_A_c7_9sites_noUTO/sd_over_sites_per_tool.tsv",
    "srpbs_segextra": D / "rq4_srpbs_segmenters_v1_20261210",
    "srpbs_synthseg_csv": D / "rq4_srpbs_synthseg_rerun_v2_20261211/synthseg_volumes.csv",
    "srpbs_samseg": D / "rq4_srpbs_fullset_v1_20261211/out/sync/samseg",
    "srpbs_fs8": DS / "srpbs-traveling-subjects/version-unverified/derived/freesurfer8-bucket-version-unverified/stats_only/freesurfer",
    "srpbs_fastsurfer_files": DS / "srpbs-traveling-subjects/version-unverified/derived/fastsurfer-bucket-20251210-version-unverified/files",
    "onh_volumes_old": D / "rq4_onharmony_segmenters_v1_20261210/out/volumes_long.tsv",
    "onh_sd_old": D / "rq4_onharmony_segmenters_v1_20261210/analysis_v1/sd_per_tool.tsv",
    "onh_seg_root": D / "rq4_onharmony_segmenters_v1_20261210/out",
    "onh_fastsurfer": DS / "on-harmony-ds004712/2.0.1/derived/fastsurfer-2.5.3-segonly-gpu-t4-v1/out",
}
EXTRA = ["accumbens", "brain_stem", "caudate", "cerebellar_cortex", "pallidum", "putamen", "ventral_dc"]
OLD4 = ["hippocampus", "amygdala", "thalamus", "lat_ventricles"]
OLD5 = OLD4 + ["cortex"]
ASEG = {"accumbens": "Accumbens-area", "caudate": "Caudate", "cerebellar_cortex": "Cerebellum-Cortex",
        "pallidum": "Pallidum", "putamen": "Putamen", "ventral_dc": "VentralDC"}
IDS = {"accumbens": [26, 58], "brain_stem": [16], "caudate": [11, 50], "cerebellar_cortex": [8, 47],
       "pallidum": [13, 52], "putamen": [12, 51], "ventral_dc": [28, 60], "hippocampus": [17, 53],
       "amygdala": [18, 54], "thalamus": [10, 49], "lat_ventricles": [4, 5, 43, 44]}
TOL_ML, TOL_SD = 1e-3, 2e-3


# ------------------------------------------------------------------------------------------- recipes
def aseg_named(r: dict) -> dict:
    """aseg names (mm3) -> ml: 7 extra + 4 old structures (thalamus: 'Thalamus' or FS 6 'Thalamus-Proper')."""
    lr = lambda n: r[f"Left-{n}"] + r[f"Right-{n}"]  # noqa: E731
    th = "Thalamus" if "Left-Thalamus" in r else "Thalamus-Proper"
    m = {k: lr(n) for k, n in ASEG.items()}
    m.update(brain_stem=r["Brain-Stem"], hippocampus=lr("Hippocampus"), amygdala=lr("Amygdala"), thalamus=lr(th),
             lat_ventricles=lr("Lateral-Ventricle") + lr("Inf-Lat-Vent"))
    return {k: v / 1000 for k, v in m.items()}


def segextra_named(model: str, v: pd.Series) -> dict:
    """One segextra volumes row (ml) -> 7 extra + 4 old structures."""
    if model == "synthseg":
        g = lambda n: v[f"left {n}"] + v[f"right {n}"]  # noqa: E731
        m = {"accumbens": g("accumbens area"), "brain_stem": v["brain-stem"], "caudate": g("caudate"),
             "cerebellar_cortex": g("cerebellum cortex"), "pallidum": g("pallidum"), "putamen": g("putamen"),
             "ventral_dc": g("ventral DC")}
    elif model == "tigerbx":
        m = {"accumbens": v["26_L_accumbens"] + v["58_R_accumbens"], "brain_stem": v["16_brain_stem"],
             "caudate": v["11_L_caudate"] + v["50_R_caudate"],
             "cerebellar_cortex": v["8_L_cerebellum_cortex"] + v["47_R_cerebellum_cortex"],
             "pallidum": v["13_L_pallidum"] + v["52_R_pallidum"], "putamen": v["12_L_putamen"] + v["51_R_putamen"],
             "ventral_dc": v["28_L_ventralDC"] + v["60_R_ventralDC"]}
    elif model == "brainchop_mindmap":
        m = {"accumbens": v["16_Accumbens-area"], "brain_stem": v["13_Brain-Stem"], "caudate": v["8_Caudate"],
             "cerebellar_cortex": v["6_Cerebellum-Cortex"], "pallidum": v["10_Pallidum"], "putamen": v["9_Putamen"],
             "ventral_dc": v["17_VentralDC"]}
    elif model == "brainchop_mindsnap":
        col = lambda n: [k for k in v.index if k.split("_", 1)[-1] == n][0]  # noqa: E731
        s2 = lambda n: v[col(f"Left-{n}")] + v[col(f"Right-{n}")]  # noqa: E731
        m = {k: s2(n) for k, n in ASEG.items()}
        m["brain_stem"] = v[col("Brain-Stem")]
    else:
        raise ValueError(model)
    old = rs.segextra_measures(model, v)
    m.update({k: old[k] for k in OLD4})
    return {k: float(x) for k, x in m.items()}


def mgz_named(lab_path: Path) -> dict:
    """FastSurfer aparcDKT+aseg.mgz voxel counts (ml), label ids as contrast_offset_multi / simon_bone_vs_brain."""
    img = nib.load(str(lab_path))
    lab = np.asarray(img.dataobj).astype(np.int32)
    vox = float(np.prod(img.header.get_zooms()[:3])) / 1000
    cnt = np.bincount(lab[lab >= 0].ravel())
    get = lambda ids: float(sum(cnt[i] if i < len(cnt) else 0 for i in ids)) * vox  # noqa: E731
    return {k: get(ids) for k, ids in IDS.items()}


# ------------------------------------------------------------------------------------------- checks
def check_old(name: str, mine: dict, old: dict, keys: list, tol: float = TOL_ML) -> None:
    for k in keys:
        if not abs(mine[k] - old[k]) <= tol:
            raise SystemExit(f"{name} {k}: recomputed {mine[k]} differs from the old table {old[k]}")


# ------------------------------------------------------------------------------------------- SIMON
def simon(stats_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (tool, session) the raw case whose 4 old structures equal fig2_v2_per_session; SD over the 9 sessions."""
    old = pd.read_csv(IN["simon_per_session"], sep="\t")
    summ = json.loads((IN["simon_matrix_run"] / "summary.json").read_text())
    sessions, tools = summ["meta"]["scanner_order"], list(rp.RQ4_METHODS)
    cand: dict = {}                                      # (tool, session) -> list of (case, measures)

    def add(tool, case, meas):
        cand.setdefault((tool, case.split("_")[0].split(".")[0]), []).append((case, meas))

    for d in sorted((stats_root / "fs74").glob("ses-*")):
        tool = "fs74_long" if d.name.endswith(".long.base") else "fs74_cross"
        add(tool, d.name, aseg_named(ro.read_aseg_rows(d / "stats" / "aseg.stats")))
    for d in sorted((stats_root / "fs8").glob("ses-*")):
        add("fs8", d.name, aseg_named(ro.read_aseg_rows(d / "stats" / "aseg.stats")))
    for d in sorted((stats_root / "samseg").glob("ses-*")):
        add("samseg", d.name, aseg_named(ro.read_measures(d / "samseg.stats")))
    for root in (stats_root / "fast", IN["simon_fastsurfer_floor"]):
        for p in sorted(root.glob("ses-*/stats/aseg+DKT.VINN.stats")):
            add("fastsurfer", p.parent.parent.name, aseg_named(ro.read_aseg_rows(p)))
    for m in rs.NEW4:
        t = pd.read_csv(IN["simon_segextra"] / f"{m}_volumes.csv")
        for _, v in t.iterrows():
            add(m, v["case"], segextra_named(m, v))
    rows, picked = [], {}
    for t in tools:
        for s in sessions:
            ref = old[(old.method == t) & (old.session == s)].set_index("structure")["ml"]
            hits = [(c, m) for c, m in cand.get((t, s), [])
                    if all(abs(m[k] - ref[k]) <= TOL_ML for k in OLD4)]
            cases = sorted({c for c, _ in hits})
            if not hits:
                raise SystemExit(f"SIMON {t} {s}: no raw case reproduces the old 4 structures")
            if len({tuple(round(m[k], 4) for k in EXTRA) for _, m in hits}) > 1:
                raise SystemExit(f"SIMON {t} {s}: several raw cases match with different extra volumes: {cases}")
            picked[f"{t}|{s}"] = cases
            rows += [{"method": t, "session": s, "structure": k, "ml": hits[0][1][k]} for k in EXTRA]
    vol = pd.DataFrame(rows)
    sd = []
    for k in EXTRA + OLD5:
        src = vol if k in EXTRA else old
        y = 100 * np.log(src[src.structure == k].pivot(index="method", columns="session", values="ml")
                         .loc[tools, sessions])
        if y.isna().any().any():
            raise SystemExit(f"SIMON {k}: incomplete 9 x 9 block")
        sd += [{"structure": k, "tool": t, "sd_over_scanners": float(x)} for t, x in y.std(axis=1, ddof=1).items()]
    sd = pd.DataFrame(sd)
    stored = pd.read_csv(IN["simon_matrix_run"] / "per_tool.tsv", sep="\t")
    for _, r in stored[stored.structure.isin(OLD5)].iterrows():
        mine = sd[(sd.structure == r.structure) & (sd.tool == r.tool)].sd_over_scanners.iloc[0]
        if not abs(mine - r.sd_over_scanners) <= TOL_SD:
            raise SystemExit(f"SIMON {r.structure} {r.tool}: {mine} vs per_tool.tsv {r.sd_over_scanners}")
    vol["picked_case"] = (vol.method + "|" + vol.session).map(lambda k: ";".join(picked[k]))
    return vol, sd


# ------------------------------------------------------------------------------------------- SRPBS
def srpbs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    old = pd.read_csv(IN["srpbs_volumes_old"], sep="\t", dtype={"scanner": str})
    oldi = old.set_index(["tool", "person", "scanner", "structure"])["ml"]
    cells = old[["tool", "person", "scanner"]].drop_duplicates()
    rows, n_checked = [], 0

    def take(tool, p, s, m):
        nonlocal n_checked
        key = (tool, p, s)
        if not ((cells.tool == tool) & (cells.person == p) & (cells.scanner == s)).any():
            return
        check_old(f"SRPBS {tool} {p} {s}", m, {k: oldi[(tool, p, s, k)] for k in OLD4}, OLD4)
        n_checked += 1
        rows.extend({"tool": tool, "person": p, "scanner": s, "structure": k, "ml": float(m[k])} for k in EXTRA)

    for m in rs.NEW4:
        src = IN["srpbs_synthseg_csv"] if m == "synthseg" else IN["srpbs_segextra"] / f"{m}_volumes.csv"
        for _, v in pd.read_csv(src).iterrows():
            p, s = rs.parse_case(v["case"])
            take(m, p, s, segextra_named(m, v))
    for st in sorted(IN["srpbs_samseg"].glob("*/samseg.stats")):
        if st.stat().st_size:
            p, s = rs.parse_case(st.parent.name)
            take("samseg", p, s, aseg_named(ro.read_measures(st)))
    for st in sorted(IN["srpbs_fs8"].glob("sub-*_ses-site*/stats/aseg.stats")):
        if st.stat().st_size:
            p, s = rs.parse_case(st.parent.parent.name)
            take("fs8", p, s, aseg_named(ro.read_aseg_rows(st)))
    for lab in sorted(IN["srpbs_fastsurfer_files"].glob("sub-*_ses-site*_aparcDKT+aseg.mgz")):
        case = lab.name.replace("_aparcDKT+aseg.mgz", "")
        p, s = rs.parse_case(case)
        take("fastsurfer", p, s, mgz_named(lab))
    new = pd.DataFrame(rows)
    got = new[["tool", "person", "scanner"]].drop_duplicates()
    if len(got) != len(cells):
        raise SystemExit(f"SRPBS: extra volumes for {len(got)} of {len(cells)} old tool-person-site cells")
    union = pd.concat([old, new], ignore_index=True)
    d = union[union.scanner != "UTO"]
    tools = rs.SETS["c7"]
    sd = []
    for k in OLD5 + EXTRA:
        dk = d[d.structure.isin([k] + OLD5)]
        dc = rs.common_cells(dk, tools)
        m = rs.site_matrix(dc, tools, k)
        cen = m - m.mean(axis=0)
        sd += [{"structure": k, "tool": t, "sd_over_scanners": float(cen[t].std(ddof=1)),
                "n_sites": int(m.shape[0]), "n_person_site_cells": int(dc.groupby(["person", "scanner"]).ngroups)}
               for t in tools]
    sd = pd.DataFrame(sd)
    tab = pd.read_csv(IN["srpbs_sd_old"], sep="\t", index_col=0)
    for k in OLD5:
        for t in tools:
            mine = sd[(sd.structure == k) & (sd.tool == t)].sd_over_scanners.iloc[0]
            if not abs(mine - tab.at[t, k]) <= TOL_SD:
                raise SystemExit(f"SRPBS {k} {t}: {mine} vs old table {tab.at[t, k]}")
    if set(sd.n_person_site_cells) != {78} or set(sd.n_sites) != {9}:
        raise SystemExit(f"SRPBS: common cells changed: {set(sd.n_person_site_cells)}, sites {set(sd.n_sites)}")
    return new, sd, {"cases_recipe_checked": n_checked}


# ------------------------------------------------------------------------------------------- ON-Harmony
def onh() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    old = pd.read_csv(IN["onh_volumes_old"], sep="\t")
    oldi = old.set_index(["tool", "case", "structure"])["ml"]
    have = set(zip(old.tool, old.case))
    rows, n_checked = [], 0

    def take(tool, case, m):
        nonlocal n_checked
        if (tool, case) not in have:
            return
        check_old(f"ON-H {tool} {case}", m, {k: oldi[(tool, case, k)] for k in OLD4}, OLD4)
        n_checked += 1
        p, s, rep = ro.parse_case(case)
        rows.extend({"tool": tool, "case": case, "person": p, "scanner": s, "rep": rep, "structure": k,
                     "ml": float(m[k])} for k in EXTRA)

    root = IN["onh_seg_root"]
    for m in rs.NEW4:
        for _, v in pd.read_csv(root / f"{m}_volumes.csv").iterrows():
            take(m, v["case"], segextra_named(m, v))
    for st in sorted((root / "samseg").glob("*/samseg.stats")):
        take("samseg", st.parent.name, aseg_named(ro.read_measures(st)))
    for st in sorted(IN["onh_fastsurfer"].glob("*/stats/aseg+DKT.VINN.stats")):
        take("fastsurfer", st.parent.parent.name, aseg_named(ro.read_aseg_rows(st)))
    new = pd.DataFrame(rows)
    if len(new[["tool", "case"]].drop_duplicates()) != len(have):
        raise SystemExit("ON-H: extra volumes missing for some old tool-case pairs")
    union = pd.concat([old, new], ignore_index=True)
    tools = ro.ALL6
    sd, offs = [], []
    for k in OLD5 + EXTRA:
        dc = ro.complete_scans(union[union.structure.isin([k] + OLD5)], tools)
        m = ro.scanner_offsets(dc, tools, k)
        if m.shape[0] != 8:
            raise SystemExit(f"ON-H {k}: {m.shape[0]} scanners")
        sd += [{"structure": k, "tool": t, "sd_over_scanners": float(m[t].std(ddof=1)),
                "n_rep1_scans": int(dc[dc.rep == 1].case.nunique())} for t in tools]
        offs += [{"structure": k, "tool": t, "scanner": s_, "offset_logpct": float(x)}
                 for t in tools for s_, x in m[t].items()]
    sd = pd.DataFrame(sd)
    tab = pd.read_csv(IN["onh_sd_old"], sep="\t")
    for _, r in tab.iterrows():
        mine = sd[(sd.structure == r.structure) & (sd.tool == r.tool)].sd_over_scanners.iloc[0]
        if not abs(mine - r.sd_over_scanners) <= TOL_SD:
            raise SystemExit(f"ON-H {r.structure} {r.tool}: {mine} vs old table {r.sd_over_scanners}")
    if len(set(sd.n_rep1_scans)) != 1:
        raise SystemExit(f"ON-H: complete rep-1 scans differ by structure: {set(sd.n_rep1_scans)}")
    return new, sd, pd.DataFrame(offs), {"cases_recipe_checked": n_checked}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--simon-stats-root", required=True, type=Path,
                    help="aseg/samseg/FastSurfer stats files extracted from segprod pull.tar (out/ folder)")
    a = ap.parse_args(argv)
    for k in ("simon", "srpbs", "onh"):
        if (a.out / k).exists():
            raise SystemExit(f"{a.out / k} exists; results go to a new folder")
    sv, ssd = simon(a.simon_stats_root)
    rv, rsd, rinfo = srpbs()
    ov, osd, ooff, oinfo = onh()
    for k in ("simon", "srpbs", "onh"):
        (a.out / k).mkdir(parents=True)
    sv.to_csv(a.out / "simon/per_session_extra.tsv", sep="\t", index=False, float_format="%.4f")
    ssd.to_csv(a.out / "simon/sd_per_tool.tsv", sep="\t", index=False, float_format="%.4f")
    rv.to_csv(a.out / "srpbs/volumes_long_extra_c7.tsv", sep="\t", index=False, float_format="%.4f")  # person-level
    rsd.to_csv(a.out / "srpbs/sd_over_sites_per_tool_long.tsv", sep="\t", index=False, float_format="%.4f")
    ov.to_csv(a.out / "onh/volumes_long_extra.tsv", sep="\t", index=False, float_format="%.4f")
    osd.to_csv(a.out / "onh/sd_per_tool.tsv", sep="\t", index=False, float_format="%.4f")
    ooff.to_csv(a.out / "onh/scanner_offsets_all6.tsv", sep="\t", index=False, float_format="%.4f")
    info = {"inputs": {k: str(v) for k, v in IN.items()}, "simon_stats_root": str(a.simon_stats_root),
            "extra_structures": EXTRA, "srpbs": rinfo, "onh": oinfo, "command": sys.argv,
            "asserted": "old 4 structures per case (<= 1e-3 ml); old 5 structures' SDs vs old tables (<= 2e-3)"}
    (a.out / "config.json").write_text(json.dumps(info, indent=1))
    for name, sd in (("SIMON", ssd), ("SRPBS", rsd), ("ON-Harmony", osd)):
        print(name)
        print(sd.pivot(index="tool", columns="structure", values="sd_over_scanners").round(2).to_string())


if __name__ == "__main__":
    main()
