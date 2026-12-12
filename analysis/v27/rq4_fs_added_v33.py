"""RQ4 v33 (variant C, 2026-12-12): v32 with an explicit SRPBS site set, --srpbs-sites 9|10 (required, no default).
  9:  as v32 (UTO excluded; the 7 c7 tools copied from the v29 SD table; FS 7.4 cells without UTO).
  10: every SRPBS sub-cell over all 10 sites, UTO included. The 7 c7 tools are recomputed from person-level volumes:
      5 old structures = rq4_srpbs_synthseg_uto_vm_v26_20261212/volumes_long_c7_10sites.tsv (orch 26 analysis_C input,
      SynthSeg on the 6 UTO scans from the high-memory VM run); 7 extra structures = v29 volumes_long_extra_c7.tsv
      plus the 6 UTO SynthSeg rows of the VM synthseg_volumes.csv (rq4_extra_structures_v29.segextra_named; their
      4 old structures asserted equal to the 10-site table). Same estimator as v29: rq4_srpbs.common_cells over c7 on
      the structure + the 5 old ones, rq4_srpbs.site_matrix (person-centred site means, log %), centred over sites,
      SD ddof=1. Checks: the same code with UTO dropped reproduces the v29 SD table (<= 2e-3); the 5 old structures
      equal analysis_C_c7_10sites_UTOvm/sd_over_sites_per_tool.tsv (<= 2e-3); 10 sites, 85 common cells.
      FS 7.4 cross / long cells keep UTO scans (each tool on its own scans, as v32).
  SIMON and ON-Harmony cells are asserted equal to --reference (default: the v32 values) in both modes; with 10 sites
  the SRPBS cells are reported against the reference in srpbs_changed_vs_reference.csv (aggregates only).
Figure: fig_rq4_regions_by_motion_v33 (v32 layout; column label "Cerebellum").
v32 docstring: RQ4 v32: v31 compute drawn with fig_rq4_regions_by_motion_v32 (layout only); all drawn cells asserted equal to
the v31 values (or, with --reference, to any earlier values.csv). Earlier docstring: RQ4 v31 (= v30 compute, drawn with fig_rq4_regions_by_motion_v31: cortex excluded, highest = accumbens, amygdala;
shared cells asserted equal to the v30 values). v30 docstring: fill the "n/a" FreeSurfer cells of fig_rq4_regions_by_motion with the runs computed so far, then draw.

Added cells (tool x dataset), each tool on ITS OWN available scans (no common-case restriction with other tools):
  SRPBS:      fs74_cross, fs74_long      (planned 86 scans)
  ON-Harmony: fs8, fs74_cross, fs74_long (planned 165 scans)
Discovery of the FreeSurfer stats = rq4_agg_v28 (laptop pulls + VM tarballs under rq4_archive_v2_20261212, extracted
once into <agg-root>/raw; a stage case counts when <case>/stats/aseg.stats is non-empty), plus optional --extra-sync
roots (e.g. the SRPBS full-stream sync when it lands). Recipe: aseg rows L+R for the 11 subcortical structures
(rq4_extra_structures_v29.aseg_named), cortex = CortexVol (rq4_srpbs.fs8_measures); the 5 old structures of every
case are asserted equal (<= 1e-3 ml) to the latest rq4_agg_v28 run table where that run has the case.

Estimators: the same functions as the existing cells, unchanged.
  SRPBS: UTO excluded; rq4_srpbs.site_matrix (person-centred site means, log %), centred over sites, SD ddof=1.
  ON-Harmony: rep-1 scans; rq4_onh.scanner_offsets (additive person + scanner fit, log %), SD ddof=1 of the offsets.
A cell is left n/a (no row) if it has < 3 sites/scanners or < 2 people seen on >= 2 sites/scanners.
partial = n scans available < planned (asterisk in the figure).

Existing cells: the v29 SD tables are copied unchanged (existing tools keep their complete-scan sets); after drawing,
every v29 drawn value is asserted unchanged in the v30 values to 1e-3, and every v29 SD-table row likewise.
Only aggregates are written / printed (n people, n sites, n scans, SD); no per-subject rows leave this script.

    python -I rq4_fs_added_v30.py --out NEW_DIR --png-stem PATH_WITHOUT_SUFFIX [--extra-sync onh=DIR] [--extra-sync srpbs=DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent
for p in (A, A / "v23_rq4", A / "v24_p1", A / "v24_rq4_srpbs", A / "v24_rq4_onh", A / "v28_rq4agg", HERE):
    sys.path.insert(0, str(p))
import rq4_agg_v28 as ra  # noqa: E402
import rq4_onh as ro  # noqa: E402
import rq4_srpbs as rs  # noqa: E402
import rq4_extra_structures_v29 as rx  # noqa: E402
import fig_rq4_regions_by_motion_v33 as fg  # noqa: E402

D = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
AGG_ROOT = D / "rq4_agg_v28_20261212"
V29 = D / "rq4_regions_v29_20261212"
V29_FIG = D / "fig_rq4_regions_v32_20261212T0701Z" / "figure"   # default reference = v32 drawn values
SRPBS_10 = {"volumes": D / "rq4_srpbs_synthseg_uto_vm_v26_20261212/volumes_long_c7_10sites.tsv",
            "uto_synthseg_csv": D / "rq4_srpbs_synthseg_uto_vm_v26_20261212/synthseg_volumes.csv",
            "extra_v29": V29 / "srpbs/volumes_long_extra_c7.tsv",
            "analysis_c": D / "rq4_srpbs_7seg_v26_20261212/analysis_C_c7_10sites_UTOvm/sd_over_sites_per_tool.tsv"}
TOL_SD = 2e-3
MOTION = D / "p1_motion_profile_v6_20261210"
ADD = {"srpbs": ["fs74_cross", "fs74_long"], "onh": ["fs8", "fs74_cross", "fs74_long"]}
PLANNED = {"srpbs": 86, "onh": 165}
STRUCTS12 = fg.CANDIDATES   # 11 in v31 (no cortex)
TOL = 1e-3


def measures(p: Path) -> dict | None:
    old = rs.fs8_measures(p)
    if old is None:
        return None
    m = rx.aseg_named(ro.read_aseg_rows(p))
    m["cortex"] = old["cortex"]
    for k in ("hippocampus", "amygdala", "thalamus", "lat_ventricles"):
        if abs(m[k] - old[k]) > TOL:
            raise SystemExit(f"{p}: two recipes disagree on {k}")
    return m


def stats_by_tool(extra: dict) -> dict:
    """dataset -> tool -> {case: aseg.stats} (union of pulls, extracted tarballs, extra sync roots)."""
    ra.extract_all(AGG_ROOT)
    src = ra.sources(AGG_ROOT)
    out = {}
    for ds in ("onh", "srpbs"):
        _, after, _ = ra.union_stats(src[ds]["pull"], src[ds]["archive"] + extra.get(ds, []))
        out[ds] = {ra.STAGE_TOOL[st]: m for st, m in after.items()}
    return out


def long_table(stats: dict, ds: str, tool: str) -> pd.DataFrame:
    rows = []
    for c, p in sorted(stats.get(tool, {}).items()):
        m = measures(p)
        if m is None:
            continue
        if ds == "onh":
            per, sc, rep = ro.parse_case(c)
        else:
            (per, sc), rep = rs.parse_case(c), 1
        rows += [{"tool": tool, "case": c, "person": per, "scanner": sc, "rep": rep, "structure": k, "ml": float(m[k])}
                 for k in STRUCTS12]
    return pd.DataFrame(rows, columns=["tool", "case", "person", "scanner", "rep", "structure", "ml"])


def tie_to_v28(d: pd.DataFrame, ds: str) -> int:
    runs = sorted(x for x in AGG_ROOT.glob("run_*Z") if (x / ds / "volumes_long_v28.tsv").exists())
    ref = pd.read_csv(runs[-1] / ds / "volumes_long_v28.tsv", sep="\t", dtype={"scanner": str})
    keys = ["tool", "case", "structure"] if ds == "onh" else ["tool", "person", "scanner", "structure"]
    j = d.merge(ref, on=keys, suffixes=("", "_v28"))
    if len(j) and (j.ml - j.ml_v28).abs().max() > TOL:
        raise SystemExit(f"{ds}: volumes differ from {runs[-1]}")
    return int(len(j))


def cell(d: pd.DataFrame, ds: str, tool: str, srpbs_sites: int) -> tuple[list, dict]:
    n_avail = int(d.case.nunique())
    if ds == "srpbs" and srpbs_sites == 9:
        d = d[d.scanner != "UTO"]
    else:
        d = d[d.rep == 1]
    per_person = d.groupby("person").scanner.nunique()
    info = {"n_scans_available": n_avail, "n_planned": PLANNED[ds], "n_scans_used": int(d.case.nunique()),
            "n_people": int(d.person.nunique()), "n_people_2plus": int((per_person >= 2).sum()),
            "n_units": int(d.scanner.nunique()), "partial": n_avail < PLANNED[ds]}
    if info["n_units"] < 3 or info["n_people_2plus"] < 2:
        info["na_reason"] = f"{info['n_units']} sites/scanners, {info['n_people_2plus']} people on >= 2"
        return [], info
    rows = []
    for k in STRUCTS12:
        if ds == "srpbs":
            m = rs.site_matrix(d, [tool], k)
            sd = float((m - m.mean(axis=0))[tool].std(ddof=1))
        else:
            m = ro.scanner_offsets(d, [tool], k)
            sd = float(m[tool].std(ddof=1))
        if m.shape[0] != info["n_units"]:
            raise SystemExit(f"{ds} {tool} {k}: {m.shape[0]} units vs {info['n_units']}")
        rows.append({"structure": k, "tool": tool, "sd_over_scanners": sd, **{x: info[x] for x in info}})
    return rows, info


def srpbs_sd_table(sites: int) -> tuple[pd.DataFrame, dict]:
    """SD table of the 7 c7 tools over SRPBS sites (v29 estimator) from person-level volumes; aggregates returned."""
    old = pd.read_csv(SRPBS_10["volumes"], sep="\t", dtype={"scanner": str})
    ext = pd.read_csv(SRPBS_10["extra_v29"], sep="\t", dtype={"scanner": str})
    oldi = old.set_index(["tool", "person", "scanner", "structure"])["ml"]
    have = set(zip(ext.tool, ext.person, ext.scanner))
    new, n_uto = [], 0
    for _, v in pd.read_csv(SRPBS_10["uto_synthseg_csv"]).iterrows():
        p, s = rs.parse_case(v["case"])
        if s != "UTO":
            continue                                   # the VM control scan; v2 already has it
        if ("synthseg", p, s) in have:
            raise SystemExit(f"SRPBS synthseg UTO cell already in the v29 extra table")
        m = rx.segextra_named("synthseg", v)
        rx.check_old(f"SRPBS synthseg UTO", m, {k: oldi[("synthseg", p, s, k)] for k in rx.OLD4}, rx.OLD4)
        new += [{"tool": "synthseg", "person": p, "scanner": s, "structure": k, "ml": float(m[k])} for k in rx.EXTRA]
        n_uto += 1
    ext = pd.concat([ext, pd.DataFrame(new)], ignore_index=True)
    c_old = set(map(tuple, old[["tool", "person", "scanner"]].drop_duplicates().to_numpy()))
    c_ext = set(map(tuple, ext[["tool", "person", "scanner"]].drop_duplicates().to_numpy()))
    if c_old != c_ext:
        raise SystemExit(f"SRPBS: old-structure cells {len(c_old)} vs extra-structure cells {len(c_ext)}")
    union = pd.concat([old, ext], ignore_index=True)
    d = union if sites == 10 else union[union.scanner != "UTO"]
    tools = rs.SETS["c7"]
    sd = []
    for k in rx.OLD5 + rx.EXTRA:
        dc = rs.common_cells(d[d.structure.isin([k] + rx.OLD5)], tools)
        m = rs.site_matrix(dc, tools, k)
        cen = m - m.mean(axis=0)
        sd += [{"structure": k, "tool": t, "sd_over_scanners": float(cen[t].std(ddof=1)), "n_sites": int(m.shape[0]),
                "n_person_site_cells": int(dc.groupby(["person", "scanner"]).ngroups),
                "n_people": int(dc.person.nunique())} for t in tools]
    sd = pd.DataFrame(sd)
    want_sites, want_cells = (10, 85) if sites == 10 else (9, 78)
    if set(sd.n_sites) != {want_sites} or set(sd.n_person_site_cells) != {want_cells}:
        raise SystemExit(f"SRPBS {sites}: sites {set(sd.n_sites)}, common cells {set(sd.n_person_site_cells)}")
    return sd, {"n_tool_person_site_cells_union": len(c_old), "uto_synthseg_rows_added": n_uto,
                "n_sites": want_sites, "n_common_person_site_cells": want_cells,
                "n_people": sorted(set(sd.n_people))}


def srpbs_table_10(out: Path) -> tuple[Path, dict]:
    """10-site c7 SD table, after the two checks of the docstring."""
    nine, _ = srpbs_sd_table(9)
    v29 = pd.read_csv(V29 / "srpbs/sd_over_sites_per_tool_long.tsv", sep="\t")
    j = v29.merge(nine, on=["structure", "tool"], suffixes=("_v29", ""))
    if len(j) != len(v29) or (j.sd_over_scanners - j.sd_over_scanners_v29).abs().max() > TOL_SD:
        raise SystemExit("SRPBS: this loader with UTO dropped does not reproduce the v29 SD table")
    ten, info = srpbs_sd_table(10)
    ac = pd.read_csv(SRPBS_10["analysis_c"], sep="\t", index_col=0)
    worst = 0.0
    for k in rx.OLD5:
        for t in rs.SETS["c7"]:
            mine = float(ten[(ten.structure == k) & (ten.tool == t)].sd_over_scanners.iloc[0])
            worst = max(worst, abs(mine - float(ac.at[t, k])))
    if worst > TOL_SD:
        raise SystemExit(f"SRPBS 10 sites: differs from analysis_C by {worst}")
    info.update(v29_reproduced_max_abs=float((j.sd_over_scanners - j.sd_over_scanners_v29).abs().max()),
                analysis_c_max_abs=worst, analysis_c=str(SRPBS_10["analysis_c"]))
    p = out / "sd_srpbs_c7_10sites.tsv"
    ten.to_csv(p, sep="\t", index=False, float_format="%.4f")
    return p, info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--png-stem", required=True, type=Path)
    ap.add_argument("--extra-sync", action="append", default=[], help="onh=DIR or srpbs=DIR (sync root with fs* stages)")
    ap.add_argument("--orders", default="date")
    ap.add_argument("--reference", type=Path, default=V29_FIG / "values.csv", help="earlier values.csv to compare")
    ap.add_argument("--added-must-match", required=True, choices=["on", "off"],
                    help="on: the 5 added FS cells must also equal the reference (layout-only runs); off: only the "
                         "other cells are asserted, added cells are reported with their change (reruns on new scans)")
    ap.add_argument("--srpbs-sites", required=True, type=int, choices=[9, 10],
                    help="9: UTO excluded (as v32); 10: all SRPBS sites, UTO included (variant C); no default")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    extra = {}
    for e in a.extra_sync:
        k, v = e.split("=", 1)
        extra.setdefault(k, []).append(Path(v))
    stats = stats_by_tool(extra)
    old_tab = {"srpbs": V29 / "srpbs/sd_over_sites_per_tool_long.tsv", "onh": V29 / "onh/sd_per_tool.tsv"}
    a.out.mkdir(parents=True)
    srpbs_info = {"srpbs_sites": a.srpbs_sites}
    if a.srpbs_sites == 10:
        old_tab["srpbs"], more = srpbs_table_10(a.out)
        srpbs_info.update(more)
    tables, info = {}, {}
    for ds in ("srpbs", "onh"):
        old = pd.read_csv(old_tab[ds], sep="\t")
        if set(old.tool) & set(ADD[ds]):
            raise SystemExit(f"{ds}: v29 table already has an added tool")
        new = []
        for t in ADD[ds]:
            d = long_table(stats[ds], ds, t)
            tied = tie_to_v28(d[d.structure.isin(ra.STRUCTS)], ds)
            rows, inf = cell(d, ds, t, a.srpbs_sites) if len(d) else ([], {"n_scans_available": 0, "na_reason": "no scans"})
            inf["rows_tied_to_v28_run"] = tied
            info[f"{ds}|{t}"] = inf
            new += rows
        tab = pd.concat([old.assign(partial=False), pd.DataFrame(new)], ignore_index=True)
        chk = tab.iloc[:len(old)]
        if not np.allclose(chk.sd_over_scanners.to_numpy(), old.sd_over_scanners.to_numpy(), atol=TOL, rtol=0):
            raise SystemExit(f"{ds}: existing SD rows changed")
        p = a.out / f"sd_{ds}_v30.tsv"
        tab.to_csv(p, sep="\t", index=False, float_format="%.4f")
        tables[ds] = p
    (a.out / "added_cells_n.json").write_text(json.dumps(info, indent=1))
    (a.out / "srpbs_sites.json").write_text(json.dumps(srpbs_info, indent=1))
    fg.main(["--simon-sd", str(V29 / "simon/sd_per_tool.tsv"), "--srpbs-sd", str(tables["srpbs"]),
             "--onh-sd", str(tables["onh"]), "--motion-run", str(MOTION), "--png-stem", str(a.png_stem),
             "--values-dir", str(a.out / "figure"), "--spot-checks", "on", "--orders", a.orders,
             "--srpbs-sites", str(a.srpbs_sites)])
    # every v29 drawn cell unchanged
    v29 = pd.read_csv(a.reference)
    v30 = pd.read_csv(a.out / "figure" / "values.csv")
    j = v29.merge(v30, on=["structure", "dataset", "tool"], suffixes=("_29", "_30"), how="inner")
    if len(j) != 6 * 27 or len(v30) != 6 * 27:  # 6 columns x 9 tools x 3 datasets
        raise SystemExit(f"cells: {len(j)} shared, {len(v30)} drawn; expected 162")
    dsmap = {"SRPBS": "srpbs", "ON-Harmony": "onh"}
    j["added"] = [t in ADD.get(dsmap.get(d, ""), []) for d, t in zip(j.dataset, j.tool)]
    j["diff"] = (j.sd_over_scanners_29 - j.sd_over_scanners_30).abs()
    j["srpbs_resited"] = (j.dataset == "SRPBS") & (a.srpbs_sites == 10)   # all SRPBS cells change with 10 sites
    chk = (j if a.added_must_match == "on" else j[~j.added])
    chk = chk[~chk.srpbs_resited]
    if a.srpbs_sites == 10:
        if set(chk.dataset) != {"SIMON", "ON-Harmony"} or (chk.partial_29 != chk.partial_30).any():
            raise SystemExit("10 sites: SIMON / ON-Harmony cells not all asserted or partial flags changed")
        ch = j[j.dataset == "SRPBS"].rename(columns={"sd_over_scanners_29": "sd_reference",
                                                       "sd_over_scanners_30": "sd_over_scanners",
                                                       "partial_29": "partial_reference", "partial_30": "partial",
                                                       "column_30": "column"})
        ch["change"] = ch.sd_over_scanners - ch.sd_reference
        ch[["column", "structure", "tool", "sd_reference", "sd_over_scanners", "change", "partial_reference",
            "partial"]].sort_values(["column", "tool"]).to_csv(a.out / "srpbs_changed_vs_reference.csv",
                                                               index=False, float_format="%.4f")
    worst = float(chk["diff"].max())
    if worst > TOL or (a.added_must_match == "on" and (j.partial_29 != j.partial_30).any()):
        raise SystemExit(f"asserted drawn cells changed (max |diff| {worst})")
    added = j[j.added].rename(columns={"sd_over_scanners_30": "sd_over_scanners", "sd_over_scanners_29": "sd_reference",
                                       "partial_30": "partial", "column_30": "column"})
    for c in ("n_people", "n_people_2plus", "n_units", "n_scans_used", "n_scans_available"):
        added[c] = added[c + "_30"] if c + "_30" in added else added.get(c)
    summ = {"column_rule": fg.COLUMN_RULE_V31, "reference": str(a.reference),
            "assert_cells": {"n": int(len(chk)), "added_must_match": a.added_must_match, "max_abs_diff": worst,
                             "tol": TOL, "ok": True, "datasets": sorted(set(chk.dataset)), "added_max_abs_change": float(j[j.added]["diff"].max())},
            "n_added_drawn_cells": int(len(added)), "added_cells_n": info, "png_stem": str(a.png_stem),
            "stamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ"), "command": sys.argv,
            "sources": {k: [str(x) for x in v] for k, v in extra.items()},
            "srpbs": srpbs_info}
    (a.out / "summary_v30.json").write_text(json.dumps(summ, indent=1))
    added[["column", "structure", "dataset", "tool", "sd_over_scanners", "sd_reference", "partial", "n_people", "n_people_2plus",
           "n_units", "n_scans_used", "n_scans_available"]].to_csv(a.out / "added_cells_drawn.csv", index=False,
                                                                  float_format="%.4f")
    print(json.dumps(summ["assert_cells"]))
    print(json.dumps(info, indent=1))
    print(added[["column", "structure", "dataset", "tool", "sd_over_scanners", "sd_reference", "partial"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
