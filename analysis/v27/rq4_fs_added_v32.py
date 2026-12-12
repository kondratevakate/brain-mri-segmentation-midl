"""RQ4 v32: v31 compute drawn with fig_rq4_regions_by_motion_v32 (layout only); all drawn cells asserted equal to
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
import fig_rq4_regions_by_motion_v32 as fg  # noqa: E402

D = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
AGG_ROOT = D / "rq4_agg_v28_20261212"
V29 = D / "rq4_regions_v29_20261212"
V29_FIG = D / "fig_rq4_regions_v31_20261212T0648Z" / "figure"   # default reference = v31 drawn values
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


def cell(d: pd.DataFrame, ds: str, tool: str) -> tuple[list, dict]:
    n_avail = int(d.case.nunique())
    if ds == "srpbs":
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
    tables, info = {}, {}
    for ds in ("srpbs", "onh"):
        old = pd.read_csv(old_tab[ds], sep="\t")
        if set(old.tool) & set(ADD[ds]):
            raise SystemExit(f"{ds}: v29 table already has an added tool")
        new = []
        for t in ADD[ds]:
            d = long_table(stats[ds], ds, t)
            tied = tie_to_v28(d[d.structure.isin(ra.STRUCTS)], ds)
            rows, inf = cell(d, ds, t) if len(d) else ([], {"n_scans_available": 0, "na_reason": "no scans"})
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
    fg.main(["--simon-sd", str(V29 / "simon/sd_per_tool.tsv"), "--srpbs-sd", str(tables["srpbs"]),
             "--onh-sd", str(tables["onh"]), "--motion-run", str(MOTION), "--png-stem", str(a.png_stem),
             "--values-dir", str(a.out / "figure"), "--spot-checks", "on", "--orders", a.orders])
    # every v29 drawn cell unchanged
    v29 = pd.read_csv(a.reference)
    v30 = pd.read_csv(a.out / "figure" / "values.csv")
    j = v29.merge(v30, on=["structure", "dataset", "tool"], suffixes=("_29", "_30"), how="inner")
    if len(j) != 6 * 27 or len(v30) != 6 * 27:  # 6 columns x 9 tools x 3 datasets
        raise SystemExit(f"cells: {len(j)} shared, {len(v30)} drawn; expected 162")
    dsmap = {"SRPBS": "srpbs", "ON-Harmony": "onh"}
    j["added"] = [t in ADD.get(dsmap.get(d, ""), []) for d, t in zip(j.dataset, j.tool)]
    j["diff"] = (j.sd_over_scanners_29 - j.sd_over_scanners_30).abs()
    chk = j if a.added_must_match == "on" else j[~j.added]
    worst = float(chk["diff"].max())
    if worst > TOL or (a.added_must_match == "on" and (j.partial_29 != j.partial_30).any()):
        raise SystemExit(f"asserted drawn cells changed (max |diff| {worst})")
    added = j[j.added].rename(columns={"sd_over_scanners_30": "sd_over_scanners", "sd_over_scanners_29": "sd_reference",
                                       "partial_30": "partial", "column_30": "column"})
    for c in ("n_people", "n_people_2plus", "n_units", "n_scans_used", "n_scans_available"):
        added[c] = added[c + "_30"] if c + "_30" in added else added.get(c)
    summ = {"column_rule": fg.COLUMN_RULE_V31, "reference": str(a.reference),
            "assert_cells": {"n": int(len(chk)), "added_must_match": a.added_must_match, "max_abs_diff": worst,
                             "tol": TOL, "ok": True, "added_max_abs_change": float(j[j.added]["diff"].max())},
            "n_added_drawn_cells": int(len(added)), "added_cells_n": info, "png_stem": str(a.png_stem),
            "stamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ"), "command": sys.argv,
            "sources": {k: [str(x) for x in v] for k, v in extra.items()}}
    (a.out / "summary_v30.json").write_text(json.dumps(summ, indent=1))
    added[["column", "structure", "dataset", "tool", "sd_over_scanners", "sd_reference", "partial", "n_people", "n_people_2plus",
           "n_units", "n_scans_used", "n_scans_available"]].to_csv(a.out / "added_cells_drawn.csv", index=False,
                                                                  float_format="%.4f")
    print(json.dumps(summ["assert_cells"]))
    print(json.dumps(info, indent=1))
    print(added[["column", "structure", "dataset", "tool", "sd_over_scanners", "sd_reference", "partial"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
