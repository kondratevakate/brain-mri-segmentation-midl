"""RQ4 tool x tool correlation of per-scanner deviations + SD ranking, from the Figure 3 (v32) estimators.

Per dataset x structure, each tool's scanner vector is the exact vector whose SD is drawn in Figure 3:
  SIMON: 100 ln(ml) over the 9 matrix-run sessions (rq4_extra_structures_v29.simon recipe, from its saved tables).
  SRPBS: rs.site_matrix (person-centred site means, log %), UTO excluded; the 7 c7 tools on rs.common_cells,
         fs74_cross / fs74_long on their own scans (rq4_fs_added_v32.cell).
  ON-Harmony: ro.scanner_offsets (additive person + scanner fit, rep 1); 6 tools on ro.complete_scans,
         fs8 / fs74_* on their own scans (rq4_fs_added_v32).
Each vector is centred on its own mean; every SD is asserted equal to figure/values.csv (<= 1e-3).
Raw r: Pearson on the common scanners. Residual r: first subtract, per scanner, the mean over all tools present
on that scanner (removes the shared scanner effect), then Pearson. Aggregates only are written.

v33 copy (2026-12-12): moved from a session scratchpad into the repo; every data path is an explicit CLI argument
(no path defaults). --srpbs-sites 9 --onh-scanners all8 without --extra-sync against the v32 values reproduces v1.
--srpbs-sites 10 (variant C, Kate 2026-12-12): SRPBS on all 10 sites, UTO included (SynthSeg UTO from the VM run).
--extra-sync KEY=DIR (repeatable): extra FreeSurfer sync roots, passed to stats_by_tool exactly as rq4_fs_added_v33.
--reference: Figure 3 values.csv; every drawn SD (3 datasets x 6 structures x 9 tools) must match (no skips).
--onh-scanners common6|all8 (audit B1, both computed for Kate to choose): see corr_dev.

    python -I rq4_tool_corr_v1.py --out NEW_DIR --v29-dir DATA/rq4_regions_v29_20261212 --reference VALUES_CSV
        --srpbs-sites 10 --srpbs-uto-dir DATA/rq4_srpbs_synthseg_uto_vm_v26_20261212
        --extra-sync srpbs=DATA/rq4_srpbs_sync_final_20261212/x/sync --onh-scanners common6|all8
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parents[1]  # the repo analysis/ folder (code, not data)
for p in (WT, WT / "v23_rq4", WT / "v24_p1", WT / "v24_rq4_srpbs", WT / "v24_rq4_onh", WT / "v28_rq4agg", WT / "v27"):
    sys.path.insert(0, str(p))
import rq4_onh as ro  # noqa: E402
import rq4_srpbs as rs  # noqa: E402
import rq4_extra_structures_v29 as rx  # noqa: E402
import rq4_fs_added_v32 as r32  # noqa: E402

STR6 = ["cerebellar_cortex", "lat_ventricles", "caudate", "hippocampus", "accumbens", "amygdala"]
TOOLS = ["fs74_cross", "fs74_long", "fs8", "samseg", "fastsurfer", "synthseg", "tigerbx",
         "brainchop_mindmap", "brainchop_mindsnap"]
LAB = {"fs74_cross": "FS 7.4 cross", "fs74_long": "FS 7.4 long", "fs8": "FS 8", "samseg": "SAMSEG",
       "fastsurfer": "FastSurfer", "synthseg": "SynthSeg 2.0", "tigerbx": "TigerBX",
       "brainchop_mindmap": "bc mindmap", "brainchop_mindsnap": "bc mindsnap"}
DSN = {"simon": "SIMON", "srpbs": "SRPBS", "onh": "ON-Harmony"}
ONH_COMMON_N: set = set()   # scanners with all 9 tools per ON-Harmony structure (common6 mode)


def simon_vectors(V29: Path) -> dict:
    old = pd.read_csv(rx.IN["simon_per_session"], sep="\t")
    ext = pd.read_csv(V29 / "simon/per_session_extra.tsv", sep="\t")
    sessions = json.loads((rx.IN["simon_matrix_run"] / "summary.json").read_text())["meta"]["scanner_order"]
    out = {}
    for k in STR6:
        src = ext if k in rx.EXTRA else old
        y = 100 * np.log(src[src.structure == k].pivot(index="method", columns="session", values="ml")
                         .loc[TOOLS, sessions])
        assert not y.isna().any().any()
        out[k] = y.T  # sessions x tools
    return out


def srpbs_tables(V29: Path, sites: int, uto_dir: Path | None) -> pd.DataFrame:
    """Person-level SRPBS volumes of the 7 c7 tools (5 old + 7 extra structures).
    sites=9: v1 tables, UTO dropped. sites=10 (variant C, Kate 2026-12-12): the old 5 structures from
    uto_dir/volumes_long_c7_10sites.tsv (adds SynthSeg on the 6 UTO scans run on the VM); the extra structures of
    those 6 SynthSeg UTO scans from uto_dir/synthseg_volumes_86.csv with the v29 recipe (rx.segextra_named), each
    checked against the 10-site old table on the 4 old structures."""
    ext = pd.read_csv(V29 / "srpbs/volumes_long_extra_c7.tsv", sep="\t", dtype={"scanner": str})
    if sites == 9:
        old = pd.read_csv(rx.IN["srpbs_volumes_old"], sep="\t", dtype={"scanner": str})
        d = pd.concat([old, ext], ignore_index=True)
        return d[d.scanner != "UTO"]
    if sites != 10 or uto_dir is None:
        raise SystemExit("--srpbs-sites 10 needs --srpbs-uto-dir")
    old = pd.read_csv(uto_dir / "volumes_long_c7_10sites.tsv", sep="\t", dtype={"scanner": str})
    oldi = old.set_index(["tool", "person", "scanner", "structure"])["ml"]
    have = set(map(tuple, ext[ext.tool == "synthseg"][["person", "scanner"]].drop_duplicates().values))
    want = set(map(tuple, old[old.tool == "synthseg"][["person", "scanner"]].drop_duplicates().values))
    rows = []
    for _, v in pd.read_csv(uto_dir / "synthseg_volumes_86.csv").iterrows():
        ps = rs.parse_case(v["case"])
        if ps in have or ps not in want:
            continue
        m = rx.segextra_named("synthseg", v)
        rx.check_old(f"SRPBS synthseg {ps}", m, {k: oldi[("synthseg", *ps, k)] for k in rx.OLD4}, rx.OLD4)
        rows += [{"tool": "synthseg", "person": ps[0], "scanner": ps[1], "structure": k, "ml": float(m[k])}
                 for k in rx.EXTRA]
    add = pd.DataFrame(rows)
    got = set(map(tuple, add[["person", "scanner"]].drop_duplicates().values)) | have
    if got != want:
        raise SystemExit(f"SynthSeg extra structures missing for {sorted(want - got)}")
    print(f"SRPBS 10 sites: added extra-structure rows for {len(add) // len(rx.EXTRA)} SynthSeg cells")
    return pd.concat([old, ext, add], ignore_index=True)


def srpbs_vectors(stats, V29: Path, sites: int, uto_dir: Path | None = None) -> dict:
    d = srpbs_tables(V29, sites, uto_dir)
    c7 = rs.SETS["c7"]
    fs = {t: r32.long_table(stats["srpbs"], "srpbs", t) for t in ("fs74_cross", "fs74_long")}
    out = {}
    for k in STR6:
        dc = rs.common_cells(d[d.structure.isin([k] + rx.OLD5)], c7)
        m = rs.site_matrix(dc, c7, k)
        for t, ft in fs.items():
            if sites == 9:
                ft = ft[ft.scanner != "UTO"]
            mt = rs.site_matrix(ft, [t], k)
            m = m.join(mt, how="outer")
        if m.shape[0] != sites:
            raise SystemExit(f"SRPBS {k}: {m.shape[0]} sites, expected {sites}")
        out[k] = m
    return out


def onh_vectors(stats, V29: Path) -> dict:
    off = pd.read_csv(V29 / "onh/scanner_offsets_all6.tsv", sep="\t")
    fs = {t: r32.long_table(stats["onh"], "onh", t) for t in ("fs8", "fs74_cross", "fs74_long")}
    out = {}
    for k in STR6:
        m = off[off.structure == k].pivot(index="scanner", columns="tool", values="offset_logpct")
        for t, ft in fs.items():
            ft = ft[ft.rep == 1]
            m = m.join(ro.scanner_offsets(ft, [t], k), how="outer")
        out[k] = m
    return out


def pair_r(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    j = pd.concat([a, b], axis=1).dropna()
    n = len(j)
    if n < 3 or j.iloc[:, 0].std() == 0 or j.iloc[:, 1].std() == 0:
        return np.nan, n
    return float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]), n


def parse_extra(items: list[str]) -> dict:
    """--extra-sync KEY=DIR (repeatable) -> {key: [Path, ...]}, passed to stats_by_tool as rq4_fs_added_v33.py does."""
    extra = {}
    for e in items:
        if "=" not in e:
            raise SystemExit(f"--extra-sync {e!r}: expected KEY=DIR")
        k, v = e.split("=", 1)
        if k not in ("onh", "srpbs") or not Path(v).is_dir():
            raise SystemExit(f"--extra-sync {e!r}: key must be onh|srpbs and DIR must exist")
        extra.setdefault(k, []).append(Path(v))
    return extra


def all_vectors(stats, V29: Path, sites: int, uto_dir: Path | None) -> dict:
    return {"simon": simon_vectors(V29), "srpbs": srpbs_vectors(stats, V29, sites, uto_dir), "onh": onh_vectors(stats, V29)}


def corr_dev(ds: str, m: pd.DataFrame, onh_scanners: str) -> pd.DataFrame:
    """Centred per-scanner deviations used for the correlations.
    all8 (v1/v2): every tool centred over its own scanners; the per-scanner mean later skips missing tools.
    common6: ON-Harmony restricted to the scanners where all 9 tools ran, every tool re-centred over those.
    SIMON and SRPBS must be complete (all tools on all scanners) in both modes."""
    m = m[TOOLS]
    if ds != "onh":
        if m.isna().any().any():
            raise SystemExit(f"{ds}: incomplete scanner x tool table")
    elif onh_scanners == "common6":
        n_all = len(m)
        m = m.dropna(how="any")
        # 6 of 8 on 2026-12-12; may grow when the ON-Harmony FreeSurfer runs finish (the count goes to config.json)
        if len(m) < 5:
            raise SystemExit(f"ON-Harmony: only {len(m)} of {n_all} scanners have all 9 tools")
        ONH_COMMON_N.add(len(m))
    elif onh_scanners != "all8":
        raise SystemExit(f"--onh-scanners {onh_scanners!r}")
    return m - m.mean(axis=0)


def check_reference(ref: pd.DataFrame, sd: pd.DataFrame) -> int:
    """Every drawn SD (all datasets, structures, tools) must equal the reference within 1e-3; no cell may be
    unchecked: missing, duplicate or extra reference rows fail."""
    key = ["dataset", "structure", "tool"]
    if ref.duplicated(key).any():
        raise SystemExit("reference has duplicate dataset/structure/tool rows")
    m = sd.merge(ref[key + ["sd_over_scanners", "partial"]], on=key, how="outer", indicator=True)
    if (m._merge != "both").any():
        raise SystemExit("cells not in both reference and analysis:\n" + m[m._merge != "both"][key + ["_merge"]].to_string())
    d = (m.sd - m.sd_over_scanners).abs()
    if d.isna().any() or (d > 1e-3).any():
        bad = m[d.isna() | (d > 1e-3)]
        raise SystemExit("SD differs from reference:\n" + bad[key + ["sd", "sd_over_scanners"]].to_string())
    return len(m)


def main(out: Path, V29: Path, ref_path: Path, sites: int, uto_dir: Path | None, extra: dict,
         onh_scanners: str) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists")
    for pth in (V29, ref_path):
        if not pth.exists():
            raise SystemExit(f"input missing: {pth}")
    stats = r32.stats_by_tool(extra)
    vec = all_vectors(stats, V29, sites, uto_dir)
    ref = pd.read_csv(ref_path)
    ref = ref.assign(partial=ref.partial.astype(str).str.lower().isin(["true", "1"]))
    sd_rows, r_rows = [], []
    for ds, per in vec.items():
        for k, m in per.items():
            full = m[TOOLS] - m[TOOLS].mean(axis=0)   # the vectors drawn in Figure 3 (SD check)
            for t in TOOLS:
                sd_rows.append({"dataset": DSN[ds], "structure": k, "tool": t,
                                "sd": float(full[t].dropna().std(ddof=1)), "n_units": int(full[t].notna().sum())})
            dev = corr_dev(ds, m, onh_scanners)
            res = dev.sub(dev.mean(axis=1), axis=0)  # tool-specific part (scanner mean over present tools removed)
            for i, a in enumerate(TOOLS):
                for b in TOOLS[i + 1:]:
                    r_raw, n = pair_r(dev[a], dev[b])
                    r_res, _ = pair_r(res[a], res[b])
                    r_rows.append({"dataset": DSN[ds], "structure": k, "tool_a": a, "tool_b": b, "n_common": n,
                                   "flag_lt5": n < 5, "r_raw": r_raw, "r_resid": r_res,
                                   "n_tools_in_scanner_mean_min": int(dev.notna().sum(axis=1).min())})
    checks = check_reference(ref, pd.DataFrame(sd_rows))
    sd_rows = pd.DataFrame(sd_rows).merge(ref[["dataset", "structure", "tool", "partial"]],
                                          on=["dataset", "structure", "tool"]).to_dict("records")
    sd = pd.DataFrame(sd_rows)
    rr = pd.DataFrame(r_rows)
    out.mkdir(parents=True)
    sd.to_csv(out / "sd_cells.csv", index=False, float_format="%.4f")
    rr.to_csv(out / "pair_r_by_cell.csv", index=False, float_format="%.4f")
    # pooled
    pooled = rr.groupby(["tool_a", "tool_b"]).agg(
        n_cells=("r_raw", "count"), median_r_raw=("r_raw", "median"), cells_raw_gt05=("r_raw", lambda s: int((s > .5).sum())),
        median_r_resid=("r_resid", "median"), cells_resid_gt05=("r_resid", lambda s: int((s > .5).sum())),
        min_n_common=("n_common", "min")).reset_index()
    pooled.to_csv(out / "pair_r_pooled.csv", index=False, float_format="%.3f")
    perds = rr.groupby(["dataset", "tool_a", "tool_b"])[["r_raw", "r_resid"]].median().reset_index()
    perds.to_csv(out / "pair_r_median_by_dataset.csv", index=False, float_format="%.3f")
    # ranking on complete cells only
    comp = sd[~sd.partial].copy()
    comp["rank"] = comp.groupby(["dataset", "structure"]).sd.rank(method="average")
    comp["n_tools_in_cell"] = comp.groupby(["dataset", "structure"]).sd.transform("count")
    rank_all = comp.groupby("tool").agg(mean_rank=("rank", "mean"), n_cells=("rank", "count"),
                                         median_sd=("sd", "median")).sort_values("mean_rank")
    rank_ds = comp.pivot_table(index="tool", columns="dataset", values="rank", aggfunc="mean")
    msd_ds = comp.pivot_table(index="tool", columns="dataset", values="sd", aggfunc="median")
    rank_all.to_csv(out / "rank_overall.csv", float_format="%.3f")
    rank_ds.to_csv(out / "rank_by_dataset.csv", float_format="%.3f")
    msd_ds.to_csv(out / "median_sd_by_dataset.csv", float_format="%.3f")
    # rank on the cells where all 9 tools are complete (SIMON 6 + SRPBS 6 minus none? -> those with 9 tools)
    c9 = comp[comp.n_tools_in_cell == 9]
    r9 = c9.groupby("tool").agg(mean_rank=("rank", "mean"), n_cells=("rank", "count"), median_sd=("sd", "median"))
    r9.sort_values("mean_rank").to_csv(out / "rank_cells_with_all9.csv", float_format="%.3f")
    # heatmap of pooled residual median r
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = pd.DataFrame(np.nan, index=TOOLS, columns=TOOLS)
    C = M.copy()
    for _, r in pooled.iterrows():
        M.at[r.tool_a, r.tool_b] = M.at[r.tool_b, r.tool_a] = r.median_r_resid
        C.at[r.tool_a, r.tool_b] = C.at[r.tool_b, r.tool_a] = r.cells_resid_gt05
    fig_, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(M.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(9):
        for j in range(9):
            if i != j:
                ax.text(j, i, f"{M.iat[i, j]:.2f}\n{int(C.iat[i, j])}/{int(pooled.n_cells.max())}", ha="center",
                        va="center", fontsize=7, color="white" if abs(M.iat[i, j]) > .55 else "black")
    ax.set_xticks(range(9), [LAB[t] for t in TOOLS], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(9), [LAB[t] for t in TOOLS], fontsize=8)
    ax.set_title("Tool-specific scanner deviations: median Pearson r over 18 cells\n"
                 "(3 datasets x 6 structures; scanner mean over tools removed). Lower line: cells with r > 0.5",
                 fontsize=9)
    fig_.colorbar(im, ax=ax, shrink=.8, label="median r")
    fig_.tight_layout()
    fig_.savefig(out / "heatmap_resid_median_r.png", dpi=150)
    meta = {"stamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ"), "reference": str(ref_path), "v29_dir": str(V29),
            "command": sys.argv,
            "srpbs_sites": sites, "srpbs_uto_dir": str(uto_dir), "onh_scanners": onh_scanners, "onh_common_scanners_n": sorted(ONH_COMMON_N),
            "extra_sync": {k: [str(x) for x in v] for k, v in extra.items()},
            "sd_cells_checked_vs_reference": checks, "tol": 1e-3, "script": str(Path(__file__).resolve()),
            "skipped_partial_cells": int(sd.partial.sum()), "n_cells": int(len(sd))}
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    pd.set_option("display.width", 200)
    print(json.dumps(meta, indent=1))
    print(pooled.sort_values("median_r_resid", ascending=False).to_string(index=False))
    print(rank_all.to_string()); print(rank_ds.round(2).to_string()); print(msd_ds.round(2).to_string())
    print(r9.sort_values("mean_rank").round(2).to_string())
    print(perds.pivot_table(index=["tool_a", "tool_b"], columns="dataset", values="r_resid").round(2).to_string())
    print(rr.groupby("dataset").n_common.describe().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="new output folder (must not exist)")
    ap.add_argument("--v29-dir", type=Path, required=True, help="rq4_regions_v29_20261212 folder")
    ap.add_argument("--reference", type=Path, required=True,
                    help="Figure 3 values.csv; every drawn SD (162 cells) must match it within 1e-3")
    ap.add_argument("--srpbs-sites", type=int, choices=[9, 10], required=True,
                    help="9 = v1 (UTO out); 10 = variant C (UTO in, SynthSeg UTO from the VM run)")
    ap.add_argument("--srpbs-uto-dir", type=Path, help="rq4_srpbs_synthseg_uto_vm_v26_20261212 (needed for 10)")
    ap.add_argument("--extra-sync", action="append", default=[],
                    help="KEY=DIR, repeatable (onh=DIR, srpbs=DIR); sync roots with fs* stages, as rq4_fs_added_v33")
    ap.add_argument("--onh-scanners", choices=["common6", "all8"], required=True,
                    help="common6: ON-Harmony on the 6 scanners where all 9 tools ran, all re-centred there; "
                         "all8: every tool on its own scanners, per-scanner mean over the tools present (v1/v2)")
    a = ap.parse_args()
    if a.srpbs_sites == 9 and a.srpbs_uto_dir:
        raise SystemExit("--srpbs-uto-dir only with --srpbs-sites 10")
    main(a.out, a.v29_dir, a.reference, a.srpbs_sites, a.srpbs_uto_dir, parse_extra(a.extra_sync), a.onh_scanners)
