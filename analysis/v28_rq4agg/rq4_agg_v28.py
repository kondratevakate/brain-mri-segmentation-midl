"""RQ4 aggregation v28 (orch 28, 2026-12-12): union of the laptop-pulled FreeSurfer full-set results and the final
VM sync tarballs, then the existing RQ4 estimators (rq4_onh.cmd_analyze, rq4_srpbs.cmd_analyze) on the union.

Rerunnable: every run writes to a new folder <root>/run_<UTC stamp>; tarballs are extracted once into
<root>/raw/<role>__<tarball stem>/ (own empty dir, member paths checked, data filter). Nothing old is overwritten.

Sources (auto-discovered at run time, so the rerun after rq4fs-onh-a lands picks up new pulls and tarballs):
  laptop pulls   <data>/rq4_onharmony_fullset_v1_20261211/<role>/out/sync, <data>/rq4_srpbs_fullset_v1_20261211/out/sync
  tarballs       <data>/rq4_archive_v2_20261212/<role>/*.tgz (sync/ and state/ only)
Per stage (fs8, fs74x -> fs74_cross, fs74long -> fs74_long) a case counts when <case>/stats/aseg.stats exists;
an empty FS stats file counts as missing (rq4_srpbs.fs8_measures returns None). Recipe: rq4_srpbs.fs8_measures
(aseg rows L+R, cortex = CortexVol), the SIMON fig2_extract recipe for fs74 and fs8; checked against the SIMON
fs74/fs8 values of fig2_v2_per_session.tsv from the SIMON segprod pull.tar (max |diff| must be <= 1e-3 ml).

Runs on the union volume tables (only aggregates are printed; per-subject tables stay under <data>):
  paper reproductions (same args as the paper runs, new volume table): ON-H analysis_v1 and analysis_v1_no_mr750;
  SRPBS c5 (10 sites), c7 (UTO excluded), c6 (10 sites).
  extensions: ON-H all6 + fs8 (+ fs74_cross, + fs74_long); SRPBS c7 + fs74_cross (+ fs74_long), UTO excluded.

usage: python -I rq4_agg_v28.py --root <data>/rq4_agg_v28_20261212
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent
for p in (A, A / "v23_rq4", A / "v24_p1", A / "v24_rq4_srpbs", A / "v24_rq4_onh"):
    sys.path.insert(0, str(p))
import rq4_onh as ro  # noqa: E402
import rq4_srpbs as rs  # noqa: E402

DATA = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
ONH_PULL = DATA / "rq4_onharmony_fullset_v1_20261211"
SRPBS_PULL = DATA / "rq4_srpbs_fullset_v1_20261211" / "out" / "sync"
ARCHIVE = DATA / "rq4_archive_v2_20261212"
ONH_VOL = DATA / "rq4_onharmony_segmenters_v1_20261210" / "out" / "volumes_long.tsv"
SRPBS_C7 = DATA / "rq4_srpbs_7seg_v26_20261212" / "volumes_long_c7.tsv"
SRPBS_C5 = DATA / "rq4_srpbs_segmenters_v1_20261210" / "volumes_long_c5.tsv"
SIMON_TSV = DATA / "fig2_segmenters_simon_v2_20261208" / "fig2_v2_per_session.tsv"
SIMON_PULL = DATA / "segprod-simon-v1-20261203" / "pull.tar"
SEED, NBOOT = 20261211, 2000
STAGE_TOOL = {"fs8": "fs8", "fs74x": "fs74_cross", "fs74long": "fs74_long"}
ONH_N, SRPBS_N = 165, 86
STRUCTS = ["hippocampus", "amygdala", "thalamus", "lat_ventricles", "cortex"]


# ------------------------------------------------------------------------------------------- extraction
def safe_extract(tgz: Path, dest: Path) -> int:
    """Extract sync/ and state/ members of an untrusted tarball into dest (must not exist). Returns member count."""
    if dest.exists():
        return -1
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        raise SystemExit(f"{tmp} exists from an interrupted run; inspect and remove it by hand")
    tmp.mkdir(parents=True)
    n = 0
    with tarfile.open(tgz, "r:gz") as tf:
        members = []
        for m in tf.getmembers():
            pp = PurePosixPath(m.name)
            if pp.is_absolute() or ".." in pp.parts or not pp.parts or pp.parts[0] not in ("sync", "state"):
                raise SystemExit(f"{tgz.name}: unexpected member path {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise SystemExit(f"{tgz.name}: link or special member {m.name!r}")
            members.append(m)
        tf.extractall(tmp, members=members, filter="data")
        n = len(members)
    tmp.rename(dest)
    return n


def extract_all(root: Path) -> dict:
    out = {}
    for tgz in sorted(ARCHIVE.glob("*/*.tgz")):
        dest = root / "raw" / f"{tgz.parent.name}__{tgz.name.split('.')[0]}"
        n = safe_extract(tgz, dest)
        out[str(tgz)] = {"dest": str(dest), "members": n if n >= 0 else "already extracted"}
    return out


# ------------------------------------------------------------------------------------------- stats discovery
def find_stats(sync: Path) -> dict:
    """stage -> {case: aseg.stats path} for one sync root."""
    res = {}
    for stage in STAGE_TOOL:
        d = sync / stage
        if not d.is_dir():
            continue
        for p in d.rglob("stats/aseg.stats"):
            case = p.parent.parent.name.split(".")[0]
            res.setdefault(stage, {})[case] = p
    return res


def sources(root: Path) -> dict:
    """dataset -> {'pull': [sync roots], 'archive': [sync roots]}."""
    s = {"onh": {"pull": sorted(ONH_PULL.glob("*/out/sync")), "archive": []},
         "srpbs": {"pull": [SRPBS_PULL] if SRPBS_PULL.is_dir() else [], "archive": []}}
    for d in sorted((root / "raw").glob("*__*")):
        role = d.name.split("__")[0]
        s["srpbs" if role == "srpbs" else "onh"]["archive"].append(d / "sync")
    return s


def union_stats(roots_pull: list, roots_arch: list) -> tuple[dict, dict, dict]:
    """(before, after, chosen): before = pulls only; after = pulls + archives (archive copy wins on overlap)."""
    before, after = {}, {}
    for r in roots_pull:
        for st, m in find_stats(r).items():
            before.setdefault(st, {}).update(m)
            after.setdefault(st, {}).update(m)
    for r in roots_arch:
        for st, m in find_stats(r).items():
            after.setdefault(st, {}).update(m)
    return before, after, after


def count(stats: dict, parse) -> dict:
    """stage -> n cases with non-empty stats; and per-scanner counts for ON-H."""
    out = {}
    for st, m in stats.items():
        ok = [c for c, p in m.items() if p.stat().st_size > 0]
        out[st] = {"n": len(ok), "n_empty": len(m) - len(ok)}
    return out


# ------------------------------------------------------------------------------------------- recipe check
def simon_recipe_check(root: Path) -> float:
    dest = root / "raw" / "simon_fs_stats"
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".partial")
        tmp.mkdir(parents=True)
        with tarfile.open(SIMON_PULL) as tf:
            ms = [m for m in tf.getmembers() if m.isfile() and m.name.endswith("stats/aseg.stats")
                  and m.name.startswith(("out/fs74/", "out/fs8/")) and ".." not in PurePosixPath(m.name).parts]
            tf.extractall(tmp, members=ms, filter="data")
        tmp.rename(dest)
    s = pd.read_csv(SIMON_TSV, sep="\t")
    dev, n = 0.0, 0
    for p in dest.rglob("stats/aseg.stats"):
        name = p.parent.parent.name
        fam = p.parent.parent.parent.name
        tool = "fs8" if fam == "fs8" else ("fs74_long" if name.endswith(".long.base") else "fs74_cross")
        ses = name.split(".")[0]
        meas = rs.fs8_measures(p)
        if meas is None:
            continue
        ref = s[(s.method == tool) & (s.session == ses)].set_index("structure").ml
        for k, v in meas.items():
            if k in ref.index:
                dev = max(dev, abs(v - float(ref[k])))
                n += 1
    if n == 0:
        raise SystemExit("SIMON recipe check compared nothing")
    return dev


# ------------------------------------------------------------------------------------------- volume tables
def fs_rows(stats: dict, dataset: str) -> pd.DataFrame:
    rows = []
    for stage, m in stats.items():
        tool = STAGE_TOOL[stage]
        for c, p in sorted(m.items()):
            meas = rs.fs8_measures(p)
            if meas is None:
                continue
            if dataset == "onh":
                per, sc, rep = ro.parse_case(c)
                rows += [{"tool": tool, "case": c, "person": per, "scanner": sc, "rep": rep, "structure": k,
                          "ml": float(v)} for k, v in meas.items()]
            else:
                per, sc = rs.parse_case(c)
                rows += [{"tool": tool, "person": per, "scanner": sc, "structure": k, "ml": float(v)}
                         for k, v in meas.items()]
    return pd.DataFrame(rows)


def check_table(d: pd.DataFrame, keys: list) -> None:
    if d.duplicated(keys).any():
        raise SystemExit(f"duplicate rows on {keys}")
    if (d.ml <= 0).any() or d.ml.isna().any():
        raise SystemExit("non-positive or missing volume")


# ------------------------------------------------------------------------------------------- analyses
def run_quiet(fn, ns) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(ns)
    return buf.getvalue()


def onh_analyze(vol: Path, out: Path, drop: str | None, sets: dict | None) -> None:
    saved = dict(ro.SETS)
    try:
        if sets is not None:
            ro.SETS.clear()
            ro.SETS.update(sets)
        run_quiet(ro.cmd_analyze, SimpleNamespace(volumes=vol, simon_tsv=SIMON_TSV, out=out, seed=SEED,
                                                  n_boot=NBOOT, drop_scanner=drop))
    finally:
        ro.SETS.clear()
        ro.SETS.update(saved)


def srpbs_analyze(vol: Path, out: Path, sets: str, excl: str) -> None:
    run_quiet(rs.cmd_analyze, SimpleNamespace(volumes=vol, simon_tsv=SIMON_TSV, out=out, sets=sets, seed=SEED,
                                              n_boot=NBOOT, exclude_sites=excl))


def onh_extension(vol: Path, out: Path) -> None:
    """Additive estimator on the 8 scanners x k tools offsets for tool sets with FreeSurfer, own loop (ro.cmd_analyze
    hard-codes its SIMON sets). Sets that cannot fill the 8 x k table are recorded as not estimable."""
    d = pd.read_csv(vol, sep="\t")
    rng = np.random.default_rng(SEED)
    sets = {"all6": ro.ALL6, "all6_fs8": ro.ALL6 + ["fs8"], "all6_fs8_fs74x": ro.ALL6 + ["fs8", "fs74_cross"],
            "all9": ro.ALL6 + ["fs8", "fs74_cross", "fs74_long"], "fs3": ["fs8", "fs74_cross", "fs74_long"]}
    rows, meta = [], {}
    for name, tools in sets.items():
        dc = ro.complete_scans(d, tools)
        meta[name] = {"tools": tools, "n_scans": int(dc.case.nunique()), "n_rep1_scans": int(dc[dc.rep == 1].case.nunique()),
                      "n_scanners": int(dc.scanner.nunique()), "n_people": int(dc.person.nunique())}
        for st in STRUCTS:
            try:
                m = ro.scanner_offsets(dc, tools, st)
                if m.shape[0] < 3:
                    raise ValueError("fewer than 3 scanners")
                rows.append({"dataset": "onharmony", "estimator": "additive", "tool_set": name, "structure": st,
                             "n_units": m.shape[0], "k_tools": m.shape[1], **rs.shared_fraction(m.to_numpy(), rng, NBOOT)})
            except Exception as e:  # recorded, not silent
                rows.append({"dataset": "onharmony", "estimator": "additive", "tool_set": name, "structure": st,
                             "n_units": meta[name]["n_scanners"], "k_tools": len(tools), "error": str(e)[:120]})
    for name in ("all6", "all6_fs8", "all9"):
        for st in STRUCTS:
            m = rs.simon_matrix(SIMON_TSV, sets[name], st)
            rows.append({"dataset": "simon", "estimator": "sessions", "tool_set": name, "structure": st,
                         "n_units": m.shape[0], "k_tools": m.shape[1], **rs.shared_fraction(m.to_numpy(), rng, NBOOT)})
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "shared_fraction.tsv", sep="\t", index=False, float_format="%.4f")
    (out / "summary.json").write_text(json.dumps({"sets": meta, "seed": SEED, "n_boot": NBOOT,
                                                  "volumes": str(vol)}, indent=1))


# ------------------------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    run = a.root / f"run_{stamp}"
    if run.exists():
        raise SystemExit(f"{run} exists")
    a.root.mkdir(parents=True, exist_ok=True)
    ext = extract_all(a.root)
    dev = simon_recipe_check(a.root)
    if dev > 1e-3:
        raise SystemExit(f"FS recipe check vs SIMON failed: max diff {dev} ml")
    src = sources(a.root)
    run.mkdir()
    counts = {}
    vols = {}
    for ds in ("onh", "srpbs"):
        before, after, chosen = union_stats(src[ds]["pull"], src[ds]["archive"])
        counts[ds] = {"before": count(before, None), "after": count(after, None)}
        new = fs_rows(chosen, ds)
        if ds == "onh":
            base = pd.read_csv(ONH_VOL, sep="\t")
            v = pd.concat([base, new], ignore_index=True)
            check_table(v, ["tool", "case", "structure"])
        else:
            base = pd.read_csv(SRPBS_C7, sep="\t", dtype={"scanner": str})
            v = pd.concat([base, new], ignore_index=True)
            check_table(v, ["tool", "person", "scanner", "structure"])
            counts[ds]["c7_cells_per_tool"] = base[base.structure == "hippocampus"].groupby("tool").size().to_dict()
        counts[ds]["union_cases_per_tool"] = v[v.structure == "hippocampus"].groupby("tool").size().to_dict()
        p = run / ds / "volumes_long_v28.tsv"   # restricted per-subject table, local only
        p.parent.mkdir(parents=True)
        v.to_csv(p, sep="\t", index=False, float_format="%.4f")
        vols[ds] = p
    # paper reproductions on the union tables
    onh_analyze(vols["onh"], run / "onh_paper_all6", None, None)
    onh_analyze(vols["onh"], run / "onh_paper_all6_no_mr750", "NOT3GEM", None)
    # SRPBS c5 paper run used volumes_long_c5 (10 sites, same rows as c7 for those tools)
    srpbs_analyze(vols["srpbs"], run / "srpbs_paper_c5", "c5,c5_no_fs8,new3", "")
    srpbs_analyze(vols["srpbs"], run / "srpbs_paper_c7_noUTO", "c7,c7_no_fs8,c6", "UTO")
    srpbs_analyze(vols["srpbs"], run / "srpbs_paper_c6_10sites", "c6,c6_no_fs8,c5", "")
    # extensions with FreeSurfer 7.4
    onh_extension(vols["onh"], run / "onh_ext_fs")
    rs.SETS.update({"c8x": rs.C7 + ["fs74_cross"], "c8x_no_fs8": [t for t in rs.C7 if t != "fs8"] + ["fs74_cross"],
                    "c9": rs.C7 + ["fs74_cross", "fs74_long"],
                    "c9_no_fs8": [t for t in rs.C7 if t != "fs8"] + ["fs74_cross", "fs74_long"]})
    rs.SET_LABEL.update({"c8x": "8 tools (c7 + FS 7.4 cross)", "c8x_no_fs8": "7 tools (c8x without FS 8)",
                         "c9": "9 tools (c7 + FS 7.4 cross + long)", "c9_no_fs8": "8 tools (c9 without FS 8)"})
    srpbs_analyze(vols["srpbs"], run / "srpbs_ext_c9_noUTO", "c9,c9_no_fs8,c8x,c7", "UTO")
    info = {"run": str(run), "extracted": ext, "simon_fs_recipe_max_diff_ml": dev,
            "sources": {k: {kk: [str(x) for x in vv] for kk, vv in v.items()} for k, v in src.items()},
            "counts": counts, "command": sys.argv}
    (run / "run_summary.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({"run": str(run), "simon_fs_recipe_max_diff_ml": dev, "counts": counts}, indent=1, default=str))


if __name__ == "__main__":
    main()
