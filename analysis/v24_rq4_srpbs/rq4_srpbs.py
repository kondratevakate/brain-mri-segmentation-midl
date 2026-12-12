"""RQ4 (image or segmenter) on SRPBS travelling subjects: 6 segmenters, 10 sites, local data only.

Segmenters: FastSurfer and FreeSurfer 8 (existing runs) plus SynthSeg 2.0 (--parc), TigerBX 0.5.1 seg and
brainchop 1.1.7 mindmap / mindsnap, run locally with the SIMON RQ4 commands (run_model_srpbs.sh).
FreeSurfer 8 builds its aseg with mri_synthseg, so FS 8 and SynthSeg are not independent: every result is
also given without FS 8.

Label recipes per segmenter are those of the SIMON RQ4 extraction (fig2_segmenters_simon_v1 fig2_extract.py):
  hippocampus, amygdala, thalamus: left + right label; lat_ventricles: lateral + inferior lateral ventricle;
  cortex: SynthSeg 'cerebral cortex' L+R, TigerBX 3+42, mindmap label 2, mindsnap all ctx- labels,
  FastSurfer ctx labels (1000-2999, plus 3/42; contrast_offset_multi), FS 8 the surface-based 'Cortex' measure.
  FastSurfer volumes come from contrast_offset_srpbs_v1/contrast_volumes.tsv; FS 8 from its aseg.stats.

Estimator (paper RQ4, fig2_decomposition_v3.decompose): per structure, the cell of a segmenter and site is the
person-centred site mean of y = 100 ln(volume) (Table 2 definition, v24_p1/matrix.person_centred_cells) on
the person-site cells that every segmenter of the set has; the sites x segmenters table is split by a two-way
analysis of variance into the shared site effect and the site x segmenter interaction; shared fraction =
shared variance / (shared + interaction). 95 % percentile intervals resample sites. Per-segmenter SD over sites
is the SD of the segmenter's centred site values (matrix.summarise sd_over_scanners).
The SIMON reference is recomputed on the same 6 segmenters from fig2_v2_per_session.tsv (9 sessions).

usage:
  python -I rq4_srpbs.py extract --seg-root <rq4_srpbs_segmenters folder> --fastsurfer-tsv <contrast_volumes.tsv>
                                 --fs8-dir <freesurfer8 stats_only/freesurfer> --simon-v1-dir <fig2_segmenters_simon_v1>
                                 --simon-segextra <segextra-simon folder> --out <volumes_long_x.tsv> --models <list>
                                 [--samseg-dir <out/sync/samseg> --simon-segprod-out <segprod out/ from pull.tar>]
                                 [--synthseg-csv <combined synthseg_volumes.csv, e.g. the v2 rerun>]
  python -I rq4_srpbs.py analyze --volumes <volumes_long.tsv> --simon-tsv <fig2_v2_per_session.tsv>
                                 --out <new folder> --seed <int> --n-boot <int> [--exclude-sites UTO]
`extract` writes --out (person-level, stays in the restricted local folder) after checking the recipes against the
SIMON extraction. --models takes tools from EXTRACT_MODELS; 'samseg' reads <samseg-dir>/<case>/samseg.stats with the
ON-Harmony recipe (rq4_onh.samseg_measures: Left+Right labels, cortex = Left/Right-Cerebral-Cortex) and needs
--samseg-dir and --simon-segprod-out (SAMSEG recipe check against SIMON v1, as in rq4_onh extract).
`analyze` writes only site-level aggregates.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "v23_rq4"))
sys.path.insert(0, str(HERE.parent / "v24_p1"))
sys.path.insert(0, str(HERE.parent / "v24_rq4_onh"))   # rq4_onh.samseg_measures (imported lazily)
import fig2_decomposition_v3 as f2  # noqa: E402
import matrix as mx  # noqa: E402
import rq4_confound_plots as rp  # noqa: E402

NEW4 = ["synthseg", "tigerbx", "brainchop_mindmap", "brainchop_mindsnap"]
ALL6 = ["fastsurfer", "fs8"] + NEW4
SAMSEG = "samseg"
EXTRACT_MODELS = NEW4 + [SAMSEG]   # tools `extract --models` knows; FastSurfer and FS 8 are always extracted
C5 = ["fastsurfer", "fs8", "tigerbx", "brainchop_mindmap", "brainchop_mindsnap"]
# Option C (2026-12-11): the 5 segmenters without SynthSeg are reported first; SynthSeg joins when it finishes.
# 2026-12-12 (orch 26): SAMSEG and SynthSeg added. SynthSeg has no output for 6 of the 7 UTO scans (memory), so
#   c7 = all 7 tools, run on the 9 sites without UTO (analyze --exclude-sites UTO; primary variant A);
#   c6 = the 6 tools with every site, UTO included (c5 + SAMSEG; sensitivity variant B).
C7 = ["fastsurfer", "fs8", SAMSEG] + NEW4
C6 = C5 + [SAMSEG]
SETS = {"all6": ALL6, "no_fs8": ["fastsurfer"] + NEW4, "new4": NEW4,
        "c5": C5, "c5_no_fs8": [t for t in C5 if t != "fs8"], "new3": C5[2:],
        "c7": C7, "c7_no_fs8": [t for t in C7 if t != "fs8"],
        "c6": C6, "c6_no_fs8": [t for t in C6 if t != "fs8"]}
SET_LABEL = {"all6": "6 segmenters", "no_fs8": "5 (without FS 8)", "new4": "4 new segmenters",
             "c5": "5 segmenters (no SynthSeg)", "c5_no_fs8": "4 (no SynthSeg, no FS 8)", "new3": "3 new segmenters",
             "c7": "7 tools", "c7_no_fs8": "6 tools (without FS 8)",
             "c6": "6 tools (no SynthSeg)", "c6_no_fs8": "5 tools (no SynthSeg, no FS 8)"}
STRUCTS = ["hippocampus", "amygdala", "thalamus", "lat_ventricles", "cortex"]
LABEL = {"fastsurfer": "FastSurfer", "fs8": "FS 8", "samseg": "SAMSEG", "synthseg": "SynthSeg 2.0", "tigerbx": "TigerBX",
         "brainchop_mindmap": "brainchop mindmap", "brainchop_mindsnap": "brainchop mindsnap"}
SIMON_SESSIONS_EXCLUDED = []   # fig2_v2_per_session has 10 sessions; all six segmenters ran on all of them


# ------------------------------------------------------------------------------------------- recipes
def segextra_measures(model: str, v: pd.Series) -> dict:
    """One row of segextra/volumes.py output -> structure volumes (ml). Same recipes as SIMON fig2_extract.py."""
    if model == "synthseg":
        g = lambda n: v[f"left {n}"] + v[f"right {n}"]  # noqa: E731
        return {"cortex": g("cerebral cortex"), "hippocampus": g("hippocampus"), "amygdala": g("amygdala"),
                "thalamus": g("thalamus"), "lat_ventricles": g("lateral ventricle") + g("inferior lateral ventricle")}
    if model == "tigerbx":
        return {"cortex": v["3_L_cerebral_cortex"] + v["42_R_cerebral_cortex"],
                "hippocampus": v["17_L_hippocampus"] + v["53_R_hippocampus"],
                "amygdala": v["18_L_amygdala"] + v["54_R_amygdala"],
                "thalamus": v["10_L_thalamus"] + v["49_R_thalamus"],
                "lat_ventricles": v["4_L_lateral_ventricle"] + v["5_L_inf_lat_vent"]
                + v["43_R_lateral_ventricle"] + v["44_R_inf_lat_vent"]}
    if model == "brainchop_mindmap":
        return {"cortex": v["2_Cerebral-Cortex"], "hippocampus": v["14_Hippocampus"], "amygdala": v["15_Amygdala"],
                "thalamus": v["7_Thalamus"],
                "lat_ventricles": v["3_Lateral-Ventricle"] + v["4_Inferior-Lateral-Ventricle"]}
    if model == "brainchop_mindsnap":
        col = lambda n: [k for k in v.index if k.split("_", 1)[-1] == n][0]  # noqa: E731
        s2 = lambda a, b: v[col(a)] + v[col(b)]  # noqa: E731
        return {"cortex": sum(v[k] for k in v.index if "_ctx-" in k),
                "hippocampus": s2("Left-Hippocampus", "Right-Hippocampus"),
                "amygdala": s2("Left-Amygdala", "Right-Amygdala"),
                "thalamus": s2("Left-Thalamus-Proper*", "Right-Thalamus-Proper*"),
                "lat_ventricles": s2("Left-Lateral-Ventricle", "Right-Lateral-Ventricle")
                + s2("Left-Inf-Lat-Vent", "Right-Inf-Lat-Vent")}
    raise ValueError(model)


def fs8_measures(stats: Path) -> dict | None:
    """FS 8 aseg.stats -> structure volumes (ml); None for an empty file."""
    if stats.stat().st_size == 0:
        return None
    rows, meas = {}, {}
    for line in stats.read_text().splitlines():
        if line.startswith("# Measure"):
            f = [x.strip() for x in line[len("# Measure"):].split(",")]
            meas[f[0]] = float(f[-2])
        elif line.strip() and not line.startswith("#"):
            t = line.split()
            rows[t[4]] = float(t[3])
    lr = lambda n: rows[f"Left-{n}"] + rows[f"Right-{n}"]  # noqa: E731
    return {"hippocampus": lr("Hippocampus") / 1000, "amygdala": lr("Amygdala") / 1000,
            "thalamus": lr("Thalamus") / 1000,
            "lat_ventricles": (lr("Lateral-Ventricle") + lr("Inf-Lat-Vent")) / 1000,
            "cortex": meas["Cortex"] / 1000}


def samseg_measures(stats: Path) -> dict:
    """SAMSEG samseg.stats -> structure volumes (ml). The ON-Harmony recipe itself (rq4_onh.samseg_measures),
    imported, not copied, so both datasets use identical measures. Lazy import: rq4_onh imports this module."""
    import rq4_onh
    return rq4_onh.samseg_measures(stats)


def samseg_recipe_check(simon_v1_dir: Path, segprod_out: Path) -> float:
    """rq4_onh.samseg_fastsurfer_recipe_check: max |diff| (ml) of the SAMSEG and FastSurfer recipes vs SIMON v1."""
    import rq4_onh
    return rq4_onh.samseg_fastsurfer_recipe_check(simon_v1_dir, segprod_out)


def parse_case(cid: str) -> tuple[str, str]:
    subj, ses = cid.split("_", 1)
    return "p" + subj.split("-")[1], ses[len("ses-site"):len("ses-site") + 3]


# ------------------------------------------------------------------------------------------- extract
def simon_recipe_check(simon_v1_dir: Path, simon_segextra: Path) -> float:
    """Max |difference| (ml) between these recipes on the SIMON segextra tables and the SIMON v1 long table."""
    ref = pd.read_csv(simon_v1_dir / "volumes_long.tsv", sep="\t")
    worst = 0.0
    for m in NEW4:
        t = pd.read_csv(simon_segextra / f"{m}_volumes.csv")
        for _, v in t.iterrows():
            mine = segextra_measures(m, v)
            r = ref[(ref.method == m) & (ref.case == v["case"])].set_index("measure")["ml"]
            for k, x in mine.items():
                key = {"cortex": "cortex_voxel"}.get(k, k)
                worst = max(worst, abs(float(x) - float(r[key])))
    return worst


def cmd_extract(a) -> None:
    dev = simon_recipe_check(a.simon_v1_dir, a.simon_segextra)
    if dev > 1e-3:
        raise SystemExit(f"recipe check against SIMON v1 failed: max diff {dev} ml")
    unknown = [m for m in a.models if m not in EXTRACT_MODELS]
    if not a.models or unknown:
        raise SystemExit(f"--models must be a non-empty subset of {EXTRACT_MODELS}; got {a.models}")
    dev_s = None
    if SAMSEG in a.models:
        if a.samseg_dir is None or a.simon_segprod_out is None:
            raise SystemExit("--models samseg needs --samseg-dir and --simon-segprod-out")
        dev_s = samseg_recipe_check(a.simon_v1_dir, a.simon_segprod_out)
        if dev_s > 1e-3:
            raise SystemExit(f"SAMSEG recipe check against SIMON v1 failed: max diff {dev_s} ml")
    out = a.out
    if out.exists():
        raise SystemExit(f"{out} exists; not overwritten")
    rows, missing = [], {}
    cases = [ln.split()[0] for ln in (a.seg_root / "cases.tsv").read_text().splitlines() if ln.strip()]
    for m in a.models:
        if m == SAMSEG:
            continue
        src = a.synthseg_csv if (m == "synthseg" and a.synthseg_csv is not None) else a.seg_root / f"{m}_volumes.csv"
        t = pd.read_csv(src).set_index("case")
        missing[m] = sum(c not in t.index for c in cases)
        for c in cases:
            if c in t.index:
                p, s = parse_case(c)
                rows += [{"tool": m, "person": p, "scanner": s, "structure": k, "ml": float(x)}
                         for k, x in segextra_measures(m, t.loc[c]).items()]
    if SAMSEG in a.models:
        missing[SAMSEG] = 0
        for c in cases:
            st = a.samseg_dir / c / "samseg.stats"
            if not st.exists() or st.stat().st_size == 0:
                missing[SAMSEG] += 1
                continue
            p, s = parse_case(c)
            rows += [{"tool": SAMSEG, "person": p, "scanner": s, "structure": k, "ml": float(x)}
                     for k, x in samseg_measures(st).items()]
    fs = pd.read_csv(a.fastsurfer_tsv, sep="\t")
    fs = fs[fs.group.isin(rp.SRPBS_SITES)]
    fs = fs[[(p, s) not in rp.SRPBS_DUPLICATE_CELLS for p, s in zip(fs.person, fs.group)]]
    if fs.duplicated(["person", "group"]).any():
        raise SystemExit("FastSurfer table: several rows per person-site cell")
    fs_map = {"hippocampus": "hippocampus_ml", "amygdala": "amygdala_ml", "thalamus": "thalamus_ml",
              "lat_ventricles": "lateral_ventricles_ml", "cortex": "cortex_ml"}
    for _, r in fs.iterrows():
        rows += [{"tool": "fastsurfer", "person": r.person, "scanner": r.group, "structure": k, "ml": float(r[c])}
                 for k, c in fs_map.items()]
    n_fs8_empty = 0
    for p in sorted(a.fs8_dir.glob("sub-*_ses-site*/stats/aseg.stats")):
        subj, site = p.parent.parent.name.split("_ses-site")
        person = "p" + subj.split("-")[1]
        if site not in rp.SRPBS_SITES or (person, site) in rp.SRPBS_DUPLICATE_CELLS:
            continue
        v = fs8_measures(p)
        if v is None:
            n_fs8_empty += 1
            continue
        rows += [{"tool": "fs8", "person": person, "scanner": site, "structure": k, "ml": x} for k, x in v.items()]
    d = pd.DataFrame(rows)
    if d.duplicated(["tool", "person", "scanner", "structure"]).any():
        raise SystemExit("duplicate rows")
    if (d.ml <= 0).any() or d.ml.isna().any():
        raise SystemExit("non-positive or missing volume")
    d.to_csv(out, sep="\t", index=False, float_format="%.4f")
    counts = d[d.structure == "hippocampus"].groupby("tool").size().to_dict()
    info = {"models": a.models, "out": str(out), "synthseg_csv": None if a.synthseg_csv is None else str(a.synthseg_csv), "simon_recipe_max_diff_ml": dev,
            "samseg_fastsurfer_recipe_max_diff_ml": dev_s, "cells_per_tool": counts, "new_tool_cases_missing": missing,
            "fs8_empty_stats": n_fs8_empty}
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


# ------------------------------------------------------------------------------------------- analyze
def common_cells(d: pd.DataFrame, tools: list) -> pd.DataFrame:
    """Rows of d for the tools, on person-site cells that every tool has for every structure."""
    d = d[d.tool.isin(tools)]
    n = d.groupby(["person", "scanner"])[["tool", "structure"]].apply(lambda g: len(g.drop_duplicates()))
    keep = set(n[n == len(tools) * d.structure.nunique()].index)
    return d[[(p, s) in keep for p, s in zip(d.person, d.scanner)]]


def site_matrix(d: pd.DataFrame, tools: list, structure: str) -> pd.DataFrame:
    """Sites x tools table of person-centred site means (log %)."""
    c = mx.person_centred_cells(d[d.structure == structure][["tool", "person", "scanner", "structure", "ml"]])
    m = c.pivot(index="scanner", columns="tool", values="y")[tools]
    if m.isna().any().any():
        raise ValueError(f"{structure}: incomplete sites x tools table")
    return m


def shared_fraction(y: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    shared, mxs, raw = f2.decompose(y)
    ci = f2.bootstrap(y, rng, n_boot)
    return {"shared_sd": shared, "interaction_sd": mxs, "shared_fraction": shared ** 2 / (shared ** 2 + mxs ** 2),
            "frac_ci_lo": ci[2, 0], "frac_ci_hi": ci[2, 1], "shared_ci_lo": ci[0, 0], "shared_ci_hi": ci[0, 1],
            "row_mean_sd_uncorrected": raw}


def simon_matrix(tsv: Path, tools: list, structure: str) -> pd.DataFrame:
    s = pd.read_csv(tsv, sep="\t")
    s = s[(s.structure == structure) & s.method.isin(tools)]
    w = s.pivot(index="session", columns="method", values="ml")[tools].dropna()
    return 100 * np.log(w)


def figure(res: pd.DataFrame, path: Path, sets: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    variants = [("srpbs", sets[0], f"SRPBS, {SET_LABEL[sets[0]]}", "#c2410c"),
                ("srpbs", sets[1], f"SRPBS, {SET_LABEL[sets[1]]}", "#f2a600"),
                ("simon", sets[0], f"SIMON, same {len(SETS[sets[0]])} segmenters", "#6a4ce2")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(STRUCTS))
    w = 0.26
    for i, (ds, st, lab, col) in enumerate(variants):
        q = res[(res.dataset == ds) & (res.tool_set == st)].set_index("structure").loc[STRUCTS]
        xx = x + (i - 1) * w
        ax.bar(xx, 100 * q.shared_fraction, width=w, color=col, label=lab)
        ax.vlines(xx, 100 * q.frac_ci_lo, 100 * q.frac_ci_hi, color="#191919", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Hippocampus", "Amygdala", "Thalamus", "Lateral ventricles", "Cortex"])
    ax.set_ylabel("shared fraction of the\nbetween-site / session variance (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Part of the site (SRPBS) or session (SIMON) effect that all segmenters share;\n"
                 "bars: 95% intervals over sites / sessions", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def cmd_analyze(a) -> None:
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    d = pd.read_csv(a.volumes, sep="\t", dtype={"scanner": str})
    excl = [x for x in (a.exclude_sites or "").split(",") if x]
    if any(x not in rp.SRPBS_SITES for x in excl):
        raise SystemExit(f"--exclude-sites: unknown site in {excl}; known {rp.SRPBS_SITES}")
    d = d[~d.scanner.isin(excl)]
    rng = np.random.default_rng(a.seed)
    sets = a.sets.split(",")
    if len(sets) < 2 or any(x not in SETS for x in sets) or "fs8" not in SETS[sets[0]] or "fs8" in SETS[sets[1]]:
        raise SystemExit(f"--sets: first a set with FS 8, second the same without FS 8; known {list(SETS)}")
    main_tools = SETS[sets[0]]
    rows, sd_rows, meta = [], [], {}
    for set_name in sets:
        tools = SETS[set_name]
        dc = common_cells(d, tools)
        meta[set_name] = {"tools": tools, "n_person_site_cells": int(dc.groupby(["person", "scanner"]).ngroups),
                          "n_sites": int(dc.scanner.nunique()), "n_people": int(dc.person.nunique())}
        for st in STRUCTS:
            m = site_matrix(dc, tools, st)
            rows.append({"dataset": "srpbs", "tool_set": set_name, "structure": st, "n_units": m.shape[0],
                         "k_tools": m.shape[1], **shared_fraction(m.to_numpy(), rng, a.n_boot)})
            if set_name == sets[0]:
                centred = m - m.mean(axis=0)
                for t in tools:
                    sd_rows.append({"structure": st, "tool": t, "sd_over_sites": float(centred[t].std(ddof=1))})
    for set_name in sets[:2]:
        for st in STRUCTS:
            m = simon_matrix(a.simon_tsv, SETS[set_name], st)
            rows.append({"dataset": "simon", "tool_set": set_name, "structure": st, "n_units": m.shape[0],
                         "k_tools": m.shape[1], **shared_fraction(m.to_numpy(), rng, a.n_boot)})
    res = pd.DataFrame(rows)
    sds = pd.DataFrame(sd_rows)
    a.out.mkdir(parents=True)
    res.to_csv(a.out / "shared_fraction.tsv", sep="\t", index=False, float_format="%.4f")
    sds.pivot(index="tool", columns="structure", values="sd_over_sites").loc[main_tools, STRUCTS].to_csv(
        a.out / "sd_over_sites_per_tool.tsv", sep="\t", float_format="%.3f")
    # input for v24_p1/matrix.py (--dataset long): matrix.py centres on the person itself, so it needs the
    # person-level rows; they go next to the volumes in the restricted local folder, restricted to common cells
    tag = "".join(f"_excl-{x}" for x in excl)
    mi = a.volumes.parent / f"matrix_input_{sets[0]}{tag}_common_cells.tsv"
    if not mi.exists():
        common_cells(d, main_tools).to_csv(mi, sep="\t", index=False, float_format="%.4f")
    figure(res, a.out / "rq4_srpbs_shared_fraction.png", sets)
    (a.out / "summary.json").write_text(json.dumps({"sets": meta, "set_order": sets, "excluded_sites": excl,
                                                    "matrix_input": str(mi), "seed": a.seed, "n_boot": a.n_boot,
                                                    "command": sys.argv,
                                                    "inputs": {"volumes": str(a.volumes),
                                                               "simon_tsv": str(a.simon_tsv)}}, indent=1))
    print(res[["dataset", "tool_set", "structure", "n_units", "k_tools", "shared_fraction", "frac_ci_lo",
               "frac_ci_hi"]].round(3).to_string(index=False))
    print(sds.pivot(index="tool", columns="structure", values="sd_over_sites").loc[main_tools, STRUCTS].round(2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    for k in ("seg-root", "fastsurfer-tsv", "fs8-dir", "simon-v1-dir", "simon-segextra", "out"):
        e.add_argument(f"--{k}", required=True, type=Path)
    e.add_argument("--models", required=True, type=lambda x: x.split(","), help="comma list from EXTRACT_MODELS")
    e.add_argument("--samseg-dir", type=Path, default=None, help="required with --models samseg")
    e.add_argument("--simon-segprod-out", type=Path, default=None, help="required with --models samseg")
    e.add_argument("--synthseg-csv", type=Path, default=None,
                   help="SynthSeg volumes table to use instead of <seg-root>/synthseg_volumes.csv")
    z = sub.add_parser("analyze")
    for k in ("volumes", "simon-tsv", "out"):
        z.add_argument(f"--{k}", required=True, type=Path)
    z.add_argument("--sets", required=True, help="comma list: main set with FS 8, then without, then others")
    z.add_argument("--seed", required=True, type=int)
    z.add_argument("--n-boot", required=True, type=int)
    z.add_argument("--exclude-sites", default="", help="comma list of sites left out of every set (e.g. UTO)")
    a = ap.parse_args(argv)
    (cmd_extract if a.cmd == "extract" else cmd_analyze)(a)


if __name__ == "__main__":
    main()
