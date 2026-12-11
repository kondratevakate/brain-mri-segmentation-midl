"""RQ4 (image or segmenter) on ON-Harmony: 6 segmenters, 8 scanners, 20 people, no aging between scans.

Segmenters: FastSurfer 2.5.3 (existing GPU run) plus SAMSEG (FreeSurfer 8.0.0 image), SynthSeg 2.0 (--parc),
TigerBX 0.5.1 seg and brainchop 1.1.7 mindmap / mindsnap, run on GCP with the SIMON RQ4 commands (vm/job.sh).

Label recipes are those of the SIMON RQ4 extraction (fig2_segmenters_simon_v1 fig2_extract.py), reused from
analysis/v24_rq4_srpbs/rq4_srpbs.segextra_measures for the four segextra tools, and for SAMSEG and FastSurfer:
  hippocampus, amygdala, thalamus: left + right label; lat_ventricles: lateral + inferior lateral ventricle;
  cortex: SAMSEG Left/Right-Cerebral-Cortex (samseg.stats), FastSurfer the sum of the ctx- rows of
  aseg+DKT.VINN.stats (cortex_voxel of the SIMON extraction).

Estimator, per structure (paper RQ4, fig2_decomposition_v3.decompose):
  y = 100 ln(volume). Scanner offsets per segmenter: additive person + scanner fit (rq4_confound_plots.two_way, as
  for the FastSurfer ON-Harmony offsets of rq4_confound_plots) on the first scan of every person-scanner pair
  (rep 1), because each person was scanned on 6 of the 8 scanners (unbalanced). The 8 scanners x k segmenters
  table of offsets is split into the shared scanner effect and the scanner x segmenter interaction;
  shared fraction = shared variance / (shared + interaction); 95 % percentile intervals resample scanners
  (fig2_decomposition_v3.bootstrap, as SIMON resamples sessions).
  Per-segmenter SD over scanners = SD of its 8 offsets. Same-scanner repeat floor per segmenter = root of the mean,
  over the person-scanner pairs with 6 repeats, of the variance of y over the repeats (rq4_confound_plots).
  Sensitivity: the person-centred scanner means of v24_p1/matrix.person_centred_cells (Table 2 definition) on
  rep-1 scans instead of the additive fit.

usage:
  python -I rq4_onh.py extract --seg-root <rq4_onharmony_segmenters folder> --fastsurfer-dir <fastsurfer out>
                               --simon-v1-dir <fig2_segmenters_simon_v1> --simon-segextra <segextra-simon folder>
                               --simon-segprod-out <segprod out/ extracted from pull.tar>
  python -I rq4_onh.py analyze --volumes <volumes_long.tsv> --simon-tsv <fig2_v2_per_session.tsv>
                               --out <new folder> --seed <int> --n-boot <int> [--drop-scanner <label>]
`extract` needs <seg-root>/<tool>_volumes.csv from analysis/segextra/volumes.py for the four segextra tools.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "v23_rq4"))
sys.path.insert(0, str(HERE.parent / "v24_p1"))
sys.path.insert(0, str(HERE.parent / "v24_rq4_srpbs"))
import fig2_decomposition_v3 as f2  # noqa: E402
import matrix as mx  # noqa: E402
import rq4_confound_plots as rp  # noqa: E402
import rq4_srpbs as rs  # noqa: E402

NEW4 = rs.NEW4
ALL6 = ["fastsurfer", "samseg"] + NEW4
SETS = {"all6": ALL6, "no_samseg": ["fastsurfer"] + NEW4, "new4": NEW4}
STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "lat_ventricles"]
MAIN4 = ["hippocampus", "amygdala", "thalamus", "cortex"]
LABEL = {"fastsurfer": "FastSurfer", "samseg": "SAMSEG", "synthseg": "SynthSeg 2.0", "tigerbx": "TigerBX",
         "brainchop_mindmap": "brainchop mindmap", "brainchop_mindsnap": "brainchop mindsnap"}
SCANNERS = ["NOT1ACH", "NOT2ING", "NOT3GEM", "NOT4GEP", "OXF1PRI", "OXF2PRI", "OXF3TRI", "OXF4GEP"]


# ------------------------------------------------------------------------------------------- recipes
def read_measures(p: Path) -> dict:
    """samseg.stats '# Measure name, value, unit' lines -> name: mm3."""
    out = {}
    for line in p.read_text().splitlines():
        if line.startswith("# Measure"):
            f = [x.strip() for x in line[len("# Measure"):].split(",")]
            out[f[0]] = float(f[1])
    return out


def read_aseg_rows(p: Path) -> dict:
    """aseg-style stats table rows -> StructName: Volume_mm3."""
    out = {}
    for line in p.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            t = line.split()
            out[t[4]] = float(t[3])
    return out


def _lr(r: dict, n: str) -> float:
    return r[f"Left-{n}"] + r[f"Right-{n}"]


def aseg_names_measures(r: dict, cortex_mm3: float) -> dict:
    """SIMON fig2_extract.aseg_measures for the five structures (mm3 in, ml out)."""
    return {"hippocampus": _lr(r, "Hippocampus") / 1000, "amygdala": _lr(r, "Amygdala") / 1000,
            "thalamus": _lr(r, "Thalamus") / 1000,
            "lat_ventricles": (_lr(r, "Lateral-Ventricle") + _lr(r, "Inf-Lat-Vent")) / 1000,
            "cortex": cortex_mm3 / 1000}


def samseg_measures(stats: Path) -> dict:
    r = read_measures(stats)
    return aseg_names_measures(r, _lr(r, "Cerebral-Cortex"))


def fastsurfer_measures(stats: Path) -> dict:
    r = read_aseg_rows(stats)
    return aseg_names_measures(r, sum(v for k, v in r.items() if k.startswith("ctx-")))


def parse_case(cid: str) -> tuple[str, str, int]:
    """sub-03286_ses-NOT1ACH001 -> (sub-03286, NOT1ACH, 1)."""
    subj, ses = cid.split("_", 1)
    s = ses[len("ses-"):]
    return subj, s[:-3], int(s[-3:])


# ------------------------------------------------------------------------------------------- extract
def cmd_extract(a) -> None:
    dev = rs.simon_recipe_check(a.simon_v1_dir, a.simon_segextra)
    if dev > 1e-3:
        raise SystemExit(f"recipe check against SIMON v1 failed: max diff {dev} ml")
    dev_s = samseg_fastsurfer_recipe_check(a.simon_v1_dir, a.simon_segprod_out)
    if dev_s > 1e-3:
        raise SystemExit(f"SAMSEG/FastSurfer recipe check failed: max diff {dev_s} ml")
    out = a.seg_root / "volumes_long.tsv"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwritten")
    cases = [ln.split()[0] for ln in (a.seg_root / "cases.tsv").read_text().splitlines() if ln.strip()]
    rows, missing = [], {}

    def add(tool, c, meas):
        p, s, rep = parse_case(c)
        rows.extend({"tool": tool, "case": c, "person": p, "scanner": s, "rep": rep, "structure": k, "ml": float(x)}
                    for k, x in meas.items())

    for m in NEW4:
        t = pd.read_csv(a.seg_root / f"{m}_volumes.csv").set_index("case")
        missing[m] = [c for c in cases if c not in t.index]
        for c in cases:
            if c in t.index:
                add(m, c, rs.segextra_measures(m, t.loc[c]))
    missing["samseg"] = []
    for c in cases:
        st = a.seg_root / "samseg" / c / "samseg.stats"
        if (a.seg_root / "samseg" / c / "DONE").exists() and st.exists():
            add("samseg", c, samseg_measures(st))
        else:
            missing["samseg"].append(c)
    missing["fastsurfer"] = []
    for c in cases:
        st = a.fastsurfer_dir / c / "stats" / "aseg+DKT.VINN.stats"
        if st.exists():
            add("fastsurfer", c, fastsurfer_measures(st))
        else:
            missing["fastsurfer"].append(c)
    d = pd.DataFrame(rows)
    if d.duplicated(["tool", "case", "structure"]).any():
        raise SystemExit("duplicate rows")
    if (d.ml <= 0).any() or d.ml.isna().any():
        raise SystemExit("non-positive or missing volume")
    d.to_csv(out, sep="\t", index=False, float_format="%.4f")
    info = {"simon_recipe_max_diff_ml": dev, "samseg_fastsurfer_recipe_max_diff_ml": dev_s,
            "cases_per_tool": d[d.structure == "hippocampus"].groupby("tool").size().to_dict(),
            "missing": missing}
    (a.seg_root / "extract_summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def samseg_fastsurfer_recipe_check(simon_v1_dir: Path, segprod_out: Path) -> float:
    """Largest |diff| (ml) between the SAMSEG and FastSurfer recipes here, applied to the SIMON segprod stats files
    (<segprod_out>/samseg/<case>/samseg.stats, <segprod_out>/fast/<case>/stats/aseg+DKT.VINN.stats, extracted from
    segprod-simon-v1-20261203/pull.tar), and the SIMON v1 long table, over every case found."""
    ref = pd.read_csv(simon_v1_dir / "volumes_long.tsv", sep="	")
    worst, n = 0.0, 0
    for tool, pat, fn in (("samseg", "samseg/*/samseg.stats", samseg_measures),
                          ("fastsurfer", "fast/*/stats/aseg+DKT.VINN.stats", fastsurfer_measures)):
        for f in sorted(segprod_out.glob(pat)):
            case = f.relative_to(segprod_out).parts[1]
            r = ref[(ref.method == tool) & (ref.case == case)].set_index("measure")["ml"]
            if r.empty:
                continue
            for k, v in fn(f).items():
                worst = max(worst, abs(v - float(r[{"cortex": "cortex_voxel"}.get(k, k)])))
            n += 1
    if n < 2:
        raise SystemExit("SAMSEG/FastSurfer recipe check found no SIMON cases")
    return worst


# ------------------------------------------------------------------------------------------- analyze
def complete_scans(d: pd.DataFrame, tools: list) -> pd.DataFrame:
    """Rows of d for the tools, on scans (cases) that every tool has for every structure."""
    d = d[d.tool.isin(tools)]
    n = d.groupby("case")[["tool", "structure"]].apply(lambda g: len(g.drop_duplicates()))
    keep = set(n[n == len(tools) * d.structure.nunique()].index)
    return d[d.case.isin(keep)]


def scanner_offsets(d: pd.DataFrame, tools: list, structure: str) -> pd.DataFrame:
    """Scanners x tools table of additive-fit scanner offsets (log %), rep-1 scans only."""
    cols = {}
    for t in tools:
        s = d[(d.tool == t) & (d.structure == structure) & (d.rep == 1)].copy()
        s["y"] = 100 * np.log(s.ml)
        _, b, _, _ = rp.two_way(s, "person", "scanner", "y")
        cols[t] = b
    m = pd.DataFrame(cols)[tools].sort_index()
    if m.isna().any().any():
        raise ValueError(f"{structure}: incomplete scanners x tools table")
    return m


def centred_cell_matrix(d: pd.DataFrame, tools: list, structure: str) -> pd.DataFrame:
    """Sensitivity: matrix.person_centred_cells (Table 2 definition) on rep-1 scans."""
    s = d[(d.structure == structure) & (d.rep == 1)][["tool", "person", "scanner", "structure", "ml"]]
    c = mx.person_centred_cells(s)
    return c.pivot(index="scanner", columns="tool", values="y")[tools].sort_index()


def repeat_floor(d: pd.DataFrame, tool: str, structure: str) -> tuple[float, int]:
    """Root mean within person-scanner variance of y over same-scanner repeats; number of repeat sets."""
    s = d[(d.tool == tool) & (d.structure == structure)].copy()
    s["y"] = 100 * np.log(s.ml)
    g = s.groupby(["person", "scanner"]).y
    v = g.var(ddof=1)[g.size() > 1]
    return float(np.sqrt(v.mean())), int(len(v))


def drop_scanner(d: pd.DataFrame, label: str | None) -> pd.DataFrame:
    """Rows of d without scanner `label`; None keeps all. An unknown label raises (no silent no-op)."""
    if label is None:
        return d
    if label not in set(d.scanner):
        raise ValueError(f"--drop-scanner {label!r} not among scanners {sorted(set(d.scanner))}")
    return d[d.scanner != label]


def cmd_analyze(a) -> None:
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    d = drop_scanner(pd.read_csv(a.volumes, sep="\t"), a.drop_scanner)
    rng = np.random.default_rng(a.seed)
    rows, sd_rows, offs, meta = [], [], [], {}
    for set_name, tools in SETS.items():
        dc = complete_scans(d, tools)
        meta[set_name] = {"tools": tools, "n_scans": int(dc.case.nunique()),
                          "n_rep1_scans": int(dc[dc.rep == 1].case.nunique()),
                          "n_scanners": int(dc.scanner.nunique()), "n_people": int(dc.person.nunique())}
        for st in STRUCTS:
            m = scanner_offsets(dc, tools, st)
            rows.append({"dataset": "onharmony", "estimator": "additive", "tool_set": set_name, "structure": st,
                         "n_units": m.shape[0], "k_tools": m.shape[1],
                         **rs.shared_fraction(m.to_numpy(), rng, a.n_boot)})
            mc = centred_cell_matrix(dc, tools, st)
            rows.append({"dataset": "onharmony", "estimator": "person_centred_cells", "tool_set": set_name,
                         "structure": st, "n_units": mc.shape[0], "k_tools": mc.shape[1],
                         **rs.shared_fraction(mc.to_numpy(), rng, a.n_boot)})
            if set_name == "all6":
                for t in tools:
                    fl, nrep = repeat_floor(dc, t, st)
                    sd_rows.append({"structure": st, "tool": t, "sd_over_scanners": float(m[t].std(ddof=1)),
                                    "repeat_floor_sd": fl, "n_repeat_sets": nrep})
                    offs += [{"structure": st, "tool": t, "scanner": s_, "offset_logpct": float(v)}
                             for s_, v in m[t].items()]
    for set_name in ("all6", "no_samseg", "new4"):
        for st in STRUCTS:
            m = rs.simon_matrix(a.simon_tsv, SETS[set_name], st)
            rows.append({"dataset": "simon", "estimator": "sessions", "tool_set": set_name, "structure": st,
                         "n_units": m.shape[0], "k_tools": m.shape[1],
                         **rs.shared_fraction(m.to_numpy(), rng, a.n_boot)})
    res = pd.DataFrame(rows)
    sds = pd.DataFrame(sd_rows)
    a.out.mkdir(parents=True)
    res.to_csv(a.out / "shared_fraction.tsv", sep="\t", index=False, float_format="%.4f")
    sds.to_csv(a.out / "sd_per_tool.tsv", sep="\t", index=False, float_format="%.3f")
    pd.DataFrame(offs).to_csv(a.out / "scanner_offsets_all6.tsv", sep="\t", index=False, float_format="%.3f")
    # input for v24_p1/matrix.py --dataset long: rep-1 scans common to all six tools
    mi = a.out / "matrix_input_all6_rep1.tsv"
    dc = complete_scans(d, ALL6)
    dc[(dc.rep == 1) & dc.structure.isin(MAIN4)][["tool", "person", "scanner", "structure", "ml"]].to_csv(
        mi, sep="\t", index=False, float_format="%.4f")
    figure(res, sds, a.out / "rq4_onharmony_shared_fraction.png")
    (a.out / "summary.json").write_text(json.dumps({"sets": meta, "seed": a.seed, "n_boot": a.n_boot,
                                                    "dropped_scanner": a.drop_scanner,
                                                    "command": sys.argv,
                                                    "inputs": {"volumes": str(a.volumes),
                                                               "simon_tsv": str(a.simon_tsv)}}, indent=1))
    show = res[["dataset", "estimator", "tool_set", "structure", "n_units", "k_tools", "shared_fraction",
                "frac_ci_lo", "frac_ci_hi", "shared_sd", "interaction_sd"]]
    print(show.round(3).to_string(index=False))
    print(sds.round(2).to_string(index=False))


def figure(res: pd.DataFrame, sds: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    variants = [("onharmony", "additive", "all6", "ON-Harmony, 6 segmenters, 8 scanners", "#c2410c"),
                ("onharmony", "additive", "new4", "ON-Harmony, 4 (SynthSeg, TigerBX, 2 brainchop)", "#f2a600"),
                ("simon", "sessions", "all6", "SIMON, same 6 segmenters, sessions", "#6a4ce2")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(MAIN4))
    w = 0.26
    for i, (ds, est, st, lab, col) in enumerate(variants):
        q = res[(res.dataset == ds) & (res.estimator == est) & (res.tool_set == st)].set_index("structure").loc[MAIN4]
        xx = x + (i - 1) * w
        ax.bar(xx, 100 * q.shared_fraction, width=w, color=col, label=lab)
        ax.vlines(xx, 100 * q.frac_ci_lo, 100 * q.frac_ci_hi, color="#191919", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in MAIN4])
    ax.set_ylabel("shared fraction of the scanner (ON-Harmony)\nor session (SIMON) variance (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("a  Part of the scanner effect all segmenters share (95% intervals)", fontsize=8, loc="left")
    tools = ALL6
    for j, t in enumerate(tools):
        q = sds[sds.tool == t].set_index("structure").loc[MAIN4]
        bx.scatter(x + (j - 2.5) * 0.11, q.sd_over_scanners, s=16, label=LABEL[t], zorder=3)
    fl = sds.groupby("structure").repeat_floor_sd.agg(["min", "max"]).loc[MAIN4]
    for i_, (lo, hi) in enumerate(fl.to_numpy()):
        bx.add_patch(plt.Rectangle((i_ - 0.38, lo), 0.76, hi - lo, color="#bcd6f5", zorder=1))
    bx.set_xticks(x)
    bx.set_xticklabels([s.capitalize() for s in MAIN4])
    bx.set_ylabel("SD over 8 scanners (%)")
    bx.set_ylim(bottom=0)
    bx.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    bx.set_title("b  SD over scanners per segmenter;\n    blue band: same-scanner repeat SD, range over tools", fontsize=8, loc="left")
    for axx in (ax, bx):
        for sp in ("top", "right"):
            axx.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    for k in ("seg-root", "fastsurfer-dir", "simon-v1-dir", "simon-segextra", "simon-segprod-out"):
        e.add_argument(f"--{k}", required=True, type=Path)
    z = sub.add_parser("analyze")
    for k in ("volumes", "simon-tsv", "out"):
        z.add_argument(f"--{k}", required=True, type=Path)
    z.add_argument("--seed", required=True, type=int)
    z.add_argument("--n-boot", required=True, type=int)
    z.add_argument("--drop-scanner", default=None,
                   help="scanner label to remove before fitting offsets and bootstrapping (unset: keep all); "
                        "e.g. NOT3GEM = GE MR750 (budget_covariance.GE_MR750)")
    a = ap.parse_args(argv)
    (cmd_extract if a.cmd == "extract" else cmd_analyze)(a)


if __name__ == "__main__":
    main()
