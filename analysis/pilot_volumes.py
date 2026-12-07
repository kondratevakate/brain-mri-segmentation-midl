"""Volumes from the physics-simulation pilot (MR-ART perturbations) and the M4Raw averaging pilot.

Part A, MR-ART (5 people, perturbed_pilot_v1): per condition, volume change against the unperturbed original,
100 * log(V_cond / V_orig), for FastSurfer 2.5.3 and SynthSeg 7.4.1 robust. shift05 is the method floor (same
anatomy, image resampled by half a voxel). Also SynthSeg QC scores per condition, to see whether a mask that the
QC calls good can still carry a volume shift.
Part B, M4Raw (30 people, 0.3 T, 5 mm slices): SynthSeg on single repetitions and on magnitude means of 2 and 3.
Within-person SD over the three single repetitions (no repositioning between them: noise plus motion);
paired difference mean123 vs the mean of the three single-repetition volumes (does higher SNR shift volume?).
Aggregates only, tags only (no participant IDs).

usage: python -I pilot_volumes.py <mrart pilot seg dir> <m4raw seg dir> <out prefix>
  seg dirs contain out_fs/<tag>_<cond>/stats/aseg+DKT.VINN.stats and out_ss/<tag>_<cond>_vol.csv, _qc.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MR, M4, OUTP = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
STRUCT = {  # report name -> (FastSurfer aseg names, SynthSeg column substrings, both hemispheres summed)
    "hippocampus": (["Left-Hippocampus", "Right-Hippocampus"], ["hippocampus"]),
    "amygdala": (["Left-Amygdala", "Right-Amygdala"], ["amygdala"]),
    "thalamus": (["Left-Thalamus", "Right-Thalamus"], ["thalamus"]),
    "putamen": (["Left-Putamen", "Right-Putamen"], ["putamen"]),
    "lateral ventricles": (["Left-Lateral-Ventricle", "Right-Lateral-Ventricle"], ["lateral ventricle"]),
    "cerebral cortex": (None, ["cerebral cortex"]),
    "cerebral white matter": (None, ["cerebral white matter"]),
}


def fs_stats(d):
    v = {}
    for line in (d / "stats" / "aseg+DKT.VINN.stats").read_text().splitlines():
        f = line.split()
        if not line.startswith("#") and len(f) > 4:
            v[f[4]] = float(f[3])
    out = {}
    for k, (names, _) in STRUCT.items():
        if names and all(n in v for n in names):
            out[k] = sum(v[n] for n in names)
    # cortex and white matter from the DKT cortical labels and aseg WM
    ctx = sum(val for n, val in v.items() if n.startswith("ctx-lh-") or n.startswith("ctx-rh-"))
    if ctx:
        out["cerebral cortex"] = ctx
    wm = [v.get("Left-Cerebral-White-Matter"), v.get("Right-Cerebral-White-Matter")]
    if all(wm):
        out["cerebral white matter"] = sum(wm)
    return out


def ss_vol(f):
    row = pd.read_csv(f).iloc[0]
    cols = {c.lower().strip(): c for c in row.index}
    out = {}
    for k, (_, subs) in STRUCT.items():
        # exact "left X" / "right X" names: a substring match would add "inferior lateral ventricle" to the
        # lateral ventricles, which FastSurfer counts separately (Inf-Lat-Vent)
        hit = [cols[c] for c in cols if any(c in (f"left {s}", f"right {s}") for s in subs)]
        if hit:
            out[k] = float(sum(row[c] for c in hit))
    return out


def ss_qc(f):
    row = pd.read_csv(f).iloc[0]
    return {c.strip(): float(row[c]) for c in row.index if c.strip().lower() != "subject"}


def split(name):
    tag, cond = name.split("_", 1)
    return tag, cond


lines = []
# ---------------- Part A ----------------
rows = []
failed = set()
if (MR / "status_fs.tsv").exists():
    failed = {l.split("\t")[0] for l in (MR / "status_fs.tsv").read_text().splitlines() if "\tFAILED" in l}
fsv = {}
for d in sorted((MR / "out_fs").glob("pilot*_*")):
    if d.name not in failed and (d / "stats" / "aseg+DKT.VINN.stats").exists():
        fsv[split(d.name)] = fs_stats(d)
# optional 4th argument: a seg dir whose out_fs replaces these conditions (v2 inputs with negatives clipped)
OVR = Path(sys.argv[4]) if len(sys.argv) > 4 else None
if OVR:
    for d in sorted((OVR / "out_fs").glob("pilot*_*")):
        fsv[split(d.name)] = fs_stats(d)
for (tag, cond), v in fsv.items():
    for k, val in v.items():
        rows.append(("FastSurfer", tag, cond, k, val))
# scans whose corpus-callosum module failed were rerun with --no_cc together with their original (same flags);
# the pair enters as cond "<cond>" and "original_nocc", and its change uses original_nocc as the reference
nocc = {}
for d in sorted((MR / "out_fs_nocc").glob("pilot*_*")) if (MR / "out_fs_nocc").exists() else []:
    tag, cond = split(d.name)
    nocc[(tag, cond)] = fs_stats(d)
for (tag, cond), v in nocc.items():
    if cond != "original" and (tag, cond) not in fsv:
        for k, val in v.items():
            rows.append(("FastSurfer", tag, cond, k, val))
            rows.append(("FastSurfer", tag, f"{cond}_ref", k, nocc[(tag, "original")][k]))
for f in sorted((MR / "out_ss").glob("pilot*_vol.csv")):
    tag, cond = split(f.name[: -len("_vol.csv")])
    for k, val in ss_vol(f).items():
        rows.append(("SynthSeg", tag, cond, k, val))
A = pd.DataFrame(rows, columns=["tool", "tag", "cond", "structure", "vol"])
w = A.pivot_table(index=["tool", "structure", "tag"], columns="cond", values="vol")
conds = [c for c in ["shift05", "noise2", "noise5", "bias20", "distort2"] if c in w.columns]
ch = pd.DataFrame({c: 100 * np.log(w[c] / w[f"{c}_ref"].fillna(w["original"]) if f"{c}_ref" in w.columns
                                     else w[c] / w["original"]) for c in conds})
if nocc:
    t0 = {k: 100 * np.log(nocc[(t, "original")][k] / w.loc[("FastSurfer", k, t), "original"])
          for (t, c) in nocc if c == "original" for k in nocc[(t, c)]}
    lines.append("Check: FastSurfer original with --no_cc vs with CC module, %% volume difference: "
                 + ", ".join(f"{k} {v:+.3f}" for k, v in t0.items()))
ch.reset_index().to_csv(f"{OUTP}_mrart_change_per_person.tsv", sep="\t", index=False, float_format="%.3f")
summ = ch.groupby(level=["tool", "structure"]).agg(lambda x: f"{np.median(x):+.2f} [{x.min():+.2f}, {x.max():+.2f}]")
lines.append("A. MR-ART pilot, n=%d people: volume change vs original, %% (median [min, max])" % w.index.get_level_values("tag").nunique())
lines.append(summ.to_string())
absmed = ch.abs().groupby(level=["tool", "structure"]).median()
lines.append("\n   median |change| %, same table:")
lines.append(absmed.round(2).to_string())

qrows = []
for f in sorted((MR / "out_ss").glob("pilot*_qc.csv")):
    tag, cond = split(f.name[: -len("_qc.csv")])
    for k, val in ss_qc(f).items():
        qrows.append((tag, cond, k, val))
if qrows:
    Q = pd.DataFrame(qrows, columns=["tag", "cond", "qc_item", "score"])
    q = Q.pivot_table(index="qc_item", columns="cond", values="score", aggfunc="min")
    lines.append("\n   SynthSeg QC score, minimum over people (scores near 1 = good; FreeSurfer docs treat < 0.65 as suspect [CONFIRM]):")
    lines.append(q.round(2).to_string())

# ---------------- Part B ----------------
rows = []
for f in sorted((M4 / "out_ss").glob("m4raw*_vol.csv")):
    tag, cond = split(f.name[: -len("_vol.csv")])
    for k, val in ss_vol(f).items():
        rows.append((tag, cond, k, val))
B = pd.DataFrame(rows, columns=["tag", "cond", "structure", "vol"])
if len(B):
    wb = B.pivot_table(index=["structure", "tag"], columns="cond", values="vol")
    lv = np.log(wb)
    single = lv[["rep1", "rep2", "rep3"]]
    wsd = 100 * single.std(axis=1, ddof=1)  # within-person SD, % (log scale)
    pooled = 100 * np.sqrt((single.sub(single.mean(axis=1), axis=0) ** 2).sum(axis=1).groupby(level="structure").sum()
                           / (2 * single.groupby(level="structure").size()))
    bias3 = 100 * (lv["mean123"] - single.mean(axis=1))
    bias2 = 100 * (lv["mean12"] - lv[["rep1", "rep2"]].mean(axis=1))
    d12 = 100 * (lv["rep1"] - lv["rep2"]).abs()
    out = pd.DataFrame({
        "n": single.groupby(level="structure").size(),
        "pooled within-person SD % (3 single reps)": pooled,
        "median |rep1-rep2| %": d12.groupby(level="structure").median(),
        "MDC95 % (2.77 x SD)": 2.77 * pooled,
        "mean123 minus mean of singles, % (median)": bias3.groupby(level="structure").median(),
        "  IQR low": bias3.groupby(level="structure").quantile(0.25),
        "  IQR high": bias3.groupby(level="structure").quantile(0.75),
        "mean12 minus mean(rep1,rep2), % (median)": bias2.groupby(level="structure").median(),
    })
    lines.append("\nB. M4Raw 0.3 T, 5 mm slices, SynthSeg robust, %d people" % wb.index.get_level_values("tag").nunique())
    lines.append(out.round(2).to_string())
    wb.reset_index().to_csv(f"{OUTP}_m4raw_volumes.tsv", sep="\t", index=False, float_format="%.1f")
    qrows = []
    for f in sorted((M4 / "out_ss").glob("m4raw*_qc.csv")):
        tag, cond = split(f.name[: -len("_qc.csv")])
        for k, val in ss_qc(f).items():
            qrows.append((tag, cond, k, val))
    if qrows:
        Q = pd.DataFrame(qrows, columns=["tag", "cond", "qc_item", "score"])
        lines.append("\n   SynthSeg QC, median over people:")
        lines.append(Q.pivot_table(index="qc_item", columns="cond", values="score", aggfunc="median").round(2).to_string())

txt = "\n".join(lines)
Path(f"{OUTP}_summary.txt").write_text(txt + "\n")
print(txt)
