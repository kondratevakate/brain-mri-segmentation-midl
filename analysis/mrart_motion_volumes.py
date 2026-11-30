"""MR-ART (ds004173): within-person volume change of motion scans vs the still scan.

Reads FastSurfer seg-only stats (aseg+DKT.VINN.stats) for every scan, sums left+right
structures, and compares HM1 / HM2 with the same person's STAND scan.

Usage (all arguments required, no defaults):
    python -I mrart_motion_volumes.py <derived_dir> <raw_dir> <failures_tsv> <out_dir>

Outputs in <out_dir>: volumes_wide.tsv, change_long.tsv, stats_by_condition.tsv,
stats_by_score.tsv, fig_change_by_condition.png, fig_abs_change_by_score.png.

Definitions (Narai et al. 2022, doi:10.1038/s41597-022-01694-8): STAND = no motion,
HM1 = 5 cued nods, HM2 = 10 cued nods; score 1/2/3 = clinically good / medium / bad,
given by one of two neuroradiologists blind to the condition.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# name -> FreeSurfer label ids summed (left + right)
STRUCTS = {
    "Thalamus": [10, 49],
    "Caudate": [11, 50],
    "Putamen": [12, 51],
    "Pallidum": [13, 52],
    "Hippocampus": [17, 53],
    "Amygdala": [18, 54],
    "Accumbens": [26, 58],
    "Ventral DC": [28, 60],
    "Lateral ventricles": [4, 5, 43, 44],
    "Cerebral white matter": [2, 41],
    "Cerebellar cortex": [8, 47],
    "Brain stem": [16],
}
CORTEX_NAME = "Cerebral cortex (DKT sum)"
MEASURES = {"Brain mask": "MaskVol", "Brain without ventricles": "BrainSegVolNotVent"}
COND = {"headmotion1": "5 nods", "headmotion2": "10 nods"}
SCORE_NAME = {1: "good", 2: "medium", 3: "bad"}
SCORE_COL = {1: "#2a9d8f", 2: "#e9c46a", 3: "#e76f51"}


def read_stats(path):
    vol, meas = {}, {}
    with open(path) as f:
        for line in f:
            if line.startswith("# Measure"):
                p = [x.strip() for x in line[len("# Measure"):].split(",")]
                meas[p[1]] = float(p[3])
            elif not line.startswith("#") and line.strip():
                p = line.split()
                vol[int(p[1])] = float(p[3])
    rec = {k: sum(vol[i] for i in ids) / 1000.0 for k, ids in STRUCTS.items()}
    rec[CORTEX_NAME] = sum(v for i, v in vol.items() if 1000 <= i < 3000) / 1000.0
    for k, m in MEASURES.items():
        rec[k] = meas[m] / 1000.0
    return rec


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        n = len(p) - rank
        prev = min(prev, p[i] * len(p) / n)
        q[i] = prev
    return q


def main(derived_dir, raw_dir, failures_tsv, out_dir):
    derived_dir, raw_dir, out_dir = Path(derived_dir), Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    with open(raw_dir / "derivatives" / "scores.tsv", newline="") as f:
        scores = {r["bids_name"].replace("_T1w", ""): int(r["score"]) for r in csv.DictReader(f, delimiter="\t")}
    failures = set(pd.read_csv(failures_tsv, sep="\t")["sid"])

    rows = []
    for sub_out in ("out", "out_nocc"):
        for d in sorted((derived_dir / sub_out).iterdir()):
            st = d / "stats" / "aseg+DKT.VINN.stats"
            if not st.exists():
                raise FileNotFoundError(st)
            sub, acq = d.name.split("_acq-")
            rows.append({"sid": d.name, "sub": sub, "acq": acq, "score": scores[d.name],
                         "source": sub_out, "kate_failure": d.name in failures, **read_stats(st)})
    wide = pd.DataFrame(rows)
    if wide["sid"].duplicated().any():
        raise ValueError("duplicate scan ids across out/ and out_nocc/")
    wide.to_csv(out_dir / "volumes_wide.tsv", sep="\t", index=False, float_format="%.4f")
    names = list(STRUCTS) + [CORTEX_NAME] + list(MEASURES)

    still = wide[wide.acq == "standard"].set_index("sub")
    long = []
    for _, r in wide[wide.acq != "standard"].iterrows():
        if r["sub"] not in still.index:
            continue
        s = still.loc[r["sub"]]
        for n in names:
            long.append({"sid": r.sid, "sub": r["sub"], "condition": COND[r.acq], "score": r.score,
                         "still_score": s.score, "kate_failure": r.kate_failure, "structure": n,
                         "still_ml": s[n], "motion_ml": r[n], "change_pct": 100 * (r[n] - s[n]) / s[n]})
    long = pd.DataFrame(long)
    long.to_csv(out_dir / "change_long.tsv", sep="\t", index=False, float_format="%.4f")

    def summarise(df, keys):
        out = []
        for key, g in df.groupby(keys, sort=False):
            y = g.change_pct.to_numpy()
            p = stats.wilcoxon(y).pvalue if len(y) >= 10 else np.nan
            out.append({**dict(zip(keys, key)), "n": len(y), "median_pct": np.median(y),
                        "q25_pct": np.percentile(y, 25), "q75_pct": np.percentile(y, 75),
                        "median_abs_pct": np.median(np.abs(y)), "p95_abs_pct": np.percentile(np.abs(y), 95),
                        "wilcoxon_p": p})
        out = pd.DataFrame(out)
        ok = out.wilcoxon_p.notna()
        out.loc[ok, "bh_q"] = bh(out.loc[ok, "wilcoxon_p"])
        return out

    parts = []
    for label, df in (("all scans (primary)", long), ("without 13 visibly broken segmentations (comparison only)", long[~long.kate_failure])):
        s = summarise(df, ["structure", "condition"])
        s.insert(0, "sample", label)
        parts.append(s)
    pd.concat(parts).to_csv(out_dir / "stats_by_condition.tsv", sep="\t", index=False, float_format="%.4g")

    # Primary analysis uses every scan (Kate, 2026-11-29): a segmentation that breaks on a motion
    # scan is part of the measured effect. The 13 visibly broken scans are marked, not removed.
    clean = long
    by_score = summarise(clean, ["structure", "score"])
    rho = []
    for n, g in clean.groupby("structure", sort=False):
        r = stats.spearmanr(g.score, g.change_pct.abs())
        rho.append({"structure": n, "spearman_rho_score_vs_abs_change": r.statistic, "spearman_p": r.pvalue})
    by_score.merge(pd.DataFrame(rho), on="structure").to_csv(
        out_dir / "stats_by_score.tsv", sep="\t", index=False, float_format="%.4g")

    # Figure 1: signed change per structure and condition; failed segmentations drawn as crosses.
    fig, axes = plt.subplots(3, 5, figsize=(20, 11))
    rng = np.random.default_rng(0)
    for ax, n in zip(axes.ravel(), names):
        g = long[long.structure == n]
        for xi, c in enumerate(COND.values()):
            gc = g[g.condition == c]
            ok, bad = gc[~gc.kate_failure], gc[gc.kate_failure]
            ax.scatter(xi + rng.uniform(-0.2, 0.2, len(ok)), ok.change_pct, s=10, alpha=0.75,
                       c=[SCORE_COL[s] for s in ok.score], edgecolors="none")
            ax.scatter(np.full(len(bad), xi + 0.32), bad.change_pct, marker="x", c="black", s=22)
            ax.boxplot(gc.change_pct, positions=[xi], widths=0.5, showfliers=False, medianprops={"color": "black"})
            ax.set_xlabel("")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"{c}\nn={int((g.condition == c).sum())}" for c in COND.values()])
        med = [g[g.condition == c].change_pct.median() for c in COND.values()]
        ax.set_title(f"{n}\nmedian {med[0]:+.1f}% / {med[1]:+.1f}%", fontsize=10)
        ax.set_ylabel("volume change vs still scan, %")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=SCORE_COL[s], label=f"radiologist: {SCORE_NAME[s]}") for s in (1, 2, 3)]
    handles.append(plt.Line2D([], [], marker="x", ls="", color="black", label="segmentation visibly broken (visual QC), included in box"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10)
    fig.suptitle("MR-ART, FastSurfer 2.5.3 seg-only: each dot = one motion scan compared with the same person's still scan", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out_dir / "fig_change_by_condition.png", dpi=110)
    plt.close(fig)

    # Figure 2: median absolute change by radiologist score of the motion scan (all scans).
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(names))
    for k, s in enumerate((1, 2, 3)):
        g = clean[clean.score == s]
        med = [g[g.structure == n].change_pct.abs().median() for n in names]
        nscan = g.sid.nunique()
        ax.bar(x + (k - 1) * 0.27, med, 0.27, color=SCORE_COL[s], label=f"radiologist: {SCORE_NAME[s]} (n={nscan} motion scans)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel("median absolute volume change vs still scan, %")
    ax.set_title("MR-ART, FastSurfer 2.5.3 seg-only: size of the volume change by image quality of the motion scan")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_abs_change_by_score.png", dpi=110)
    plt.close(fig)
    print(f"scans {len(wide)}, people with still scan {len(still)}, motion pairs {long.sid.nunique()}, "
          f"failures matched {int(wide.kate_failure.sum())}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
