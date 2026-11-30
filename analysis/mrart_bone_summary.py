"""Merge the MR-ART bone-vs-brain parts and summarise skull shell scale next to segmentation volumes.

Usage (all arguments required):
    python -I mrart_bone_summary.py <bone_run_dir> <failures_tsv> <out_dir>

<bone_run_dir> holds part*/bone_vs_brain.tsv written by mrart_bone_smoke.py. Outputs in <out_dir>:
bone_vs_brain_all.tsv, bone_stats.tsv (both samples: all scans, and without the visibly broken
segmentations), fig_bone_vs_segmentation.png.

The skull measure is the similarity scale of a registration restricted to the skull cap shell
(bone + scalp, outside the brain mask), expressed as a volume change: 100 * (scale^3 - 1).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

MEASURES = {
    "skull_cap_scale_volume_pct": "Skull cap\n(bone + scalp)",
    "brain_mask_pct": "Brain mask",
    "thalamus_pct": "Thalamus",
    "white_matter_pct": "White matter",
    "cortex_pct": "Cortex",
    "amygdala_pct": "Amygdala",
}
COND = {"headmotion1": "5 nods", "headmotion2": "10 nods"}
SCORE_NAME = {1: "good", 2: "medium", 3: "bad"}
SCORE_COL = {1: "#2a9d8f", 2: "#e9c46a", 3: "#e76f51"}


def main(run_dir, failures_tsv, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    parts = sorted(run_dir.glob("part*/bone_vs_brain.tsv"))
    if not parts:
        raise FileNotFoundError(f"no part*/bone_vs_brain.tsv in {run_dir}")
    d = pd.concat([pd.read_csv(p, sep="\t") for p in parts], ignore_index=True)
    if d.sid.duplicated().any():
        raise ValueError("duplicate scan ids across parts")
    d["condition"] = d.sid.str.split("_acq-").str[1].map(COND)
    if d.condition.isna().any():
        raise ValueError("unknown acquisition label")
    d["visibly_broken"] = d.sid.isin(set(pd.read_csv(failures_tsv, sep="\t")["sid"]))
    d.to_csv(out_dir / "bone_vs_brain_all.tsv", sep="\t", index=False, float_format="%.4f")

    rows = []
    samples = (("all scans", d), ("without visibly broken segmentations", d[~d.visibly_broken]))
    for sample, df in samples:
        groups = [("both", df)] + [(c, df[df.condition == c]) for c in COND.values()] + \
                 [(f"radiologist {SCORE_NAME[s]}", df[df.radiologist_score == s]) for s in (1, 2, 3)]
        for gname, g in groups:
            for col, label in MEASURES.items():
                y = g[col].to_numpy()
                rows.append({"sample": sample, "group": gname, "measure": label.replace("\n", " "), "n": len(y),
                             "median_pct": np.median(y), "median_abs_pct": np.median(np.abs(y)),
                             "p95_abs_pct": np.percentile(np.abs(y), 95), "max_abs_pct": np.abs(y).max(),
                             "wilcoxon_p_vs_zero": stats.wilcoxon(y).pvalue if len(y) >= 10 else np.nan})
        for col in ("brain_mask_pct", "cortex_pct"):
            r = stats.spearmanr(df.skull_cap_scale_volume_pct.abs(), df[col].abs())
            rows.append({"sample": sample, "group": "both", "n": len(df),
                         "measure": f"Spearman rho: abs skull cap change vs abs {col}",
                         "median_pct": r.statistic, "wilcoxon_p_vs_zero": r.pvalue})
    pd.DataFrame(rows).to_csv(out_dir / "bone_stats.tsv", sep="\t", index=False, float_format="%.4g")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(0)
    floor = 0.01  # values below are drawn at the floor of the log axis
    for xi, (col, label) in enumerate(MEASURES.items()):
        y = np.maximum(d[col].abs().to_numpy(), floor)
        ax.scatter(xi + rng.uniform(-0.25, 0.25, len(y)), y, s=9, alpha=0.7,
                   c=[SCORE_COL[s] for s in d.radiologist_score], edgecolors="none")
        ax.boxplot(y, positions=[xi], widths=0.6, showfliers=False, medianprops={"color": "black"})
        ax.text(xi, 130, f"median {np.median(d[col].abs()):.2f}%\n95th pct {np.percentile(d[col].abs(), 95):.1f}%",
                ha="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(floor, 400)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_xticks(range(len(MEASURES)))
    ax.set_xticklabels(MEASURES.values())
    ax.set_ylabel("absolute change vs the same person's still scan, % (log scale)")
    ax.set_title(f"Size of the change, all {len(d)} motion scans of {d.sid.str.split('_acq-').str[0].nunique()} people")
    handles = [plt.Line2D([], [], marker="o", ls="", color=SCORE_COL[s], label=f"radiologist: {SCORE_NAME[s]}") for s in (1, 2, 3)]
    ax.legend(handles=handles, loc="lower right", fontsize=9)

    ok, bad = d[~d.visibly_broken], d[d.visibly_broken]
    ax2.scatter(ok.skull_cap_scale_volume_pct, ok.cortex_pct, s=12, alpha=0.75,
                c=[SCORE_COL[s] for s in ok.radiologist_score], edgecolors="none")
    ax2.scatter(bad.skull_cap_scale_volume_pct, bad.cortex_pct, marker="x", c="black", s=28,
                label="segmentation visibly broken (visual QC)")
    lim = 1.05 * d.cortex_pct.abs().max()
    ax2.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8, ls="--", label="equal change")
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.axvline(0, color="grey", lw=0.6)
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_xlabel("skull cap change, % of volume (same axis range as cortex)")
    ax2.set_ylabel("cortex volume change, %")
    ax2.set_title("Cortex change against skull cap change, one dot = one motion scan")
    ax2.legend(loc="lower right", fontsize=9)
    fig.suptitle("MR-ART: the skull cap of a person stays the same size on motion scans, the segmented brain does not", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "fig_bone_vs_segmentation.png", dpi=110)
    print(f"pairs {len(d)}, visibly broken matched {int(d.visibly_broken.sum())}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
