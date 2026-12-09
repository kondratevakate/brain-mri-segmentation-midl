"""Merge the MR-ART bone-vs-brain parts and summarise skull shell scale next to segmentation volumes.

Usage (all arguments required):
    python -I mrart_bone_summary.py <bone_run_dir> <failures_tsv> <out_dir>

<bone_run_dir> holds part*/bone_vs_brain.tsv written by mrart_bone_smoke.py. Outputs in <out_dir>:
bone_vs_brain_all.tsv, bone_stats.tsv (both samples: all scans, and without the visibly broken
segmentations), fig_bone_vs_segmentation.png.

Print-size figure (v0.9; 6.3 in wide, every text >= 7 pt) from an existing merged table, into a new folder:
    python -I mrart_bone_summary.py --paper-figure <bone_vs_brain_all.tsv> <out_dir>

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


def make_figure(d):
    """Two panels: size of the change per measure, and cortex against skull cap with independent axes."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(18, 7.5), gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(0)
    floor = 0.01  # values below are drawn at the floor of the log axis
    for xi, (col, label) in enumerate(MEASURES.items()):
        y = np.maximum(d[col].abs().to_numpy(), floor)
        ax.scatter(xi + rng.uniform(-0.25, 0.25, len(y)), y, s=9, alpha=0.7,
                   c=[SCORE_COL[s] for s in d.radiologist_score], edgecolors="none")
        ax.boxplot(y, positions=[xi], widths=0.6, showfliers=False, medianprops={"color": "black"})
        ax.text(xi, 130, f"median {np.median(d[col].abs()):.2f}%\n95th pct {np.percentile(d[col].abs(), 95):.1f}%",
                ha="center", fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(floor, 400)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_xticks(range(len(MEASURES)))
    ax.set_xticklabels(MEASURES.values())
    ax.set_ylabel("absolute change vs the same person's still scan, % (log scale)")
    ax.set_title(f"Size of the change, all {len(d)} motion scans of {d.sid.str.split('_acq-').str[0].nunique()} people")
    ok, bad = d[~d.visibly_broken], d[d.visibly_broken]
    ax2.scatter(ok.skull_cap_scale_volume_pct, ok.cortex_pct, s=34, alpha=0.8,
                c=[SCORE_COL[s] for s in ok.radiologist_score], edgecolors="none")
    ax2.scatter(bad.skull_cap_scale_volume_pct, bad.cortex_pct, marker="x", c="black", s=60)
    # the two axes have their own ranges: the skull cap spans about 1 %, the cortex tens of percent
    xlim = 1.1 * d.skull_cap_scale_volume_pct.abs().max()
    ylim = 1.15 * d.cortex_pct.abs().max()
    ax2.set_xlim(-xlim, xlim)
    ax2.set_yscale("symlog", linthresh=5)
    ax2.set_ylim(-ylim, ylim)
    yt = [-50, -20, -10, -5, -2.5, 0, 2.5, 5, 10, 20, 50]
    ax2.set_yticks(yt)
    ax2.set_yticklabels([f"{v:g}" for v in yt])
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.axvline(0, color="grey", lw=0.6)
    ax2.set_xlabel("skull cap change, % of volume (own axis range)", fontsize=12)
    ax2.set_ylabel("cortex volume change, % (linear within 5 %, log beyond)", fontsize=12)
    ax2.set_title("Cortex against skull cap, one marker = one motion scan", fontsize=13)
    ax2.tick_params(labelsize=11)
    rho_abs = stats.spearmanr(d.skull_cap_scale_volume_pct.abs(), d.cortex_pct.abs()).statistic
    rho_signed = stats.spearmanr(d.skull_cap_scale_volume_pct, d.cortex_pct).statistic
    ax2.text(0.02, 0.98, f"Spearman rho = {rho_abs:.2f} (absolute changes)\n"
             f"rho = {rho_signed:.2f} (signed changes), n = {len(d)}", transform=ax2.transAxes,
             va="top", fontsize=12, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=SCORE_COL[s], label=f"radiologist score: {SCORE_NAME[s]}")
               for s in (1, 2, 3)]
    handles.append(plt.Line2D([], [], marker="x", ls="", ms=9, color="black",
                              label="segmentation visibly broken (right panel)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=12, frameon=False)
    ax.tick_params(labelsize=11)
    ax.yaxis.label.set_size(12)
    fig.suptitle("MR-ART: under head motion the skull cap measure changes little, the segmented volumes change more",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    return fig


# ---- print-size layout (v0.9, 2026-12-09): the same two panels at 6.3 in, every text >= 7 pt --------------------
PAPER_W, PAPER_H = 6.3, 3.0  # in
PAPER_FONT = 7.0  # pt, the smallest text size allowed at print size
PAPER_TITLE_FONT = 8.0
# v0.10: 10 dropped from the symlog axis; at print size the labels 5/10/20/50 were less than one text line apart
PAPER_SYMLOG_TICKS = [-50, -20, -5, 0, 5, 20, 50]
PAPER_TICKS = {"Skull cap\n(bone + scalp)": "Skull cap\n(bone +\nscalp)", "Brain mask": "Brain\nmask",
               "White matter": "White\nmatter"}
PAPER_RC = {"font.size": PAPER_FONT, "axes.labelsize": PAPER_FONT, "xtick.labelsize": PAPER_FONT,
            "ytick.labelsize": PAPER_FONT, "axes.titlesize": PAPER_TITLE_FONT, "legend.fontsize": PAPER_FONT,
            "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
            "xtick.major.size": 2.5, "ytick.major.size": 2.5}


def make_figure_paper(d):
    """The two panels of make_figure at print width. The in-panel 95th percentiles and the suptitle are dropped
    (the caption and the text carry them); the median of each measure stays above its box."""
    with plt.rc_context(PAPER_RC):
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(PAPER_W, PAPER_H), dpi=300,
                                      gridspec_kw={"width_ratios": [1.5, 1]})
        rng = np.random.default_rng(0)
        floor = 0.01  # values below are drawn at the floor of the log axis
        for xi, (col, label) in enumerate(MEASURES.items()):
            y = np.maximum(d[col].abs().to_numpy(), floor)
            ax.scatter(xi + rng.uniform(-0.25, 0.25, len(y)), y, s=2, alpha=0.7,
                       c=[SCORE_COL[s] for s in d.radiologist_score], edgecolors="none")
            ax.boxplot(y, positions=[xi], widths=0.6, showfliers=False,
                       medianprops={"color": "black", "lw": 0.8}, boxprops={"lw": 0.6},
                       whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
            ax.text(xi, 180, f"{np.median(d[col].abs()):.2f}%", ha="center", va="center", fontsize=PAPER_FONT)
        ax.text(-0.6, 400, "median:", ha="left", va="bottom", fontsize=PAPER_FONT, color="#444444")
        ax.set_yscale("log")
        ax.set_ylim(floor, 400)
        ax.set_yticks([0.01, 0.1, 1, 10, 100])
        ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_xticks(range(len(MEASURES)))
        ax.set_xticklabels([PAPER_TICKS.get(v, v) for v in MEASURES.values()])
        ax.set_xlim(-0.6, len(MEASURES) - 0.4)
        ax.set_ylabel("absolute change vs the still scan, % (log)")
        n_people = d.sid.str.split("_acq-").str[0].nunique()
        ax.set_title(f"Size of the change, {len(d)} motion scans of {n_people} people", pad=12)
        ok, bad = d[~d.visibly_broken], d[d.visibly_broken]
        ax2.scatter(ok.skull_cap_scale_volume_pct, ok.cortex_pct, s=5, alpha=0.8,
                    c=[SCORE_COL[s] for s in ok.radiologist_score], edgecolors="none")
        ax2.scatter(bad.skull_cap_scale_volume_pct, bad.cortex_pct, marker="x", c="black", s=10, linewidths=0.6)
        xlim = 1.1 * d.skull_cap_scale_volume_pct.abs().max()
        ylim = 1.15 * d.cortex_pct.abs().max()
        ax2.set_xlim(-xlim, xlim)
        ax2.set_yscale("symlog", linthresh=5)
        ax2.set_ylim(-ylim, ylim)
        ax2.set_yticks(PAPER_SYMLOG_TICKS)
        ax2.set_yticklabels([f"{v:g}".replace("-", "−") for v in PAPER_SYMLOG_TICKS])  # true minus, as on x
        ax2.yaxis.set_minor_locator(plt.NullLocator())
        ax2.axhline(0, color="grey", lw=0.5)
        ax2.axvline(0, color="grey", lw=0.5)
        ax2.set_xlabel("skull cap change, % of volume")
        ax2.set_ylabel("cortex change, % (linear within 5%)")
        ax2.set_title("Cortex against skull cap, per scan", pad=12)
        rho_abs = stats.spearmanr(d.skull_cap_scale_volume_pct.abs(), d.cortex_pct.abs()).statistic
        ax2.text(0.03, 0.97, f"Spearman \u03c1 = {rho_abs:.2f}\n(absolute changes)", transform=ax2.transAxes,
                 va="top", fontsize=PAPER_FONT, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=SCORE_COL[s],
                              label=f"radiologist score: {SCORE_NAME[s]}") for s in (1, 2, 3)]
        handles.append(plt.Line2D([], [], marker="x", ls="", ms=4, color="black",
                                  label="segmentation visibly broken (right panel)"))
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, handletextpad=0.3,
                   columnspacing=1.5)
        fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=1.5)
    return fig


def paper_figure(merged_tsv, out_dir):
    """Print-size figure from the merged table that main() wrote (bone_vs_brain_all.tsv); new folder only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    d = pd.read_csv(merged_tsv, sep="\t")
    if d.visibly_broken.dtype != bool:
        raise ValueError("visibly_broken must be boolean")
    fig = make_figure_paper(d)
    fig.savefig(out_dir / "fig_bone_vs_segmentation_paper.png", dpi=300)
    fig.savefig(out_dir / "fig_bone_vs_segmentation_paper.pdf")
    plt.close(fig)
    return out_dir / "fig_bone_vs_segmentation_paper.png"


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

    make_figure(d).savefig(out_dir / "fig_bone_vs_segmentation.png", dpi=110)
    print(f"pairs {len(d)}, visibly broken matched {int(d.visibly_broken.sum())}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--paper-figure":
        paper_figure(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4:
        main(*sys.argv[1:])
    else:
        sys.exit(__doc__)
