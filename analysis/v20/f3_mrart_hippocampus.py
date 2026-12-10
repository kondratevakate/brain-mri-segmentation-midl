"""F3-hipp / W7b (v20, exploratory): the MR-ART skull figure (Fig 3 of the paper) with a hippocampus box.

The paper figure (mrart_bone_summary.make_figure_paper, drawn into mrart_skull_fig_paper_v10_20261209) has no
hippocampus because bone_vs_brain_all.tsv has no hippocampus column. Here the Hippocampus rows of change_long.tsv
(same FastSurfer 2.5.3 run, same still-vs-motion change_pct definition) are merged by scan id. The merge is anchored:
the Thalamus, Amygdala, white matter and cortex changes of change_long.tsv must equal the columns of
bone_vs_brain_all.tsv (|diff| < 1e-3 %), and the scan sets must be identical (288 scans).

The original script and figure are not modified. Writes into a new folder: the redrawn figure (PNG, PDF), the
merged table, per-measure medians, and a side-by-side PNG (old v10 | new) for visual QC.

    python -I f3_mrart_hippocampus.py --bone TSV --change-long TSV --old-png PNG --old-label STR --out DIR

v20 flags14 run: --bone is the 14-flag copy of the table (results/v20_judges_followup/t6c_mrart_skull_14/
bone_vs_brain_all_flags14.tsv; visibly_broken from segmentation_failures_v2_20261208.tsv, = kate_failure of
change_long.tsv). The first v20 run (mrart_skull_fig_hipp_v20_20261210) used the 13-flag table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrart_bone_summary as mbs  # noqa: E402

# hippocampus placed next to the amygdala (both medial temporal); other boxes in the v10 order
MEASURES_V20 = {
    "skull_cap_scale_volume_pct": "Skull cap\n(bone + scalp)",
    "brain_mask_pct": "Brain mask",
    "thalamus_pct": "Thalamus",
    "white_matter_pct": "White matter",
    "cortex_pct": "Cortex",
    "hippocampus_pct": "Hippocampus",
    "amygdala_pct": "Amygdala",
}
ANCHOR = {"Thalamus": "thalamus_pct", "Amygdala": "amygdala_pct", "Cerebral white matter": "white_matter_pct",
          "Cerebral cortex (DKT sum)": "cortex_pct", "Brain mask": "brain_mask_pct"}
WIDTH_RATIOS = [1.9, 1]  # v10: [1.5, 1] for six boxes
TICKS_V20 = {**mbs.PAPER_TICKS, "Hippocampus": "Hippo-\ncampus", "Amygdala": "Amyg-\ndala"}


def merge(bone: Path, change_long: Path) -> pd.DataFrame:
    d = pd.read_csv(bone, sep="\t")
    c = pd.read_csv(change_long, sep="\t")
    for struct, col in ANCHOR.items():
        s = c[c.structure == struct].set_index("sid")["change_pct"]
        if set(s.index) != set(d.sid):
            raise SystemExit(f"anchor: scan sets differ for {struct}")
        dev = (d.set_index("sid")[col] - s.loc[d.sid].to_numpy()).abs().max()
        print(f"anchor {struct:28s} max |diff| = {dev:.2e} %")
        if dev > 1e-3:
            raise SystemExit(f"anchor: {struct} differs from {col} by {dev}")
    h = c[c.structure == "Hippocampus"].set_index("sid")["change_pct"]
    if len(h) != len(d) or set(h.index) != set(d.sid):
        raise SystemExit("hippocampus rows do not cover the figure's scans")
    d["hippocampus_pct"] = h.loc[d.sid].to_numpy()
    return d


def make_figure_v20(d: pd.DataFrame):
    """mrart_bone_summary.make_figure_paper with MEASURES_V20 and a wider left panel; everything else identical."""
    with plt.rc_context(mbs.PAPER_RC):
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(mbs.PAPER_W, mbs.PAPER_H), dpi=300,
                                      gridspec_kw={"width_ratios": WIDTH_RATIOS})
        rng = np.random.default_rng(0)
        floor = 0.01
        for xi, (col, label) in enumerate(MEASURES_V20.items()):
            y = np.maximum(d[col].abs().to_numpy(), floor)
            ax.scatter(xi + rng.uniform(-0.25, 0.25, len(y)), y, s=2, alpha=0.7,
                       c=[mbs.SCORE_COL[s] for s in d.radiologist_score], edgecolors="none")
            ax.boxplot(y, positions=[xi], widths=0.6, showfliers=False,
                       medianprops={"color": "black", "lw": 0.8}, boxprops={"lw": 0.6},
                       whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
            ax.text(xi, 180, f"{np.median(d[col].abs()):.2f}%", ha="center", va="center", fontsize=mbs.PAPER_FONT)
        ax.text(-0.6, 400, "median:", ha="left", va="bottom", fontsize=mbs.PAPER_FONT, color="#444444")
        ax.set_yscale("log")
        ax.set_ylim(floor, 400)
        ax.set_yticks([0.01, 0.1, 1, 10, 100])
        ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_xticks(range(len(MEASURES_V20)))
        ax.set_xticklabels([TICKS_V20.get(v, v) for v in MEASURES_V20.values()])
        ax.set_xlim(-0.6, len(MEASURES_V20) - 0.4)
        ax.set_ylabel("absolute change vs the still scan, % (log)")
        n_people = d.sid.str.split("_acq-").str[0].nunique()
        ax.set_title(f"Size of the change, {len(d)} motion scans of {n_people} people", pad=12)
        ok, bad = d[~d.visibly_broken], d[d.visibly_broken]
        ax2.scatter(ok.skull_cap_scale_volume_pct, ok.cortex_pct, s=5, alpha=0.8,
                    c=[mbs.SCORE_COL[s] for s in ok.radiologist_score], edgecolors="none")
        ax2.scatter(bad.skull_cap_scale_volume_pct, bad.cortex_pct, marker="x", c="black", s=10, linewidths=0.6)
        xlim = 1.1 * d.skull_cap_scale_volume_pct.abs().max()
        ylim = 1.15 * d.cortex_pct.abs().max()
        ax2.set_xlim(-xlim, xlim)
        ax2.set_yscale("symlog", linthresh=5)
        ax2.set_ylim(-ylim, ylim)
        ax2.set_yticks(mbs.PAPER_SYMLOG_TICKS)
        ax2.set_yticklabels([f"{v:g}".replace("-", "−") for v in mbs.PAPER_SYMLOG_TICKS])
        ax2.yaxis.set_minor_locator(plt.NullLocator())
        ax2.axhline(0, color="grey", lw=0.5)
        ax2.axvline(0, color="grey", lw=0.5)
        ax2.set_xlabel("skull cap change, % of volume")
        ax2.set_ylabel("cortex change, % (linear within 5%)")
        ax2.set_title("Cortex against skull cap, per scan", pad=12)
        rho_abs = stats.spearmanr(d.skull_cap_scale_volume_pct.abs(), d.cortex_pct.abs()).statistic
        ax2.text(0.03, 0.97, f"Spearman ρ = {rho_abs:.2f}\n(absolute changes)", transform=ax2.transAxes,
                 va="top", fontsize=mbs.PAPER_FONT, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=mbs.SCORE_COL[s],
                              label=f"radiologist score: {mbs.SCORE_NAME[s]}") for s in (1, 2, 3)]
        handles.append(plt.Line2D([], [], marker="x", ls="", ms=4, color="black",
                                  label="segmentation visibly broken (right panel)"))
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, handletextpad=0.3,
                   columnspacing=1.5)
        fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=1.5)
    return fig


def side_by_side(old_png: Path, new_png: Path, out_png: Path, old_label: str) -> None:
    a, b = plt.imread(old_png), plt.imread(new_png)
    fig, axs = plt.subplots(2, 1, figsize=(10, 10), dpi=150)
    for ax, im, t in zip(axs, (a, b), (f"old: {old_label}",
                                       "new: v20, hippocampus added")):
        ax.imshow(im)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    for a in ("--bone", "--change-long", "--old-png", "--out"):
        p.add_argument(a, required=True, type=Path)
    p.add_argument("--old-label", required=True, help="title of the old figure in the QC side-by-side")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    d = merge(a.bone, a.change_long)
    d.to_csv(a.out / "bone_vs_brain_all_with_hippocampus.tsv", sep="\t", index=False, float_format="%.4f")
    med = pd.DataFrame([dict(measure=k, label=v.replace("\n", " "), n=len(d), median_abs_pct=d[k].abs().median(),
                             median_abs_good=d[d.radiologist_score == 1][k].abs().median(),
                             median_abs_medium=d[d.radiologist_score == 2][k].abs().median(),
                             median_abs_bad=d[d.radiologist_score == 3][k].abs().median())
                        for k, v in MEASURES_V20.items()])
    med.to_csv(a.out / "medians.tsv", sep="\t", index=False, float_format="%.4f")
    print(med.to_string(index=False))
    fig = make_figure_v20(d)
    png = a.out / "fig_bone_vs_segmentation_paper_hipp.png"
    fig.savefig(png, dpi=300)
    fig.savefig(a.out / "fig_bone_vs_segmentation_paper_hipp.pdf")
    plt.close(fig)
    side_by_side(a.old_png, png, a.out / "qc_old_vs_new.png", a.old_label)
    (a.out / "run_config.json").write_text(json.dumps({k: str(x) for k, x in vars(a).items()}, indent=2))


if __name__ == "__main__":
    main()
