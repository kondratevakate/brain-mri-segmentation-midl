"""Motion profile (appendix figure) redrawn with the structures ranked by motion error across the two motion datasets
(K217). Reads an existing analysis/v24_p1/motion_profile.py run; no number is recomputed.

Rank rule: geometric mean of the two datasets' SD of the signed change from the still scan (MR-ART worst score,
ds004332 nodding without correction), largest at the top; the median-absolute-change panel keeps the same order so
the rows line up. The geometric mean is the midpoint on the logarithmic axis, so neither dataset dominates.

    python -I motion_profile_ranked.py --run DIR --out NEW_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results go to a new folder")
    tab = pd.read_csv(a.run / "profile_by_structure.tsv", sep="\t")
    corr = pd.read_csv(a.run / "spearman_profiles.tsv", sep="\t")
    tab["rank_key"] = np.sqrt(tab["mrart_sd_pct"] * tab["ds004332_sd_pct"])
    tab = tab.sort_values("rank_key", ascending=True).reset_index(drop=True)   # largest drawn at the top
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, constrained_layout=True)
    spec = [("sd_pct", "SD of the change from the still scan (%)"),
            ("median_abs_pct", "Median absolute change from the still scan (%)")]
    y = np.arange(len(tab))
    for ax, (s, title) in zip(axes, spec):
        xm, xd = tab[f"mrart_{s}"], tab[f"ds004332_{s}"]
        ax.hlines(y, np.minimum(xm, xd), np.maximum(xm, xd), color="0.75", lw=1.0, zorder=1)
        ax.scatter(xm, y, s=20, color="#257de0", marker="o", zorder=3, label="MR-ART, worst score (n=197)")
        ax.scatter(xd, y, s=20, color="#f47230", marker="s", zorder=3, label="ds004332, nodding, no correction (n=22)")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="x", color="#e7e7e7", lw=0.6, zorder=0)
        c = corr[(corr.statistic == s) & (corr.structures == "all shared")].iloc[0]
        ax.set_title(f"{title}\nSpearman rho = {c.rho:.2f} over {int(c.n_structures)} structures\n"
                     f"(95% CI {c.fisher_lo:.2f} to {c.fisher_hi:.2f})", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("percent (log scale)", fontsize=7.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(tab["label"], fontsize=7.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    a.out.mkdir(parents=True)
    fig.savefig(a.out / "fig_motion_profile_ranked.png", dpi=300)
    fig.savefig(a.out / "fig_motion_profile_ranked.pdf")
    plt.close(fig)
    tab.iloc[::-1].to_csv(a.out / "ranked_structures.tsv", sep="\t", index=False, float_format="%.4f")
    (a.out / "config.json").write_text(json.dumps({"run": str(a.run), "rule": "geometric mean of the two SDs",
                                                   "command": sys.argv}, indent=1))
    print(tab.iloc[::-1][["label", "mrart_sd_pct", "ds004332_sd_pct", "rank_key"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
