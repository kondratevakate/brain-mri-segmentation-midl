"""Figures for analyses A and B (reads analysis_v1 tables). usage: python -I figures_ab.py --out <analysis_v1 folder>"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["hippocampus", "amygdala", "thalamus", "caudate", "putamen", "pallidum", "cortex", "white_matter",
         "lateral_ventricles_incl_inf"]
DSS = ["Maclaren", "ON-Harmony", "THP", "SRPBS", "MR-ART", "ds004332", "SIMON", "MyConnectome"]
VCOL = {"siemens": "#1f77b4", "philips": "#d62728", "ge": "#2ca02c"}


def fig_a(o: Path) -> None:
    a = pd.read_csv(o / "A_variance_components.tsv", sep="\t")
    a["scanner/site/session"] = a.scanner_code.fillna(a.site).fillna(a.session)
    a["repeat (robust residual)"] = a.residual_mad
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, col in zip(axs, ["subject", "scanner/site/session", "repeat (robust residual)"]):
        m = a.pivot(index="dataset", columns="structure", values=col).reindex(index=DSS, columns=ORDER)
        im = ax.imshow(np.clip(m.values, 0, 15), cmap="viridis", vmin=0, vmax=15, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="w" if v < 9 else "k")
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([x.replace("lateral_ventricles_incl_inf", "lat. ventricles") for x in ORDER],
                           rotation=50, ha="right", fontsize=8)
        ax.set_yticks(range(len(DSS)))
        ax.set_yticklabels(DSS)
        ax.set_title(f"SD of {col}, % of volume", fontsize=10)
    fig.colorbar(im, ax=axs, shrink=.8, label="SD % (colour clipped at 15)")
    fig.suptitle("A. Variance by factor, FastSurfer 2.5.3 voxel counts (blank = not in the design). SIMON, "
                 "MyConnectome: one person, session SD. ds004332: failed segmentations under motion dominate.",
                 fontsize=9)
    fig.savefig(o / "figures/A_variance_by_factor.png", dpi=110, bbox_inches="tight")


def fig_b(o: Path) -> None:
    c = pd.read_csv(o / "B_simon_interaction_cells.tsv", sep="\t")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, st in zip(axs, ["white_matter", "hippocampus", "lateral_ventricles_incl_inf"]):
        x = c[c.structure == st]
        tools = sorted(x.segmenter.unique())
        for i, t in enumerate(tools):
            for v, col in VCOL.items():
                z = x[(x.segmenter == t) & (x.vendor == v)]
                off = {"siemens": -0.12, "philips": 0.12, "ge": 0}[v]
                ax.scatter(np.full(len(z), i) + off, z.interaction_pct, c=col, s=22, label=v if i == 0 else None)
        ax.axhline(0, c="k", lw=.5)
        ax.set_xticks(range(len(tools)))
        ax.set_xticklabels(tools, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"SIMON {st}: tool x session residual", fontsize=10)
        ax.set_ylabel("residual after tool and session effects, %")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(o / "figures/B_simon_interaction_by_vendor.png", dpi=110)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    fig_a(a.out)
    fig_b(a.out)


if __name__ == "__main__":
    main()
