"""Task 1 (v20 judges follow-up): Fig 1 motion bar with and without the 14 failed segmentations.

Fig 1 (midl2027/fig1_budget.png, byte-identical to budget_main_figure_v2_paper_v18_20261209/...paper.png) is drawn
by analysis/budget_main_figure_v2.py from budget_sources_v18_20261209/sources_long.tsv (budget_sources_v2.py).
The motion bar is source "motion", dataset "MR-ART score 3": SD (ddof=1) of the SIGNED change_pct
(100 ln(V_motion / V_still)) over the 197 worst-score scans, failed segmentations included. Skull: SD (ddof=1) of
skull_cap_scale_volume_pct over the same 197 scans (bone_vs_brain_all.tsv).

This script recomputes that quantity from the saved tables only, for every structure drawn in Fig 1 (hippocampus,
amygdala, thalamus, cortex, skull) plus white matter and lateral ventricles (Table 2 columns, not drawn in Fig 1),
with and without the scans flagged as failed. Two flag sets exist: kate_failure in change_long.tsv
(summary_v4_flags14, 14 scans, the set the paper text means) and visibly_broken in bone_vs_brain_all.tsv (13 scans,
an older subset of the 14). Both are applied to the skull; brain structures use the 14-set.

    python -I t1_motion_sd_sensitivity.py --change-long TSV --bone TSV --figure-values TSV --out DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"Hippocampus": "hippocampus", "Amygdala": "amygdala", "Thalamus": "thalamus",
         "Cerebral cortex (DKT sum)": "cortex", "Cerebral white matter": "white_matter",
         "Lateral ventricles": "lateral_ventricles"}
IN_FIG1 = {"hippocampus", "amygdala", "thalamus", "cortex", "skull"}


def summ(x: np.ndarray) -> dict:
    return dict(n=len(x), sd=float(np.std(x, ddof=1)), mean=float(x.mean()), median_abs=float(np.median(np.abs(x))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("change-long", "bone", "figure-values", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true", help="hippocampus only, print, write nothing")
    a = ap.parse_args()
    out = a.out / "t1_fig1_motion_sd_with_without_failed.tsv"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")

    c = pd.read_csv(a.change_long, sep="\t")
    c = c[(c["score"] == 3) & c["structure"].isin(NAMES)]
    flags14 = set(c.loc[c["kate_failure"].astype(bool), "sid"])
    if len(flags14) != 14:
        raise SystemExit(f"expected 14 flagged score-3 scans, found {len(flags14)}")
    b = pd.read_csv(a.bone, sep="\t")
    b = b[b["radiologist_score"] == 3]
    fv = pd.read_csv(a.figure_values, sep="\t")
    drawn = fv[(fv["dataset"] == "mrart") & (fv["source"] == "motion")].set_index("structure")["sd_pct"]

    rows = []
    for name, st in NAMES.items():
        g = c[c["structure"] == name]
        x = g["change_pct"].to_numpy(float)
        y = g.loc[~g["sid"].isin(flags14), "change_pct"].to_numpy(float)
        rows.append(dict(structure=st, in_fig1=st in IN_FIG1, flag_set="kate_failure_14",
                         **{f"{k}_all": v for k, v in summ(x).items()},
                         **{f"{k}_without": v for k, v in summ(y).items()}))
        if a.smoke:
            print(rows[-1])
            return
    xs = b["skull_cap_scale_volume_pct"].to_numpy(float)
    for tag, keep in (("kate_failure_14", ~b["sid"].isin(flags14)),
                      ("visibly_broken_13", ~b["visibly_broken"].astype(bool))):
        y = b.loc[keep, "skull_cap_scale_volume_pct"].to_numpy(float)
        rows.append(dict(structure="skull", in_fig1=True, flag_set=tag,
                         **{f"{k}_all": v for k, v in summ(xs).items()},
                         **{f"{k}_without": v for k, v in summ(y).items()}))
    r = pd.DataFrame(rows)
    r["drawn_fig1"] = r["structure"].map(drawn)
    r["ratio_sd_without_over_all"] = r["sd_without"] / r["sd_all"]
    # anchor: the recomputed SD over all 197 scans must equal the value drawn in Fig 1
    chk = r[r["in_fig1"]]
    bad = chk[(chk["sd_all"] - chk["drawn_fig1"]).abs() > 0.001]
    if len(bad):
        raise SystemExit(f"anchor failed: {bad[['structure', 'sd_all', 'drawn_fig1']]}")
    r.to_csv(out, sep="\t", index=False, float_format="%.4f")
    print(r[["structure", "flag_set", "n_all", "sd_all", "drawn_fig1", "n_without", "sd_without",
             "median_abs_all", "median_abs_without"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
