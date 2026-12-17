"""Compare a v28 run with the earlier RQ4 result tables (aggregates only).
usage: python -I compare_v28.py <run folder>"""
import json
import sys
from pathlib import Path

import pandas as pd

D = Path("C:/Projects/data/projects/brain-mri-segmentation-midl")
run = Path(sys.argv[1])
PAIRS = {"onh_paper_all6": D / "rq4_onharmony_segmenters_v1_20261210/analysis_v1",
         "onh_paper_all6_no_mr750": D / "rq4_onharmony_segmenters_v1_20261210/analysis_v1_no_mr750",
         "srpbs_paper_c5": D / "rq4_srpbs_analysis_c5_20261211",
         "srpbs_paper_c7_noUTO": D / "rq4_srpbs_7seg_v26_20261212/analysis_A_c7_9sites_noUTO",
         "srpbs_paper_c6_10sites": D / "rq4_srpbs_7seg_v26_20261212/analysis_B_c6_10sites"}
NUM = ["shared_fraction", "frac_ci_lo", "frac_ci_hi", "shared_sd", "interaction_sd"]
for new, old in PAIRS.items():
    a = pd.read_csv(old / "shared_fraction.tsv", sep="\t")
    b = pd.read_csv(run / new / "shared_fraction.tsv", sep="\t")
    k = [c for c in ("dataset", "estimator", "tool_set", "structure") if c in a.columns]
    m = a.merge(b, on=k, suffixes=("_old", "_new"))
    diff = max(float((m[f"{c}_old"] - m[f"{c}_new"]).abs().max()) for c in NUM)
    print(f"{new}: rows old {len(a)} new {len(b)} matched {len(m)}; max |diff| {diff:.2e}")
    so, sn = json.loads((old / "summary.json").read_text()), json.loads((run / new / "summary.json").read_text())
    print("   sets old", {s: {kk: v for kk, v in so["sets"][s].items() if kk != "tools"} for s in so["sets"]})
    print("   sets new", {s: {kk: v for kk, v in sn["sets"][s].items() if kk != "tools"} for s in sn["sets"]})
pd.set_option("display.width", 250)
for ext in ("onh_ext_fs", "srpbs_ext_c9_noUTO"):
    t = pd.read_csv(run / ext / "shared_fraction.tsv", sep="\t")
    cols = [c for c in ["dataset", "tool_set", "structure", "n_units", "k_tools"] + NUM + ["error"] if c in t.columns]
    print(f"== {ext}")
    print(t[cols].round(3).to_string(index=False))
    print(json.dumps({s: {kk: v for kk, v in x.items() if kk != "tools"}
                      for s, x in json.loads((run / ext / "summary.json").read_text())["sets"].items()}))
sd = pd.read_csv(run / "srpbs_paper_c5/sd_over_sites_per_tool.tsv", sep="\t", index_col=0)
print("SRPBS c5 SD over sites, hippocampus:", sd["hippocampus"].round(2).to_dict())
