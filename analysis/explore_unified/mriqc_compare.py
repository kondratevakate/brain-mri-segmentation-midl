"""Compare our IQMs (image_features.py) with MR-ART's shipped MRIQC 0.16.1 JSONs on the same scans.

Agreement is judged by Spearman rank correlation and by the median ratio ours/MRIQC; equality is not expected
(MRIQC uses INU-corrected images, FSL FAST tissue maps and its own air mask). Also: do both rank the three
MR-ART conditions (still, 5 nods, 10 nods) the same way, and track the radiologist score the same way?

usage: python -I mriqc_compare.py --features <image_features.tsv> --mriqc <raw/derivatives/mriqc-0.16.1>
                                  --scores <raw/derivatives/scores.tsv> --out <folder>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAIRS = [("snr_wm", "snr_wm"), ("snrd_wm", "snrd_wm"), ("cnr", "cnr"), ("cjv", "cjv"), ("efc", "efc"),
         ("fber", "fber"), ("wm2max", "wm2max"), ("fwhm_avg_mm", "fwhm_avg"), ("inu_range", "inu_range"),
         ("sd_air", "summary_bg_stdv")]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--mriqc", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    f = pd.read_csv(a.features, sep="\t")
    f = f[f.error.isna() | (f.error == "")]
    q = []
    for k in f.scan_key:
        j = a.mriqc / k.split("_")[0] / "anat" / f"{k}_T1w.json"
        d = json.loads(j.read_text()) if j.exists() else {}
        q.append({"scan_key": k, **{f"mriqc_{m}": d.get(m, np.nan) for _, m in PAIRS}})
    m = f.merge(pd.DataFrame(q), on="scan_key")
    sc = pd.read_csv(a.scores, sep="\t")
    m["score"] = m.scan_key.map(dict(zip(sc.bids_name.str.replace("_T1w", ""), sc.score)))
    m["condition"] = m.scan_key.str.extract(r"acq-(\w+)")[0]
    rows = []
    for ours, theirs in PAIRS:
        x, y = m[ours], m[f"mriqc_{theirs}"]
        ok = x.notna() & y.notna()
        rho = stats.spearmanr(x[ok], y[ok]).correlation if ok.sum() > 5 else np.nan
        rows.append({"ours": ours, "mriqc": theirs, "n": int(ok.sum()), "spearman": rho,
                     "median_ratio_ours_over_mriqc": float(np.median(x[ok] / y[ok])) if ok.any() else np.nan,
                     "rho_ours_vs_score": stats.spearmanr(x[ok], m.score[ok]).correlation,
                     "rho_mriqc_vs_score": stats.spearmanr(y[ok], m.score[ok]).correlation})
    r = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out / "mriqc_agreement.tsv", sep="\t", index=False, float_format="%.3f")
    m.to_csv(a.out / "mriqc_paired.tsv", sep="\t", index=False)
    print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(m.groupby("condition")[[o for o, _ in PAIRS[:5]] + [f"mriqc_{t}" for _, t in PAIRS[:5]]].median().round(3).T)


if __name__ == "__main__":
    main()
