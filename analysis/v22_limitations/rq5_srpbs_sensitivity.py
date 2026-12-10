"""RQ5 sensitivity analysis (b) of PREREGISTRATION_extension.md section 7.1: SRPBS site variance as device term.

Preregistration 7.1 (written 2026-12-08, before any THP volume was read): "(b) the SRPBS spread of site means as
device term with the ON-Harmony residual as repeatability", with the 2026-12-09 note that the paper value is the SD of
site means of 100 ln offsets on 95 scans (Table 2, 2.23 % for the hippocampus).

    prediction_srpbs = sqrt(SRPBS SD of site means^2 + ON-Harmony residual SD^2)   (residual of the set --onh-set)

It is compared, with the rule of thp_person_by_scanner.verdict_rows, against the observed THP SD and its 95 % percentile
bootstrap interval saved by the primary RQ5 fit (thp_rq5_verdict.tsv: 2000 replicates over the 5 people, seed
20261209). The observed side is not refitted: it is the same quantity and interval as the primary test. Only saved
aggregate tables are read (SRPBS: the per-structure site-mean SD column of contrast_results.tsv; no SRPBS row level data).

Anchors (the script stops if one fails): the SRPBS SDs equal Table 2 (--table2-srpbs, 2 decimals); the SRPBS SD is the
same on every predictor row of contrast_results.tsv; the primary prediction recomputed here equals the saved one.

    python -I rq5_srpbs_sensitivity.py --srpbs-results TSV --onh-components TSV --verdict TSV --onh-set "all 8 scanners"
        --table2-srpbs 2.23,3.76,4.85,3.45,2.60,6.16 --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

STRUCTURES = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]


def where(pred: float, lo: float, hi: float) -> str:
    """Rule of thp_person_by_scanner.verdict_rows."""
    return "inside" if lo <= pred <= hi else ("observed above prediction" if pred < lo else
                                               "observed below prediction")


def srpbs_site_sd(results: pd.DataFrame) -> dict:
    out = {}
    for s in STRUCTURES:
        v = results.loc[results["structure"] == s, "offset_sd_raw"].astype(float)
        if v.empty:
            raise SystemExit(f"SRPBS results: no rows for {s}")
        if v.max() - v.min() > 1e-9:
            raise SystemExit(f"SRPBS results: offset_sd_raw differs between predictor rows for {s}")
        out[s] = float(v.iloc[0])
    return out


def predictions(srpbs: dict, comp: pd.DataFrame, onh_set: str) -> dict:
    out = {}
    for s in STRUCTURES:
        c = comp[(comp["set"] == onh_set) & (comp["structure"] == s)].set_index("component")["sd_pct"]
        out[s] = dict(srpbs_site_sd=srpbs[s], onh_residual_sd=float(c.loc["residual"]),
                      onh_scanner_sd=float(c.loc["scanner"]),
                      pred_srpbs=float(np.hypot(srpbs[s], c.loc["residual"])),
                      pred_primary=float(np.hypot(c.loc["scanner"], c.loc["residual"])))
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--srpbs-results", "--onh-components", "--verdict", "--out"):
        p.add_argument(a, required=True, type=Path)
    p.add_argument("--onh-set", required=True)
    p.add_argument("--table2-srpbs", required=True, help="six Table 2 SRPBS values, comma separated, in STRUCTURES order")
    a = p.parse_args()
    t2 = [float(x) for x in a.table2_srpbs.split(",")]
    if len(t2) != len(STRUCTURES):
        raise SystemExit("--table2-srpbs needs six values")
    a.out.mkdir(parents=True, exist_ok=False)
    srpbs = srpbs_site_sd(pd.read_csv(a.srpbs_results, sep="\t"))
    for s, v in zip(STRUCTURES, t2):
        if round(srpbs[s], 2) != v:
            raise SystemExit(f"anchor: SRPBS {s} {srpbs[s]:.4f} != Table 2 {v}")
    pred = predictions(srpbs, pd.read_csv(a.onh_components, sep="\t"), a.onh_set)
    ver = pd.read_csv(a.verdict, sep="\t")
    ver = ver[ver["prediction_set"] == a.onh_set].set_index("structure")
    rows = []
    for s in STRUCTURES:
        v, q = ver.loc[s], pred[s]
        if abs(q["pred_primary"] - v.predicted_sd_pct) > 1e-9:
            raise SystemExit(f"anchor: primary prediction {s} {q['pred_primary']} != {v.predicted_sd_pct}")
        rows.append(dict(structure=s, **q, thp_observed_sd=v.observed_sd_pct, thp_ci_lo=v.ci_lo, thp_ci_hi=v.ci_hi,
                         verdict_primary=v.result, verdict_srpbs=where(q["pred_srpbs"], v.ci_lo, v.ci_hi)))
    out = pd.DataFrame(rows)
    out["changes"] = out["verdict_srpbs"] != out["verdict_primary"]
    out.to_csv(a.out / "rq5_srpbs_sensitivity.tsv", sep="\t", index=False, float_format="%.4f")
    print(out[["structure", "pred_primary", "pred_srpbs", "thp_observed_sd", "thp_ci_lo", "thp_ci_hi",
               "verdict_primary", "verdict_srpbs"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    prov = {"inputs": {k: {"path": str(getattr(a, k)), "sha256": sha(getattr(a, k))}
                       for k in ("srpbs_results", "onh_components", "verdict")},
            "onh_set": a.onh_set, "table2_srpbs": t2,
            "label": "pre-specified sensitivity analysis (b), preregistration section 7.1; run after the primary test"}
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
