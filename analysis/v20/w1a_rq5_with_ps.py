"""W1a (v20, from saved tables only): RQ5 prediction with the ON-Harmony person x scanner (PS) variance.

The pre-specified RQ5 prediction (thp_person_by_scanner.predicted_sd) is sqrt(scanner + residual) of the
ON-Harmony fit; the observed THP SD is sqrt(site + person:site + residual). The prediction therefore leaves out the
PS term that the observed side contains. This script adds it: pred_with_ps = sqrt(scanner + ps + residual), with
the REML point values of onharmony_variance_components.tsv (the file the RQ5 fit read), and applies the same
verdict rule as thp_person_by_scanner.verdict_rows (inside the observed 95% bootstrap interval, or observed
above / below the prediction) against the saved THP interval of thp_rq5_verdict.tsv. Nothing is refitted.

Anchors (the script stops if one fails):
- the no-PS prediction recomputed here equals predicted_sd_pct of thp_rq5_verdict.tsv (|diff| < 1e-9);
- the no-PS verdict recomputed here equals the saved result column;
- pred_with_ps equals pred_with_ps of m6_independence_v1_20261209/onharmony_interaction.tsv (|diff| < 1e-3).
Also reported: the prediction with the PS profile upper bound (from onharmony_interaction.tsv).

    python -I w1a_rq5_with_ps.py --onh-components TSV --onh-interaction TSV --verdict TSV --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def where(pred: float, lo: float, hi: float) -> str:
    """Rule of thp_person_by_scanner.verdict_rows."""
    return "inside" if lo <= pred <= hi else ("observed above prediction" if pred < lo else
                                               "observed below prediction")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    for a in ("--onh-components", "--onh-interaction", "--verdict", "--out"):
        p.add_argument(a, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    comp = pd.read_csv(a.onh_components, sep="\t")
    inter = pd.read_csv(a.onh_interaction, sep="\t")
    ver = pd.read_csv(a.verdict, sep="\t")
    rows = []
    for _, v in ver.iterrows():
        c = comp[(comp["set"] == v.prediction_set) & (comp["structure"] == v.structure)].set_index("component")
        sc, ps, res = (float(c.loc[k, "sd_pct"]) for k in ("scanner", "ps", "residual"))
        pred0 = float(np.hypot(sc, res))
        if abs(pred0 - v.predicted_sd_pct) > 1e-9:
            raise SystemExit(f"anchor: {v.structure} {v.prediction_set} no-PS prediction {pred0} != {v.predicted_sd_pct}")
        if where(pred0, v.ci_lo, v.ci_hi) != v.result:
            raise SystemExit(f"anchor: verdict rule differs for {v.structure} {v.prediction_set}")
        pred1 = float(np.sqrt(sc ** 2 + ps ** 2 + res ** 2))
        i = inter[(inter["set"] == v.prediction_set) & (inter["structure"] == v.structure)].iloc[0]
        if abs(pred1 - i.pred_with_ps) > 1e-3:
            raise SystemExit(f"anchor: {v.structure} {v.prediction_set} with-PS {pred1} != m6 {i.pred_with_ps}")
        pred_hi = float(np.sqrt(sc ** 2 + i.ps_profile_hi ** 2 + res ** 2))
        r_ps, r_hi = where(pred1, v.ci_lo, v.ci_hi), where(pred_hi, v.ci_lo, v.ci_hi)
        rows.append(dict(structure=v.structure, prediction_set=v.prediction_set, role=v.role,
                         onh_scanner_sd=sc, onh_ps_sd=ps, onh_residual_sd=res, onh_ps_profile_hi=i.ps_profile_hi,
                         onh_p_ps=i.p_ps_boundary,
                         pred_without_ps=pred0, pred_with_ps=pred1, pred_with_ps_profile_hi=pred_hi,
                         thp_observed_sd=v.observed_sd_pct, thp_ci_lo=v.ci_lo, thp_ci_hi=v.ci_hi,
                         verdict_without_ps=v.result, verdict_with_ps=r_ps, verdict_with_ps_profile_hi=r_hi,
                         changes_with_ps=r_ps != v.result, changes_with_ps_profile_hi=r_hi != v.result))
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "rq5_prediction_with_ps.tsv", sep="\t", index=False, float_format="%.4f")
    show = ["structure", "prediction_set", "pred_without_ps", "pred_with_ps", "thp_ci_lo", "thp_ci_hi",
            "verdict_without_ps", "verdict_with_ps", "verdict_with_ps_profile_hi"]
    print(out[show].to_string(index=False))
    prov = {"inputs": {k: {"path": str(getattr(a, k)), "sha256": sha(getattr(a, k))}
                       for k in ("onh_components", "onh_interaction", "verdict")},
            "rule": "thp_person_by_scanner.verdict_rows (inside [ci_lo, ci_hi]; pred < lo: observed above)",
            "note": "exploratory reanalysis of saved tables; post hoc relative to the pre-specified RQ5 prediction"}
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
