"""Task 2 (v20 judges follow-up): detection power behind the 1.2% threshold (pure arithmetic, no data).

Paper (midl2027/midl27.tex, v0.19): line 166 "MDC equals 2.77 x SD"; line 246 "to detect the 3.33% yearly excess
atrophy in one person within one year, the MDC rule needs an SD of at most 1.2%"; line 332 "close to the 1.2% that
single-person follow-up over one year needs (3.33%/2.77, from Barnes2009)". Barnes et al. 2009 (PMID 18346820,
doi 10.1016/j.neurobiolaging.2008.01.010): AD minus control annualised hippocampal atrophy 3.33% (95% CI 1.73, 4.94).

Model: two scans, each with independent error SD s (in % of volume); the change between them has SD sqrt(2) s.
A change is called real when |change| > MDC = z_(1-alpha/2) sqrt(2) s (alpha = 0.05 two-sided, z = 1.96, so
MDC = 2.77 s, as the paper). For a true change delta the power is
  P(|N(delta, 2 s^2)| > MDC) = Phi((delta - MDC) / (sqrt(2) s)) + Phi((-delta - MDC) / (sqrt(2) s)).
SD needed for power 1 - beta (ignoring the opposite tail): s = delta / (sqrt(2) (z_(1-alpha/2) + z_(1-beta))).

    python -I t2_threshold_power.py --out DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ALPHA = 0.05
DELTA = 3.33
CI = (1.73, 4.94)


def power(delta: float, s: float, alpha: float = ALPHA) -> float:
    z = norm.ppf(1 - alpha / 2)
    sd_d = np.sqrt(2) * s
    mdc = z * sd_d
    return float(norm.cdf((delta - mdc) / sd_d) + norm.cdf((-delta - mdc) / sd_d))


def sd_for(delta: float, pw: float, alpha: float = ALPHA) -> float:
    return float(delta / (np.sqrt(2) * (norm.ppf(1 - alpha / 2) + norm.ppf(pw))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    out = a.out / "t2_threshold_power.tsv"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    k = norm.ppf(1 - ALPHA / 2) * np.sqrt(2)
    rows = [
        dict(quantity="MDC factor z*sqrt(2)", value=k, formula="1.959964*sqrt(2)"),
        dict(quantity="threshold SD, paper rounding (3.33/2.77)", value=DELTA / 2.77, formula="3.33/2.77"),
        dict(quantity="threshold SD, exact factor", value=DELTA / k, formula="3.33/(1.959964*sqrt(2))"),
        dict(quantity="power at SD 1.20 for delta 3.33", value=power(DELTA, 1.20), formula="see docstring"),
        dict(quantity="power at exact threshold SD", value=power(DELTA, DELTA / k), formula="see docstring"),
        dict(quantity="SD for 80% power, delta 3.33", value=sd_for(DELTA, 0.80), formula="3.33/(sqrt2*(1.96+0.8416))"),
        dict(quantity="SD for 90% power, delta 3.33", value=sd_for(DELTA, 0.90), formula="3.33/(sqrt2*(1.96+1.2816))"),
        dict(quantity="threshold SD (50% power) at Barnes CI low 1.73", value=CI[0] / 2.77, formula="1.73/2.77"),
        dict(quantity="threshold SD (50% power) at Barnes CI high 4.94", value=CI[1] / 2.77, formula="4.94/2.77"),
        dict(quantity="SD for 80% power at Barnes CI low 1.73", value=sd_for(CI[0], 0.80), formula="1.73/(sqrt2*2.8016)"),
        dict(quantity="SD for 80% power at Barnes CI high 4.94", value=sd_for(CI[1], 0.80), formula="4.94/(sqrt2*2.8016)"),
    ]
    for lab, s in [("ON-Harmony repeat median", 0.90), ("ON-Harmony without MR750 scanner", 0.82),
                   ("MyConnectome within one voxel size", 0.95), ("Maclaren pooled repeat", 1.05),
                   ("MyConnectome 20 sessions", 1.11), ("SIMON same-session skull-ok", 1.45),
                   ("SIMON scanner skull-ok", 1.79), ("SRPBS scanner", 2.23), ("ON-Harmony scanner", 2.91)]:
        rows.append(dict(quantity=f"power at SD {s:.2f} ({lab}), delta 3.33", value=power(DELTA, s),
                         formula="see docstring; SD treated as the per-scan error of both scans"))
    r = pd.DataFrame(rows)
    r.to_csv(out, sep="\t", index=False, float_format="%.4f")
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
