"""Task 3 (v20 judges follow-up): bootstrap 95% intervals for every SD of scanner means in Table 2.

Point estimates use exactly the code paths of Table 2 (anchor: budget_worst_scanner_v1_20261208/worst_scanner.tsv):
- ON-Harmony (20 people, 8 scanners) and SRPBS (9 people, 11 sites): budget_bootstrap_ci.dedup_images + scanner_sd.
  y = 100 (ln V - mean ln V of the person over ALL that person's scans), group mean of y over scans, SD (ddof=1)
  over groups with >= 2 scans. The person mean is therefore SCAN-weighted: a person-scanner cell with 6 repeats
  counts 6 times. "cell" variant (judges' 1.00): person mean over person-scanner cell means (each cell once).
- ON-Harmony without the MR750: the same on the rows with group != NOT3GEM (person means re-computed without it).
- SIMON (one person, 8 scanner models with >= 2 scans in the skull-ok set of bone_affine_v1, 54 scans):
  budget_sources_v2.sd_of_means: SD (ddof=1) over models of the model mean of 100 ln V.

Resampling (2000 replicates, seed fixed, percentile intervals):
- level "people" (primary, as the judges' ON-Harmony 2.63-3.23): people drawn with replacement, scanners fixed
  (budget_bootstrap_ci.resample). Unit = person because the scans of one person share the person's anatomy and
  segmentation response; scans are not independent, people are. Scanners are the target of the SD and held fixed,
  so this interval covers the uncertainty from who was scanned, not from which scanners were sampled.
- level "people_scanners" (sensitivity, Kate's 2026-12-08 choice for the Fig 1 total bars): people and scanners
  drawn independently (budget_bootstrap_ci.resample_people_scanners), two-way crossed bootstrap; wider.
- SIMON has one person, so there are no people to resample. "people" level -> sessions drawn with replacement
  within each scanner model (stratified; models fixed). Unit = session because same-session repeats share
  positioning. "people_scanners" level -> models drawn with replacement, then sessions within each drawn model.

SRPBS is DUA data: only aggregate SDs are computed and written; no row is printed.

    python -I t3_scanner_sd_bootstrap.py --analysis DIR --simon TSV --onharmony TSV --srpbs TSV --anchor TSV
        --n-boot 2000 --seed 20261210 --out DIR [--smoke]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
MR750 = "NOT3GEM"


def cell_sd(d: pd.DataFrame, st: str) -> float:
    """Judges' variant (scratchpad/v19/ref/onh.py cell_sd): cell = person x scanner mean of 100 ln V; person mean
    over that person's cells (each cell once); scanner mean over its cells (each person once); SD (ddof=1) over
    scanners with >= 2 scans."""
    y = 100.0 * np.log(d[st].astype(float))
    c = y.groupby([d["person"], d["group"]]).mean().rename("y").reset_index()
    c["y"] -= c.groupby("person")["y"].transform("mean")
    big = d.groupby("group").size() >= 2
    return float(c.groupby("group")["y"].mean()[big].std(ddof=1))


def simon_resample(d: pd.DataFrame, rng, two_way: bool) -> pd.DataFrame:
    models = d["scanner"].unique()
    pick = rng.choice(models, size=len(models), replace=True) if two_way else models
    parts = []
    for j, m in enumerate(pick):
        g = d[d["scanner"] == m]
        ses = g["session"].unique()
        sp = rng.choice(ses, size=len(ses), replace=True)
        for i, s in enumerate(sp):
            q = g[g["session"] == s].copy()
            q["scanner"] = f"{m}#{j}"
            parts.append(q)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("analysis", "simon", "onharmony", "srpbs", "anchor", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--n-boot", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.analysis))
    from budget_bootstrap_ci import dedup_images, scanner_sd, resample, resample_people_scanners  # noqa: E402
    from budget_sources_v2 import sd_of_means  # noqa: E402

    out = a.out / ("t3_smoke.tsv" if a.smoke else "t3_scanner_sd_bootstrap.tsv")
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")

    sk = pd.read_csv(a.simon, sep="\t")
    sk = sk[sk["ok"].astype(bool) & ~sk["unstable"].astype(bool)].copy()
    onh = dedup_images(pd.read_csv(a.onharmony, sep="\t"))
    srp = dedup_images(pd.read_csv(a.srpbs, sep="\t"))
    structs = ["hippocampus"] if a.smoke else STRUCTS

    def no750(d):
        return d[~d["group"].astype(str).str.startswith(MR750)]

    rows_def = {
        ("SIMON, 8 scanner models", "scan"): (sk, lambda d, st: sd_of_means(d, "scanner", f"{st}_ml")[0]),
        ("SRPBS, 11 sites", "scan"): (srp, scanner_sd),
        ("SRPBS, 11 sites", "cell"): (srp, cell_sd),
        ("ON-Harmony, 8 scanners", "scan"): (onh, scanner_sd),
        ("ON-Harmony, 8 scanners", "cell"): (onh, cell_sd),
        ("ON-Harmony, without the MR750", "scan"): (onh, lambda d, st: scanner_sd(no750(d), st)),
        ("ON-Harmony, without the MR750", "cell"): (onh, lambda d, st: cell_sd(no750(d), st)),
    }
    anchor = pd.read_csv(a.anchor, sep="\t").set_index(["dataset", "structure"])["sd_all"]
    amap = {"SIMON, 8 scanner models": "SIMON", "SRPBS, 11 sites": "SRPBS", "ON-Harmony, 8 scanners": "ON-Harmony"}
    table2_no750 = {"hippocampus": 0.82, "amygdala": 0.97, "thalamus": 1.01, "cortex": 1.46, "white_matter": 1.13,
                    "lateral_ventricles": 1.65}  # Table 2 printed values (midl27.tex line 229)

    rng = np.random.default_rng(a.seed)
    out_rows = []
    for level in ("people", "people_scanners"):
        two = level == "people_scanners"
        reps = {k: [] for k in rows_def}
        draws = {"sk": [], "srp": [], "onh": []}
        for b in range(a.n_boot):
            draws["sk"].append(simon_resample(sk, rng, two))
            draws["srp"].append((resample_people_scanners if two else resample)(srp, rng))
            draws["onh"].append((resample_people_scanners if two else resample)(onh, rng))
        for (name, defn), (d, fn) in rows_def.items():
            key = "sk" if d is sk else ("srp" if d is srp else "onh")
            for st in structs:
                est = fn(d, st)
                with np.errstate(all="ignore"):
                    r = np.array([fn(x, st) for x in draws[key]], float)
                ok = np.isfinite(r)
                lo, hi = np.percentile(r[ok], [2.5, 97.5])
                anc = anchor.get((amap.get(name, ""), st), np.nan) if defn == "scan" else np.nan
                if name.endswith("MR750") and defn == "scan":
                    anc = table2_no750[st]
                if defn == "scan" and np.isfinite(anc) and abs(est - anc) > 0.006:
                    raise SystemExit(f"anchor failed {name} {st}: {est:.4f} vs {anc}")
                out_rows.append(dict(row=name, person_mean=defn, structure=st, level=level, estimate=est,
                                     ci_lo=lo, ci_hi=hi, n_finite=int(ok.sum()), n_boot=a.n_boot, seed=a.seed,
                                     anchor_table2=anc, n_people=d["person"].nunique() if "person" in d else 1,
                                     n_scans=len(no750(d)) if name.endswith("MR750") else len(d)))
                print(f"{level:15s} {name:32s} {defn:4s} {st:18s} {est:5.2f} [{lo:5.2f}, {hi:5.2f}]", flush=True)
        if a.smoke:
            break
    pd.DataFrame(out_rows).to_csv(out, sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
