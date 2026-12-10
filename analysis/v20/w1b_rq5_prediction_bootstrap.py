"""W1b (v20, exploratory, post hoc): uncertainty of the RQ5 prediction from ON-Harmony.

The pre-specified RQ5 test treats the prediction sqrt(scanner + residual) of the ON-Harmony REML fit as fixed. Here
the prediction is bootstrapped, with and without the person x scanner (PS) term, by refitting
budget_covariance.fit_vc (person + scanner + person:scanner + residual, the fit behind
onharmony_variance_components.tsv) on resampled ON-Harmony data:
  people   : 20 people drawn with replacement (relabelled, as budget_covariance.variance_components);
  scanners : the set's scanners (8, or 7 without the GE MR750) drawn with replacement, duplicates relabelled as
             distinct scanners (person x scanner cells follow);
  both     : people and scanners drawn independently in the same replicate (two-way; tends to be conservative).
Percentile 95 % intervals. The observed THP SD and its 95 % interval are read from the saved thp_rq5_verdict.tsv;
no THP volume is read. Verdicts:
  verdict_point     : the pre-specified rule on the point prediction (thp_person_by_scanner.verdict_rows);
  intervals_overlap : the prediction interval and the observed interval overlap; an "outside" point verdict whose
                      intervals overlap is reported as "not separable" (flagged as a change);
Anchor: the full-data fit must reproduce the point predictions of thp_rq5_verdict.tsv (|diff| < 1e-3, optimiser tolerance).

    python -I w1b_rq5_prediction_bootstrap.py --volumes TSV --verdict TSV --n-boot INT --seed INT --workers INT
        --schemes people scanners both --out DIR
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import budget_covariance as bc  # noqa: E402

SETS = {"all 8 scanners": None, "without GE MR750": bc.GE_MR750}
_DATA: dict = {}


def _init(volumes: str) -> None:
    d = bc.load_contrast_volumes(Path(volumes))
    _DATA["sets"] = {k: (d if drop is None else d[d["group"] != drop]).reset_index(drop=True)
                     for k, drop in SETS.items()}


def resample(data: pd.DataFrame, scheme: str, rng: np.random.Generator) -> pd.DataFrame:
    out = data
    if scheme in ("scanners", "both"):
        sc = out["group"].unique()
        pick = rng.choice(sc, len(sc), replace=True)
        out = pd.concat([out[out["group"] == g].assign(group=f"s{k}") for k, g in enumerate(pick)],
                        ignore_index=True)
    if scheme in ("people", "both"):
        pe = out["person"].unique()
        pick = rng.choice(pe, len(pe), replace=True)
        out = pd.concat([out[out["person"] == p].assign(person=f"b{k}") for k, p in enumerate(pick)],
                        ignore_index=True)
    return out


def predictions(data: pd.DataFrame) -> list[tuple]:
    rows = []
    for s in bc.STRUCTURES:
        comp, _ = bc.fit_vc(data, s, True)
        sc, ps, e = (max(comp[k], 0.0) for k in ("scanner", "ps", "residual"))
        rows.append((s, float(np.sqrt(sc + e)), float(np.sqrt(sc + ps + e)), float(np.sqrt(sc)), float(np.sqrt(ps)),
                     float(np.sqrt(e))))
    return rows


def one_rep(args) -> list[dict]:
    scheme, rep, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    out = []
    for set_name, data in _DATA["sets"].items():
        bd = resample(data, scheme, rng)
        for s, p0, p1, sc, ps, e in predictions(bd):
            out.append(dict(scheme=scheme, rep=rep, set=set_name, structure=s, pred_without_ps=p0, pred_with_ps=p1,
                            scanner_sd=sc, ps_sd=ps, residual_sd=e))
    return out


def where(pred: float, lo: float, hi: float) -> str:
    return "inside" if lo <= pred <= hi else ("observed above prediction" if pred < lo else
                                               "observed below prediction")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--volumes", required=True)
    p.add_argument("--verdict", required=True, type=Path)
    p.add_argument("--n-boot", required=True, type=int)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--workers", required=True, type=int)
    p.add_argument("--schemes", required=True, nargs="+", choices=["people", "scanners", "both"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    ver = pd.read_csv(a.verdict, sep="\t")

    _init(a.volumes)
    point = []
    for set_name, data in _DATA["sets"].items():
        for s, p0, p1, sc, ps, e in predictions(data):
            v = ver[(ver.structure == s) & (ver.prediction_set == set_name)].iloc[0]
            if abs(p0 - v.predicted_sd_pct) > 1e-3:  # REML optimiser tolerance; max diff printed
                raise SystemExit(f"anchor: {s} {set_name} point prediction {p0} != saved {v.predicted_sd_pct}")
            point.append(dict(set=set_name, structure=s, pred_without_ps=p0, pred_with_ps=p1,
                              anchor_diff=p0 - v.predicted_sd_pct))
    point = pd.DataFrame(point)
    print(f"anchor ok: max |diff| to thp_rq5_verdict.tsv {point.anchor_diff.abs().max():.2e}", flush=True)
    point.to_csv(a.out / "point_predictions.tsv", sep="	", index=False, float_format="%.6f")

    root = np.random.SeedSequence(a.seed)
    jobs = []
    for scheme, ss in zip(a.schemes, root.spawn(len(a.schemes))):
        jobs += [(scheme, r, child) for r, child in enumerate(ss.spawn(a.n_boot))]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.volumes,)) as ex:
        for i, res in enumerate(ex.map(one_rep, jobs, chunksize=8), 1):
            rows += res
            if i % 200 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} replicates, {el / 60:.1f} min, ETA {el / i * (len(jobs) - i) / 60:.1f} min",
                      flush=True)
    draws = pd.DataFrame(rows)
    draws.to_csv(a.out / "bootstrap_draws.tsv", sep="\t", index=False, float_format="%.5f")

    summ = []
    for (scheme, set_name, s), g in draws.groupby(["scheme", "set", "structure"]):
        v = ver[(ver.structure == s) & (ver.prediction_set == set_name)].iloc[0]
        pt = point[(point.set == set_name) & (point.structure == s)].iloc[0]
        for kind in ("without_ps", "with_ps"):
            x = g[f"pred_{kind}"].to_numpy()
            lo, hi = np.percentile(x, [2.5, 97.5])
            pv = where(float(pt[f"pred_{kind}"]), v.ci_lo, v.ci_hi)
            overlap = (lo <= v.ci_hi) and (hi >= v.ci_lo)
            with_int = pv if pv == "inside" else ("not separable" if overlap else pv)
            summ.append(dict(scheme=scheme, prediction_set=set_name, structure=s, prediction=kind,
                             pred_point=float(pt[f"pred_{kind}"]), pred_lo=lo, pred_hi=hi, n_boot=len(x),
                             thp_observed=v.observed_sd_pct, thp_ci_lo=v.ci_lo, thp_ci_hi=v.ci_hi,
                             observed_inside_pred_interval=bool(lo <= v.observed_sd_pct <= hi),
                             verdict_point=pv, intervals_overlap=bool(overlap), verdict_with_interval=with_int,
                             verdict_changes=with_int != pv))
    summ = pd.DataFrame(summ)
    summ.to_csv(a.out / "prediction_intervals.tsv", sep="\t", index=False, float_format="%.4f")
    show = ["scheme", "prediction_set", "structure", "prediction", "pred_point", "pred_lo", "pred_hi", "thp_ci_lo",
            "thp_ci_hi", "verdict_point", "verdict_with_interval"]
    print(summ[show].to_string(index=False))
    (a.out / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))


if __name__ == "__main__":
    main()
