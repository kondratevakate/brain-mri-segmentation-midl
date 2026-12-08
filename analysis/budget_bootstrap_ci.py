"""Person-level bootstrap 95% intervals for the total bars of the budget main figure (exploratory, QC stage).

Kate's decision 2026-12-08: intervals on the total bars, person-level bootstrap, run locally; first ONE column is
checked by eye before all columns are computed. This script therefore computes one structure per call.

The bar totals of the figure are partly copied from Table tab:budget. Where the table's per-scan inputs are not
identified, the bootstrap is run on a re-derived estimate from the per-scan tables below, and both numbers are
written next to each other (drawn_pct, rederived_pct) so a mismatch is visible, never hidden.

Units resampled with replacement (a person drawn twice enters as two independent people):
- Scanner offset (ON-Harmony 20 people, SRPBS 9 people): as contrast_offset_multi.py cmd_test, which produced
  Table tab:budget (anchor reproduced to 0.01): identical images under several names are removed, y = 100 (ln V
  minus the person's mean ln V), offset = SD (ddof=1) over scanners/sites with >= 2 scans of the mean y.
- ON-Harmony total = sqrt(repeat^2 + scanner^2); repeat = pooled within-cell SD of 100 ln(volume), cells =
  person x scanner with >= 2 scans. The drawn repeat (0.90% for the hippocampus) is the table's median over 9 sets,
  which is not re-derived here, so the ON-Harmony re-derived total differs slightly from the drawn one.
- MR-ART (125 people, score 3): SD (ddof=1) of change_pct over all score-3 scans of the drawn people.
- M4Raw (30 people): pooled within-person SD of 100 ln(volume) over the 3 single repetitions.
- SIMON and MyConnectome: one person, so a person-level interval does not exist; not computed.

Resampling level (--level, required):
- people: people drawn with replacement, scanners/sites held fixed (the first run, 2026-12-08).
- people_scanners (Kate, 2026-12-08, "people and scanners"): for ON-Harmony and SRPBS the scanners/sites (the
  `group` column) AND the people are drawn with replacement, independently, and the replicate keeps every scan of
  every (drawn person, drawn scanner) pair. The design is crossed (every person visits every scanner), so this is
  the two-way (pigeonhole) bootstrap of a crossed random-effects design, not a nested one; a scanner drawn twice
  becomes two distinct scanners and a person drawn twice two distinct people, exactly as resample() does for people.
  Why: with people-only resampling the 8 ON-Harmony scanners and 8-9 SRPBS sites are held fixed, so the interval
  ignores the uncertainty of an SD estimated from 8-9 scanners and is too narrow (thalamus SRPBS 4.72-5.09). The
  two-way bootstrap is known to be somewhat conservative (it counts the residual variation twice); that is the
  direction we accept for an error budget. A replicate with fewer than 2 scanners holding >= 2 scans has no scanner
  SD and is non-finite; non-finite replicates are counted (n_nonfinite) and the run fails if fewer than 95% are
  finite. MR-ART and M4Raw have one scanner each and stay people-only at this level (their rows are a new Monte
  Carlo draw of the same people-only method, not a copy of the first run).

    python -I budget_bootstrap_ci.py --structure hippocampus --level people_scanners --n-boot 2000 --seed 20261208
        --out DIR --onharmony TSV --srpbs TSV --mrart TSV --m4raw DIR --figure-values TSV
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contrast_offset_multi import PREDICTORS, STRUCTS  # noqa: E402

MRART_NAME = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus",
              "cortex": "Cerebral cortex (DKT sum)"}


def dedup_images(s: pd.DataFrame) -> pd.DataFrame:
    """Remove images assigned to several people and repeated copies inside a person (contrast_offset_multi.py)."""
    sig = s[PREDICTORS + [f"{n}_ml" for n in STRUCTS]].round(5).astype(str).agg("|".join, axis=1)
    shared = s["person"].groupby(sig).transform("nunique") > 1
    s, sig = s[~shared], sig[~shared]
    return s[~sig.duplicated()].rename(columns={f"{n}_ml": n for n in STRUCTS}).reset_index(drop=True)


def scanner_sd(d: pd.DataFrame, st: str) -> float:
    """SD over groups with >= 2 scans of the group mean of 100 (ln V minus the person's mean ln V)."""
    ln = np.log(d[st].astype(float))
    y = 100.0 * (ln - ln.groupby(d["person"]).transform("mean"))
    big = d.groupby("group").size() >= 2
    return float(y.groupby(d["group"]).mean()[big].std(ddof=1))


def onh_total(d: pd.DataFrame, st: str) -> tuple[float, float, float]:
    """(total, repeat, scanner) for ON-Harmony rows with columns person, group, <st>."""
    y = 100.0 * np.log(d[st].to_numpy(float))
    cell = d["person"].astype(str) + "|" + d["group"].astype(str)
    s = pd.Series(y, index=d.index)
    dev = s - s.groupby(cell).transform("mean")
    size = s.groupby(cell).transform("size")
    keep = size >= 2
    n_cells = cell[keep].nunique()
    rep = float(np.sqrt((dev[keep] ** 2).sum() / (keep.sum() - n_cells)))
    scan = scanner_sd(d, st)
    return float(np.hypot(rep, scan)), rep, scan


def srpbs_total(d: pd.DataFrame, st: str) -> float:
    return scanner_sd(d, st)


def mrart_total(d: pd.DataFrame) -> float:
    return float(np.std(d["change_pct"].to_numpy(float), ddof=1))


def m4raw_total(d: pd.DataFrame) -> float:
    dev = d["y"] - d.groupby("person")["y"].transform("mean")
    return float(np.sqrt((dev ** 2).sum() / (len(d) - d["person"].nunique())))


def m4raw_long(out_ss: Path, st: str) -> pd.DataFrame:
    rows = []
    name = "cerebral cortex" if st == "cortex" else st
    for f in sorted(out_ss.glob("m4raw*_rep[123]_vol.csv")):
        person = f.name.split("_")[0]
        r = pd.read_csv(f).iloc[0]
        r.index = [str(c).lower().strip() for c in r.index]
        rows.append(dict(person=person, y=100.0 * np.log(float(r[f"left {name}"]) + float(r[f"right {name}"]))))
    d = pd.DataFrame(rows)
    if d.empty or not (d.groupby("person").size() == 3).all():
        raise SystemExit(f"{out_ss}: every person needs exactly 3 single repetitions")
    return d


def resample(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Draw people with replacement; a person drawn k times becomes k distinct people."""
    people = d["person"].unique()
    pick = rng.choice(people, size=len(people), replace=True)
    parts = []
    for i, p in enumerate(pick):
        g = d[d["person"] == p].copy()
        g["person"] = f"{p}#{i}"
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def resample_people_scanners(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Draw scanners (`group`) and people with replacement, independently; keep every scan of each drawn
    (person, scanner) pair. A unit drawn k times becomes k distinct units (renamed '<name>#<draw index>')."""
    cells = d.groupby(["person", "group"], sort=False).indices
    people, groups = d["person"].unique(), d["group"].unique()
    ppick = rng.choice(people, size=len(people), replace=True)
    gpick = rng.choice(groups, size=len(groups), replace=True)
    idx, pname, gname = [], [], []
    for i, p in enumerate(ppick):
        for j, g in enumerate(gpick):
            ix = cells.get((p, g))
            if ix is None:
                continue
            idx.append(ix)
            pname += [f"{p}#{i}"] * len(ix)
            gname += [f"{g}#{j}"] * len(ix)
    if not idx:
        return d.iloc[:0].copy()
    out = d.iloc[np.concatenate(idx)].copy()
    out["person"], out["group"] = pname, gname
    return out.reset_index(drop=True)


def boot(d: pd.DataFrame, fn, n_boot: int, rng: np.random.Generator,
         draw=resample) -> tuple[float, float, float, int]:
    """(estimate, 2.5th, 97.5th percentile, number of non-finite replicates)."""
    est = fn(d)
    with np.errstate(all="ignore"):
        reps = np.array([fn(draw(d, rng)) for _ in range(n_boot)], dtype=float)
    ok = np.isfinite(reps)
    if ok.sum() < 0.95 * n_boot:
        raise SystemExit(f"bootstrap: only {ok.sum()} of {n_boot} replicates finite")
    lo, hi = np.percentile(reps[ok], [2.5, 97.5])
    return est, float(lo), float(hi), int((~ok).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structure", required=True, choices=list(MRART_NAME))
    ap.add_argument("--level", required=True, choices=["people", "people_scanners"])
    ap.add_argument("--n-boot", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    for k in ("out", "onharmony", "srpbs", "mrart", "m4raw", "figure-values"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    st = a.structure
    rng = np.random.default_rng(a.seed)

    fv = pd.read_csv(a.figure_values, sep="\t")
    fv = fv[(fv["structure"] == st) & fv["source"].isin(["repeat", "scanner", "protocol", "motion"])]
    drawn = fv.groupby("dataset")["sd_pct"].apply(lambda x: float(np.sqrt((x ** 2).sum()))).to_dict()

    onh = dedup_images(pd.read_csv(a.onharmony, sep="	"))
    srp = dedup_images(pd.read_csv(a.srpbs, sep="	"))
    mr = pd.read_csv(a.mrart, sep="\t")
    mr = mr[(mr["score"] == 3) & (mr["structure"] == MRART_NAME[st])].rename(columns={"sub": "person"})
    m4 = m4raw_long(a.m4raw, st)

    two = resample_people_scanners if a.level == "people_scanners" else resample
    jobs = [("onh", "ON-Harmony", onh, lambda d: onh_total(d, st)[0], two, a.level),
            ("srpbs", "SRPBS", srp, lambda d: srpbs_total(d, st), two, a.level),
            ("mrart", "MR-ART", mr, mrart_total, resample, "people"),
            ("m4raw", "M4Raw", m4, m4raw_total, resample, "people")]
    rows = []
    for key, name, d, fn, draw, level in jobs:
        est, lo, hi, bad = boot(d, fn, a.n_boot, rng, draw)
        n_groups = d["group"].nunique() if "group" in d else 1
        rows.append(dict(dataset=key, name=name, structure=st, level=level, n_people=d["person"].nunique(),
                         n_scanners=n_groups, n_rows=len(d), drawn_pct=drawn.get(key, np.nan),
                         rederived_pct=est, ci_lo=lo, ci_hi=hi, n_nonfinite=bad, note="", n_boot=a.n_boot))
        print(f"{name:11s} [{level}] drawn {drawn.get(key, np.nan):5.2f}  re-derived {est:5.2f}  "
              f"95% {lo:5.2f}-{hi:5.2f}  non-finite {bad}", flush=True)
    _, rep, scan = onh_total(onh, st)
    rows[0]["note"] = f"re-derived parts: repeat {rep:.2f}, scanner {scan:.2f}"
    for key in ("simon", "myc"):
        rows.append(dict(dataset=key, name=key, structure=st, drawn_pct=drawn.get(key, np.nan),
                         note="one person: no person-level interval"))
    pd.DataFrame(rows).to_csv(a.out / f"bootstrap_ci_{st}.tsv", sep="\t", index=False, float_format="%.4f")
    (a.out / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))


if __name__ == "__main__":
    main()
