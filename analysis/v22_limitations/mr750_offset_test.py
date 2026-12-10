"""Post hoc test of the GE MR750 hypothesis for the ON-Harmony hippocampus (Limitations item 1, Discussion).

The hypothesis was formed after seeing the data (the MR750 hippocampal volumes are about 7.5 % below each person's
mean), so every number here is post hoc and descriptive; the p values are not confirmatory.

Per scanner k (every one of the 8, so the MR750 can be read against the others as a placebo distribution):
  - offset_k,i = mean over person i's scans on k of 100 ln V minus the mean of person i's cell means on the other
    scanners (cell = person x scanner); paired over the people scanned on k: mean, t 95 % CI, one-sample t p,
    exact sign-flip p (all 2^n sign patterns);
  - leave-one-scanner-out: SD of scanner means (Table 2 definition: y = 100 (ln V - mean of ln V over the person's
    scans), mean per scanner, SD ddof 1 over scanners) with all 8 scanners minus the same SD without scanner k
    (person means recomputed without k).
Anchors (the script stops if one fails): the Table 2 SD of scanner means with all 8 scanners and without the MR750
(--table2-all, --table2-no-mr750, hippocampus, 2 decimals) and the mean MR750 y of the paper (--paper-mr750-mean, 1 decimal).

    python -I mr750_offset_test.py --volumes contrast_volumes.tsv --mr750-group NOT3GEM --structure hippocampus
        --table2-all 2.91 --table2-no-mr750 0.82 --paper-mr750-mean -7.5 --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

STRUCTURES = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]


def centred(d: pd.DataFrame, s: str) -> pd.Series:
    ln = 100 * np.log(d[f"{s}_ml"].astype(float))
    return ln - ln.groupby(d["person"]).transform("mean")


def sd_scanner_means(d: pd.DataFrame, s: str) -> float:
    return float(centred(d, s).groupby(d["group"]).mean().std(ddof=1))


def offsets(d: pd.DataFrame, s: str, k: str) -> pd.Series:
    """Per person scanned on k: cell mean on k minus mean of the person's cell means on the other scanners."""
    cell = (100 * np.log(d[f"{s}_ml"].astype(float))).groupby([d["person"], d["group"]]).mean().unstack()
    on = cell[k].dropna()
    rest = cell.drop(columns=k).loc[on.index].mean(axis=1)
    return on - rest


def sign_flip_p(x: np.ndarray) -> float:
    obs = abs(x.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(x))))
    return float(np.mean(np.abs((flips * x).mean(axis=1)) >= obs - 1e-12))


def scanner_rows(d: pd.DataFrame, s: str) -> pd.DataFrame:
    sd_all = sd_scanner_means(d, s)
    rows = []
    for k in sorted(d["group"].unique()):
        x = offsets(d, s, k).to_numpy()
        t = stats.ttest_1samp(x, 0.0)
        ci = t.confidence_interval(0.95)
        rows.append(dict(structure=s, scanner=k, n_people=len(x), mean_offset_pct=x.mean(), ci_lo=ci.low,
                         ci_hi=ci.high, t_p=t.pvalue, sign_flip_p=sign_flip_p(x),
                         sd_all=sd_all, sd_without=sd_scanner_means(d[d["group"] != k], s),
                         mean_y_on_scanner=float(centred(d, s)[d["group"] == k].mean())))
    r = pd.DataFrame(rows)
    r["sd_drop"] = r["sd_all"] - r["sd_without"]
    r["rank_abs_offset"] = r["mean_offset_pct"].abs().rank(ascending=False).astype(int)
    r["rank_sd_drop"] = r["sd_drop"].rank(ascending=False).astype(int)
    return r


def plot(d: pd.DataFrame, s: str, r: pd.DataFrame, mr750: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, k in enumerate(r["scanner"]):
        x = offsets(d, s, k).to_numpy()
        col = "#d62728" if k == mr750 else "#1f77b4"
        a1.scatter(np.full(len(x), j) + np.linspace(-0.15, 0.15, len(x)), x, s=16, color=col)
        a1.plot([j - 0.3, j + 0.3], [x.mean()] * 2, color="k")
    a1.axhline(0, color="0.6", lw=0.8)
    a1.set_xticks(range(len(r)), r["scanner"], rotation=45, fontsize=8)
    a1.set_ylabel("person's volume on scanner minus\nmean over the person's other scanners (%)")
    a1.set_title(f"{s}: per-person offset of each scanner (red = GE MR750)", fontsize=9)
    a2.bar(range(len(r)), r["sd_drop"], color=["#d62728" if k == mr750 else "#1f77b4" for k in r["scanner"]])
    a2.set_xticks(range(len(r)), r["scanner"], rotation=45, fontsize=8)
    a2.set_ylabel("SD of scanner means: all 8 minus without this scanner (points)")
    a2.set_title(f"leave-one-scanner-out drop (all 8: {r['sd_all'].iloc[0]:.2f}%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volumes", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mr750-group", required=True)
    p.add_argument("--structure", required=True, choices=STRUCTURES)
    for a in ("--table2-all", "--table2-no-mr750", "--paper-mr750-mean"):
        p.add_argument(a, required=True, type=float)
    a = p.parse_args()
    d = pd.read_csv(a.volumes, sep="\t")
    s = a.structure
    if a.mr750_group not in set(d["group"]):
        raise SystemExit(f"{a.mr750_group} not among scanners {sorted(set(d['group']))}")
    checks = [(round(sd_scanner_means(d, s), 2), a.table2_all, "Table 2 all 8"),
              (round(sd_scanner_means(d[d["group"] != a.mr750_group], s), 2), a.table2_no_mr750, "Table 2 no MR750"),
              (round(float(centred(d, s)[d["group"] == a.mr750_group].mean()), 1), a.paper_mr750_mean, "MR750 mean")]
    for got, want, what in checks:
        if got != want:
            raise SystemExit(f"anchor {what}: {got} != {want}")
    a.out.mkdir(parents=True, exist_ok=False)
    allr = pd.concat([scanner_rows(d, x) for x in STRUCTURES])
    allr.to_csv(a.out / "scanner_offsets_all_structures.tsv", sep="\t", index=False, float_format="%.4f")
    r = allr[allr["structure"] == s].reset_index(drop=True)
    plot(d, s, r, a.mr750_group, a.out / f"mr750_placebo_{s}.png")
    print(r[["scanner", "n_people", "mean_offset_pct", "ci_lo", "ci_hi", "t_p", "sign_flip_p", "mean_y_on_scanner",
             "sd_without", "sd_drop", "rank_abs_offset", "rank_sd_drop"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    prov = {"volumes": {"path": str(a.volumes), "sha256": hashlib.sha256(a.volumes.read_bytes()).hexdigest()},
            "mr750_group": a.mr750_group, "structure": s,
            "label": "post hoc: hypothesis formed after seeing the MR750 offset; p values descriptive"}
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
