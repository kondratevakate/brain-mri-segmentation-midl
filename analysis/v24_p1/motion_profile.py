"""P1 item 13a: is the per-structure motion profile the same in MR-ART and ds004332?

For every structure that both motion tables report, the motion discrepancy is computed with the definitions of the
paper, then the two per-structure profiles are rank-correlated (Spearman) over the structures.

Definitions (as in the paper; nothing chosen here):
- change_pct = 100 * (V_motion - V_still) / V_still, the same person's still scan as reference (both input tables
  already hold it, written by analysis/mrart_motion_volumes.py and analysis/v20/ds004332_motion.py).
- MR-ART cell: the scans with the worst radiologist score (3), every segmentation as produced (failed ones kept),
  as in Figure 1 (SD of the signed change) and Table 2 (median absolute change).
- ds004332 cell: nodding (run-02), prospective motion correction off, without reacquisition, pipeline status DONE
  (variant a_all of ds004332_motion.py), as in Figure 1.
- statistics per structure: SD (ddof=1) of the signed change (primary), median absolute change, mean signed change.

Uncertainty: (i) bootstrap over people (people resampled with replacement within each dataset, all their scans in
the cell kept, both profiles and rho recomputed); (ii) Fisher z interval with the Bonett-Wright standard error
sqrt((1 + rho^2 / 2) / (n - 3)); (iii) permutation p value over the structure labels.

Rival explanations checked (hypothesis -> check):
- both profiles follow structure size (small structures have larger percent changes for any error):
  Spearman of each profile with log still volume, and the partial Spearman of the two profiles given log volume;
- the shared pattern is generic segmentation noise, not motion: Spearman of each motion profile with the ds004332
  still-vs-still repeat profile (still PMC-on vs still PMC-off, from repeat_noise_still_on_vs_off.tsv);
- one structure drives rho: leave-one-structure-out range.

Usage:
    python -I motion_profile.py --mrart CHANGE_LONG_TSV --ds004332 CHANGE_LONG_TSV --ds004332-repeat TSV
        --out DIR --n-boot INT --seed INT
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MRART_WORST_SCORE = 3
DS_CELL = {"condition": "nod", "pmc": "off", "rec": "wore", "status": "DONE"}
NON_STRUCTURES = {"Brain mask", "Brain without ventricles"}  # whole-brain measures, not structures
PLAIN = {"Cerebral cortex (DKT sum)": "Cortex", "Cerebral white matter": "White matter",
         "Lateral ventricles": "Lateral ventricles", "Ventral DC": "Ventral diencephalon",
         "Cerebellar cortex": "Cerebellar cortex", "Brain stem": "Brain stem"}
PAPER_SIX = ["Hippocampus", "Amygdala", "Thalamus", "Cerebral cortex (DKT sum)", "Cerebral white matter",
             "Lateral ventricles"]
STATS = ("sd_pct", "median_abs_pct", "mean_pct")


def need(path: Path) -> Path:
    if not path.is_file():
        raise SystemExit(f"missing input file: {path}")
    return path


def select_mrart(long: pd.DataFrame) -> pd.DataFrame:
    for c in ("sub", "score", "structure", "change_pct"):
        if c not in long:
            raise SystemExit(f"MR-ART table lacks column {c}")
    out = long[(long.score == MRART_WORST_SCORE) & ~long.structure.isin(NON_STRUCTURES)]
    return out[["sub", "structure", "change_pct"]].copy()


def select_ds(long: pd.DataFrame) -> pd.DataFrame:
    for c in ("sub", "structure", "change_pct", *DS_CELL):
        if c not in long:
            raise SystemExit(f"ds004332 table lacks column {c}")
    m = np.ones(len(long), bool)
    for c, v in DS_CELL.items():
        m &= (long[c].astype(str) == v).to_numpy()
    out = long[m & ~long.structure.isin(NON_STRUCTURES)]
    if out.change_pct.isna().any():
        raise SystemExit("ds004332 cell holds missing changes; status DONE should exclude them")
    return out[["sub", "structure", "change_pct"]].copy()


def profile(cell: pd.DataFrame) -> pd.DataFrame:
    g = cell.groupby("structure").change_pct
    ga = cell.change_pct.abs().groupby(cell.structure)
    return pd.DataFrame({"sd_pct": g.std(ddof=1), "median_abs_pct": ga.median(),
                         "mean_pct": g.mean(), "n_scans": g.size()})


def spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def fisher_ci(rho: float, n: int) -> tuple[float, float]:
    if n < 4:
        raise ValueError("Fisher interval needs at least 4 structures")
    z, se = np.arctanh(np.clip(rho, -0.999999, 0.999999)), np.sqrt((1 + rho ** 2 / 2) / (n - 3))
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def perm_p(a, b, n_perm: int, rng: np.random.Generator) -> float:
    a, b = stats.rankdata(a), stats.rankdata(b)
    obs = abs(np.corrcoef(a, b)[0, 1])
    hits = sum(abs(np.corrcoef(a, rng.permutation(b))[0, 1]) >= obs - 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def partial_spearman(a, b, z) -> float:
    ra, rb, rz = (stats.rankdata(v) for v in (a, b, z))
    res = [r - np.polyval(np.polyfit(rz, r, 1), rz) for r in (ra, rb)]
    if min(np.std(r) for r in res) < 1e-9:  # a profile is fully explained by the covariate
        return float("nan")
    return float(np.corrcoef(*res)[0, 1])


def resample_people(cell: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    people = cell["sub"].unique()
    pick = rng.choice(people, size=len(people), replace=True)
    by = dict(tuple(cell.groupby("sub")))
    return pd.concat([by[p] for p in pick], ignore_index=True)


def bootstrap(mr: pd.DataFrame, ds: pd.DataFrame, structs: list[str], n_boot: int,
              rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for _ in range(n_boot):
        pm, pd_ = profile(resample_people(mr, rng)).loc[structs], profile(resample_people(ds, rng)).loc[structs]
        rows.append({s: spearman(pm[s], pd_[s]) for s in STATS})
    return pd.DataFrame(rows)


def correlate(pm: pd.DataFrame, pd_: pd.DataFrame, structs: list[str], boot: pd.DataFrame | None,
              rng: np.random.Generator, n_perm: int) -> list[dict]:
    rows = []
    for s in STATS:
        a, b = pm.loc[structs, s].to_numpy(), pd_.loc[structs, s].to_numpy()
        rho = spearman(a, b)
        lo, hi = fisher_ci(rho, len(structs))
        loo = [spearman(np.delete(a, i), np.delete(b, i)) for i in range(len(structs))]
        r = {"statistic": s, "n_structures": len(structs), "rho": rho, "fisher_lo": lo, "fisher_hi": hi,
             "perm_p_two_sided": perm_p(a, b, n_perm, rng), "loo_min": min(loo), "loo_max": max(loo)}
        if boot is not None:
            r.update(boot_lo=float(boot[s].quantile(0.025)), boot_hi=float(boot[s].quantile(0.975)),
                     boot_n=int(boot[s].notna().sum()))
        rows.append(r)
    return rows


# (statistic, label) -> (dx, dy, ha) in points, set by eye so that no two labels overlap
LABEL_OFFSET = {
    ("sd_pct", "Amygdala"): (-4, 0, "right"), ("sd_pct", "Accumbens"): (4, 3, "left"),
    ("sd_pct", "White matter"): (4, -1, "left"), ("sd_pct", "Ventral diencephalon"): (-4, 0, "right"),
    ("sd_pct", "Thalamus"): (4, -4, "left"), ("sd_pct", "Cerebellar cortex"): (4, 5, "left"),
    ("sd_pct", "Pallidum"): (-4, 0, "right"), ("sd_pct", "Caudate"): (4, -2, "left"),
    ("median_abs_pct", "Amygdala"): (-4, 0, "right"), ("median_abs_pct", "Accumbens"): (4, -4, "left"),
    ("median_abs_pct", "Caudate"): (-4, 0, "right"), ("median_abs_pct", "Ventral diencephalon"): (4, -3, "left"),
    ("median_abs_pct", "Lateral ventricles"): (4, 6, "left"), ("median_abs_pct", "Brain stem"): (-4, 3, "right"),
    ("median_abs_pct", "Cerebellar cortex"): (5, -6, "left"), ("median_abs_pct", "Thalamus"): (4, -3, "left"),
    ("median_abs_pct", "Putamen"): (-4, 0, "right"), ("median_abs_pct", "Hippocampus"): (-4, 0, "right"),
    ("median_abs_pct", "Pallidum"): (4, -2, "left"), ("median_abs_pct", "Cortex"): (4, 3, "left"),
    ("median_abs_pct", "White matter"): (4, -5, "left"),
}


def plot(tab: pd.DataFrame, corr: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), constrained_layout=True)
    spec = [("sd_pct", "SD of the change from the still scan (%)"),
            ("median_abs_pct", "Median absolute change from the still scan (%)")]
    for ax, (s, title) in zip(axes, spec):
        x, y = tab[f"mrart_{s}"], tab[f"ds004332_{s}"]
        ax.scatter(x, y, s=18, color="#3b6ea5", zorder=3)
        for name, xi, yi in zip(tab.label, x, y):
            dx, dy, ha = LABEL_OFFSET.get((s, name), (4, 2, "left"))
            ax.annotate(name, (xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, ha=ha,
                        va="center")
        lo, hi = min(x.min(), y.min()) * 0.3, max(x.max(), y.max()) * 1.6
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--", zorder=1)
        ax.text(hi / 1.3, hi / 1.1, "equal values", color="0.5", fontsize=6.5, ha="right", va="top")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("MR-ART, worst radiologist score (%)", fontsize=8)
        ax.set_ylabel("ds004332, nodding, no correction (%)", fontsize=8)
        c = corr[(corr.statistic == s) & (corr.structures == "all shared")].iloc[0]
        ax.set_title(f"{title}\nSpearman rho = {c.rho:.2f} over {int(c.n_structures)} structures\n"
                     f"(95% CI {c.fisher_lo:.2f} to {c.fisher_hi:.2f})", fontsize=7.5)
        ax.tick_params(labelsize=7)
    fig.savefig(out / "fig_motion_profile.png", dpi=300)
    fig.savefig(out / "fig_motion_profile.pdf")
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mrart", type=Path, required=True)
    p.add_argument("--ds004332", type=Path, required=True)
    p.add_argument("--ds004332-repeat", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n-perm", type=int, default=20000)
    a = p.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"output folder not empty, never overwrite: {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    mr_long = pd.read_csv(need(a.mrart), sep="\t", dtype={"sub": str})
    ds_long = pd.read_csv(need(a.ds004332), sep="\t", dtype={"sub": str})
    rep = pd.read_csv(need(a.ds004332_repeat), sep="\t").set_index("structure")
    mr, ds = select_mrart(mr_long), select_ds(ds_long)
    pm, pd_ = profile(mr), profile(ds)
    structs = sorted(set(pm.index) & set(pd_.index))
    if len(structs) < 4:
        raise SystemExit(f"only {len(structs)} shared structures")
    print(f"MR-ART worst score: {mr['sub'].nunique()} people, {int(pm.n_scans.iloc[0])} scans per structure; "
          f"ds004332 nod/off/wore: {ds['sub'].nunique()} people; shared structures: {len(structs)}")

    vol = mr_long[mr_long.score == MRART_WORST_SCORE].groupby("structure").still_ml.mean()
    tab = pd.DataFrame({"structure": structs, "label": [PLAIN.get(s, s) for s in structs],
                        "still_volume_ml_mrart": vol.loc[structs].to_numpy()})
    for s in STATS:
        tab[f"mrart_{s}"] = pm.loc[structs, s].to_numpy()
        tab[f"ds004332_{s}"] = pd_.loc[structs, s].to_numpy()
    tab["mrart_n_scans"] = pm.loc[structs, "n_scans"].to_numpy()
    tab["ds004332_n_scans"] = pd_.loc[structs, "n_scans"].to_numpy()
    tab["ds004332_repeat_sd_pct"] = rep.reindex(structs).sd_pct.to_numpy()
    tab.to_csv(a.out / "profile_by_structure.tsv", sep="\t", index=False, float_format="%.4f")

    boot = bootstrap(mr, ds, structs, a.n_boot, rng)
    corr = [dict(r, structures="all shared") for r in correlate(pm, pd_, structs, boot, rng, a.n_perm)]
    six = [s for s in PAPER_SIX if s in structs]
    boot6 = bootstrap(mr, ds, six, a.n_boot, rng)
    corr += [dict(r, structures="paper six") for r in correlate(pm, pd_, six, boot6, rng, a.n_perm)]
    corr = pd.DataFrame(corr)
    corr.to_csv(a.out / "spearman_profiles.tsv", sep="\t", index=False, float_format="%.4f")

    logv = np.log(tab.still_volume_ml_mrart)
    rivals = []
    for s in ("sd_pct", "median_abs_pct"):
        x, y = tab[f"mrart_{s}"], tab[f"ds004332_{s}"]
        rivals += [
            {"check": "MR-ART profile vs log still volume", "statistic": s, "rho": spearman(x, logv)},
            {"check": "ds004332 profile vs log still volume", "statistic": s, "rho": spearman(y, logv)},
            {"check": "partial Spearman MR-ART vs ds004332 given log volume", "statistic": s,
             "rho": partial_spearman(x, y, logv)},
        ]
    okr = tab.ds004332_repeat_sd_pct.notna()
    for s in ("sd_pct",):
        rivals += [
            {"check": "MR-ART motion SD vs ds004332 still-vs-still SD", "statistic": s,
             "rho": spearman(tab.loc[okr, f"mrart_{s}"], tab.loc[okr, "ds004332_repeat_sd_pct"])},
            {"check": "ds004332 motion SD vs ds004332 still-vs-still SD", "statistic": s,
             "rho": spearman(tab.loc[okr, f"ds004332_{s}"], tab.loc[okr, "ds004332_repeat_sd_pct"])},
            {"check": "ds004332 still-vs-still SD vs log still volume", "statistic": s,
             "rho": spearman(tab.loc[okr, "ds004332_repeat_sd_pct"], logv[okr])},
        ]
    rivals = pd.DataFrame(rivals)
    rivals["n_structures"] = [int(okr.sum()) if "still-vs-still" in c else len(structs) for c in rivals.check]
    rivals.to_csv(a.out / "rival_checks.tsv", sep="\t", index=False, float_format="%.4f")

    plot(tab, corr, a.out)
    (a.out / "run_config.json").write_text(json.dumps({
        "script": "analysis/v24_p1/motion_profile.py", "run_utc": datetime.now(timezone.utc).isoformat(),
        "mrart": str(a.mrart), "ds004332": str(a.ds004332), "ds004332_repeat": str(a.ds004332_repeat),
        "mrart_cell": f"score == {MRART_WORST_SCORE}, failed segmentations kept", "ds004332_cell": DS_CELL,
        "n_boot": a.n_boot, "n_perm": a.n_perm, "seed": a.seed, "structures": structs,
        "bootstrap": "people resampled with replacement within each dataset, percentile 95%",
    }, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(corr.to_string(index=False)); print(rivals.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
