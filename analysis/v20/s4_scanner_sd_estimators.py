"""S4 / TODO I5 (v20, exploratory, saved volumes only): why the ON-Harmony REML scanner SD (3.10 %, hippocampus,
all 8 scanners) exceeds the SD of scanner means of Table 2 (2.91 %).

Design facts (measured from contrast_volumes.tsv): 20 people, each scanned on 6 of the 8 scanners, in two blocks of
10 people: block A = 4 shared scanners + NOT3GEM (GE MR750) + OXF3TRI, block B = 4 shared + NOT4GEP + OXF4GEP.
9 people have 6 repeat scans on one scanner, everyone else one scan per scanner.

Estimators, all on y = 100 ln(volume):
 T  table definition (m6 note): y minus the person's mean over all scans, mean per scanner, SD (ddof 1) of 8 means.
 C  cell-mean path (budget_covariance.onharmony_sets): cell means, minus the person mean of cell means, SD of means.
 F  two-way fixed effects (person + scanner, least squares on cell means): SD (ddof 1) of the 8 scanner effects.
 R  REML scanner SD (budget_covariance.fit_vc, person + scanner + person:scanner + residual) = the RQ5 input.
Balanced subsets: each block alone (complete: every person on the same 6 scanners), cell means (one value per
cell), so T = C = F there and R vs SD of means is a like-for-like comparison.
Design simulation: the 8 F effects are taken as true scanner effects; noise is drawn with the REML person, PS and
residual SDs on the real design (same people, cells and repeats); T and F are recomputed per draw. The mean of T
over draws against the SD of the true effects shows how much the design itself shrinks T.

    python -I s4_scanner_sd_estimators.py --volumes TSV --structures hippocampus [...] --n-sim INT --seed INT --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import budget_covariance as bc  # noqa: E402


def y_of(d: pd.DataFrame, s: str) -> pd.Series:
    return 100.0 * np.log(d[s].astype(float))


def est_T(d: pd.DataFrame, y: pd.Series) -> float:
    r = y - y.groupby(d["person"]).transform("mean")
    return float(r.groupby(d["group"]).mean().std(ddof=1))


def cells(d: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"person": d["person"], "group": d["group"], "y": y}).groupby(
        ["person", "group"], as_index=False)["y"].mean()


def est_C(c: pd.DataFrame) -> float:
    r = c["y"] - c.groupby("person")["y"].transform("mean")
    return float(r.groupby(c["group"]).mean().std(ddof=1))


def fixed_effects(c: pd.DataFrame) -> pd.Series:
    P = pd.get_dummies(c["person"]).to_numpy(float)
    G = pd.get_dummies(c["group"])
    X = np.hstack([P, G.to_numpy(float)])
    beta, *_ = np.linalg.lstsq(X, c["y"].to_numpy(float), rcond=None)
    eff = pd.Series(beta[P.shape[1]:], index=G.columns)
    return eff - eff.mean()  # identified up to a constant


def est_F(c: pd.DataFrame) -> float:
    return float(fixed_effects(c).std(ddof=1))


def reml_sd(d: pd.DataFrame, s: str) -> dict:
    comp, _ = bc.fit_vc(d, s, True)
    return {k: float(np.sqrt(max(v, 0.0))) for k, v in comp.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--volumes", required=True, type=Path)
    p.add_argument("--structures", required=True, nargs="+")
    p.add_argument("--n-sim", required=True, type=int)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    d = bc.load_contrast_volumes(a.volumes)
    sets = d.groupby("person")["group"].apply(lambda g: ",".join(sorted(set(g))))
    blocks = {f"block {k}": sets[sets == v].index.tolist() for k, v in zip("AB", sorted(sets.unique()))}
    design = {"n_scans": len(d), "n_people": d.person.nunique(),
              "blocks": {k: {"people": len(v), "scanners": sets[v[0]]} for k, v in blocks.items()},
              "cells_with_repeats": int((d.groupby(["person", "group"]).size() > 1).sum())}
    print(json.dumps(design, indent=1))
    rng = np.random.default_rng(a.seed)
    rows, sim_rows = [], []
    for s in a.structures:
        y = y_of(d, s)
        c = cells(d, y)
        r = reml_sd(d, s)
        rows.append(dict(structure=s, subset="all 20 people, 8 scanners", n_scans=len(d), T_table=est_T(d, y),
                         C_cell_means=est_C(c), F_fixed_effects=est_F(c), R_reml_scanner=r["scanner"],
                         R_reml_ps=r["ps"], R_reml_residual=r["residual"]))
        for name, people in blocks.items():
            db = d[d.person.isin(people)].reset_index(drop=True)
            yb = y_of(db, s)
            cb = cells(db, yb)
            # one value per cell: REML on cell means (no repeats) has scanner + (ps+residual) only
            cb_df = cb.rename(columns={"y": "_y"}).assign(**{s: np.exp(cb["y"] / 100.0)})
            rb_cells = reml_sd(cb_df, s)
            rb_scans = reml_sd(db, s)
            rows.append(dict(structure=s, subset=f"{name} ({len(people)} people, 6 scanners, complete)",
                             n_scans=len(db), T_table=est_T(db, yb), C_cell_means=est_C(cb), F_fixed_effects=est_F(cb),
                             R_reml_scanner=rb_scans["scanner"], R_reml_ps=rb_scans["ps"],
                             R_reml_residual=rb_scans["residual"], R_reml_scanner_on_cell_means=rb_cells["scanner"]))
        # design simulation
        true = fixed_effects(c)
        true_sd = float(true.std(ddof=1))
        persons = d["person"].unique()
        cell_key = (d["person"] + "|" + d["group"]).to_numpy()
        ukeys = np.unique(cell_key)
        Ts, Fs = [], []
        for i in range(a.n_sim):
            pe = dict(zip(persons, rng.normal(0, r["person"], len(persons))))
            pse = dict(zip(ukeys, rng.normal(0, r["ps"], len(ukeys))))
            ysim = (d["person"].map(pe).to_numpy() + d["group"].map(true).to_numpy()
                    + np.array([pse[k] for k in cell_key]) + rng.normal(0, r["residual"], len(d)))
            ysim = pd.Series(ysim, index=d.index)
            Ts.append(est_T(d, ysim))
            Fs.append(est_F(cells(d, ysim)))
            if (i + 1) % 500 == 0:
                print(f"  {s}: simulation {i + 1}/{a.n_sim}", flush=True)
        sim_rows.append(dict(structure=s, true_sd_of_effects=true_sd, mean_T=float(np.mean(Ts)),
                             T_over_true=float(np.mean(Ts)) / true_sd, mean_F=float(np.mean(Fs)),
                             F_over_true=float(np.mean(Fs)) / true_sd, n_sim=a.n_sim, seed=a.seed))
    res = pd.DataFrame(rows)
    sim = pd.DataFrame(sim_rows)
    res.to_csv(a.out / "scanner_sd_estimators.tsv", sep="\t", index=False, float_format="%.4f")
    sim.to_csv(a.out / "design_simulation.tsv", sep="\t", index=False, float_format="%.4f")
    print(res.to_string(index=False))
    print(sim.to_string(index=False))
    (a.out / "run_config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(a).items()},
                                                       "design": design}, indent=2))


if __name__ == "__main__":
    main()
