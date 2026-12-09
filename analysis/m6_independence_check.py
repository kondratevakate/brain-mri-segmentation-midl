"""M6 (review v07): are the error sources of one structure independent? Exploratory, post hoc.

The budget adds the variances of the sources of one structure (repeat, scanner, motion, segmenter), which
assumes no interaction and no covariance between them. This script tests two parts on existing volumes; no
new segmentation is run.

ON-Harmony (FastSurfer 2.5.3, 20 people, 8 scanner codes, 165 scans; 9 people have 6 repeats on one scanner):
  (a) person x scanner interaction: REML variance components person + scanner + person:scanner + residual on
      100*ln(volume) (the estimator of analysis/budget_covariance.py, imported, not copied), boundary
      likelihood-ratio test (50:50 chi2_0/chi2_1), profile-likelihood 95 % interval of the interaction SD,
      bootstrap over people; and a sensitivity fit with a separate residual variance per scanner.
  (b) same-scanner repeat SD per repeat cell and per scanner, chi2 intervals, Bartlett and Brown-Forsythe
      tests across cells and across scanners, and the within-scanner contrast of two people (OXF1PRI, OXF2PRI).
SIMON (one person, 9 sessions on several scanners, reference segmenters of RQ4):
  per structure the session x segmenter block of 100*ln(volume): shared session variance V_s, segmenter x
  session interaction V_sm, variance of fixed segmenter offsets V_m, mean pairwise correlation of the session
  offsets seen by two segmenters, an F test of V_sm against the rotation floor (within-image variance of
  single segmenters over rotated copies), and the double count 2 V_sm - V_sm when a scanner term measured
  with segmenters and a segmenter term measured on one scan are added as if independent.

Every input and setting is a required argument (no defaults):
  python -I m6_independence_check.py --onharmony <contrast_volumes.tsv> --vc-ref <onharmony_variance_components.tsv>
      --simon-per-session <fig2_v2_per_session.tsv> --simon-plotted <fig2_v2_plotted_values.tsv>
      --simon-decomp-ref <fig2_v3c_plotted_values.tsv> --simon-tta <fig2_v3c_tta_per_copy.tsv>
      --simon-labels <fig2_v3c_example_per_session.tsv (session, label = 'year scanner')>
      --out <new dir> --n-boot-vc <int> --n-boot-simon <int> --seed <int> --smoke-only <yes|no>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import linalg, optimize, stats  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("budget_covariance", HERE / "budget_covariance.py")
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

STRUCTURES = bc.STRUCTURES  # hippocampus, amygdala, thalamus, cortex, white_matter, lateral_ventricles
SIMON_KEYS = {"hippocampus": "hippocampus", "amygdala": "amygdala", "thalamus": "thalamus", "cortex": "cortex",
              "white_matter": "cerebral_wm", "lateral_ventricles": "lat_ventricles"}
GE = bc.GE_MR750
# Values the paper uses (RQ5 rule, Table 2); the run stops if they do not reproduce.
REF_HIP_SCANNER, REF_HIP_RESID, REF_HIP_TABLE2 = 3.0950, 0.9245, 2.91


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- ON-Harmony REML, general form

def reml_general(y, zs, resid_groups, fix=None):
    """REML for y = mu + sum_k Z_k u_k + e, Var(e_i) = s2[group_i]. fix: {index of random term: variance}.
    Returns (random variances, residual variances per group, REML log-likelihood)."""
    n = len(y)
    x = np.ones((n, 1))
    zz = [z @ z.T for z in zs]
    g_codes, g_names = pd.factorize(pd.Series(resid_groups))
    n_g = len(g_names)
    free = [k for k in range(len(zs)) if not (fix and k in fix)]

    def unpack(theta):
        v = np.zeros(len(zs))
        for j, k in enumerate(free):
            v[k] = np.exp(theta[j])
        if fix:
            for k, val in fix.items():
                v[k] = val
        return v, np.exp(theta[len(free):])

    def nll(theta):
        v, r = unpack(theta)
        cov = sum(vk * k for vk, k in zip(v, zz)) + np.diag(r[g_codes])
        try:
            c = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            return 1e12
        cx = linalg.solve_triangular(c, x, lower=True)
        cy = linalg.solve_triangular(c, y, lower=True)
        xtvx = (cx.T @ cx).item()
        beta = (cx.T @ cy).item() / xtvx
        res = cy - cx[:, 0] * beta
        return 0.5 * (2 * np.log(np.diag(c)).sum() + np.log(xtvx) + res @ res)

    start = np.full(len(free) + n_g, np.log(max(np.var(y), 1e-6) / (len(zs) + 1)))
    best = None
    for shift in (0.0, -3.0, 2.0):
        r = optimize.minimize(nll, start + shift, method="L-BFGS-B", bounds=[(-25, 10)] * len(start))
        if best is None or r.fun < best.fun:
            best = r
    v, rv = unpack(best.x)
    v[v < 1e-8] = 0.0
    return v, dict(zip(g_names, rv)), -float(best.fun)


def profile_ci_ps(d, s, ll_max, hi_guess):
    """Profile-likelihood 95 % interval of the person:scanner SD (REML, chi2_1 cutoff 3.84/2)."""
    y = 100 * np.log(d[s].to_numpy(float))
    zs = bc._design(d, ["person", "scanner", "ps"])
    one = np.zeros(len(d))
    cut = ll_max - stats.chi2.ppf(0.95, 1) / 2

    def ll_at(sd):
        return reml_general(y, zs, one, fix={2: sd ** 2})[2]

    grid = np.linspace(0, max(4 * hi_guess, 1.0), 41)
    lls = np.array([ll_at(g) for g in grid])
    inside = grid[lls >= cut]
    lo = 0.0 if lls[0] >= cut else optimize.brentq(lambda t: ll_at(t) - cut, grid[0], inside.min())
    j = np.where(grid == inside.max())[0][0]
    hi = optimize.brentq(lambda t: ll_at(t) - cut, grid[j], grid[j + 1]) if j + 1 < len(grid) else np.nan
    return lo, hi


def onharmony_smoke(d):
    comp, _ = bc.fit_vc(d, "hippocampus", True)
    sc, rs = np.sqrt(comp["scanner"]), np.sqrt(comp["residual"])
    # Table 2 definition (found by reproduction, all 12 ON-Harmony cells match to 0.01): per scan
    # 100*ln(volume) minus the person's mean over all scans, mean per scanner, SD (ddof=1) of the 8 means.
    q = d.assign(l=100 * np.log(d["hippocampus"]))
    q["o"] = q.l - q.groupby("person").l.transform("mean")
    t2 = q.groupby("group").o.mean().std(ddof=1)
    ok = abs(sc - REF_HIP_SCANNER) < 5e-4 and abs(rs - REF_HIP_RESID) < 5e-4 and abs(t2 - REF_HIP_TABLE2) < 5e-3
    return {"hip_scanner_sd": sc, "hip_residual_sd": rs, "hip_sd_scanner_means_table2": t2,
            "ref_scanner": REF_HIP_SCANNER, "ref_residual": REF_HIP_RESID, "ref_table2": REF_HIP_TABLE2,
            "reproduced": bool(ok)}


def onharmony_interaction(d, n_boot, rng):
    rows = []
    for tag, data in [("all 8 scanners", d), ("without GE MR750", d[d["group"] != GE])]:
        people = data["person"].unique()
        for s in STRUCTURES:
            comp, ll_full = bc.fit_vc(data, s, True)
            _, ll_red = bc.fit_vc(data, s, False)
            lr = max(0.0, 2 * (ll_full - ll_red))
            p = 0.5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.0
            ps_sd = float(np.sqrt(comp["ps"]))
            lo, hi = profile_ci_ps(data, s, ll_full, max(ps_sd, np.sqrt(comp["residual"])))
            boot = []
            for _ in range(n_boot):
                pick = rng.choice(people, len(people), replace=True)
                bd = pd.concat([data[data["person"] == q].assign(person=f"b{k}") for k, q in enumerate(pick)])
                boot.append(np.sqrt(bc.fit_vc(bd, s, True)[0]["ps"]))
            sc, rs = np.sqrt(comp["scanner"]), np.sqrt(comp["residual"])
            pred = np.hypot(sc, rs)
            rows.append({"set": tag, "structure": s, "n_scans": len(data), "n_people": len(people),
                         "person_sd": np.sqrt(comp["person"]), "scanner_sd": sc, "ps_sd": ps_sd, "residual_sd": rs,
                         "ps_profile_lo": lo, "ps_profile_hi": hi,
                         "ps_boot_lo": np.percentile(boot, 2.5) if n_boot else np.nan,
                         "ps_boot_hi": np.percentile(boot, 97.5) if n_boot else np.nan,
                         "lr_ps": lr, "p_ps_boundary": p,
                         "ps_share_of_scanner_plus_ps_var": comp["ps"] / max(comp["scanner"] + comp["ps"], 1e-12),
                         "pred_scanner_resid": pred,
                         "pred_with_ps": np.sqrt(sc ** 2 + rs ** 2 + comp["ps"]),
                         "pred_with_ps_profile_hi": np.sqrt(sc ** 2 + rs ** 2 + hi ** 2) if np.isfinite(hi) else np.nan})
            print(f"[a] {tag} {s}: ps {ps_sd:.3f} ({lo:.3f}-{hi:.3f}) LR {lr:.2f} p {p:.4f}", flush=True)
    out = pd.DataFrame(rows)
    out["delta_pp_with_ps"] = out.pred_with_ps - out.pred_scanner_resid
    out["delta_pp_with_ps_profile_hi"] = out.pred_with_ps_profile_hi - out.pred_scanner_resid
    return out


def onharmony_hetero(d):
    """Sensitivity of the person:scanner term to a separate residual variance per scanner (7 scanners with
    repeats, i.e. without the GE MR750, which has no repeats)."""
    data = d[d["group"] != GE]
    rows = []
    for s in STRUCTURES:
        y = 100 * np.log(data[s].to_numpy(float))
        zs = bc._design(data, ["person", "scanner", "ps"])
        v_ho, r_ho, ll_ho = reml_general(y, zs, np.zeros(len(data)))
        v_he, r_he, ll_he = reml_general(y, zs, data["group"].to_numpy())
        lr = max(0.0, 2 * (ll_he - ll_ho))
        rows.append({"structure": s, "ps_sd_homoscedastic": np.sqrt(v_ho[2]), "ps_sd_heteroscedastic": np.sqrt(v_he[2]),
                     "scanner_sd_homo": np.sqrt(v_ho[1]), "scanner_sd_hetero": np.sqrt(v_he[1]),
                     "resid_sd_homo": np.sqrt(list(r_ho.values())[0]),
                     **{f"resid_sd_{g}": np.sqrt(r) for g, r in sorted(r_he.items())},
                     "lr_hetero_vs_homo": lr, "df": len(r_he) - 1, "p_naive_chi2": stats.chi2.sf(lr, len(r_he) - 1)})
    return pd.DataFrame(rows)


def onharmony_repeats(d):
    rep = d[d.groupby(["person", "group"])["person"].transform("size") >= 2].copy()
    cells, tests = [], []
    for s in STRUCTURES:
        rep["y"] = 100 * np.log(rep[s])
        rep["dev"] = rep.y - rep.groupby(["person", "group"]).y.transform("mean")
        for (p, g), q in rep.groupby(["person", "group"]):
            n = len(q)
            var = q.y.var(ddof=1)
            cells.append({"structure": s, "level": "cell", "person": p, "scanner": g, "n": n, "df": n - 1,
                          "sd_pct": np.sqrt(var),
                          "ci_lo": np.sqrt((n - 1) * var / stats.chi2.ppf(0.975, n - 1)),
                          "ci_hi": np.sqrt((n - 1) * var / stats.chi2.ppf(0.025, n - 1))})
        for g, q in rep.groupby("group"):
            df_ = len(q) - q.person.nunique()
            var = (q.dev ** 2).sum() / df_
            cells.append({"structure": s, "level": "scanner", "person": ",".join(sorted(q.person.unique())),
                          "scanner": g, "n": len(q), "df": df_, "sd_pct": np.sqrt(var),
                          "ci_lo": np.sqrt(df_ * var / stats.chi2.ppf(0.975, df_)),
                          "ci_hi": np.sqrt(df_ * var / stats.chi2.ppf(0.025, df_))})
        by_cell = [q.y.to_numpy() for _, q in rep.groupby(["person", "group"])]
        b_cell = stats.bartlett(*by_cell)
        bf_cell = stats.levene(*by_cell, center="median")
        # scanner level: deviations from cell means (removes the person mean), grouped by scanner
        by_sc = [q.dev.to_numpy() for _, q in rep.groupby("group")]
        bf_sc = stats.levene(*by_sc, center="median")
        # Bartlett on pooled scanner variances with their own df
        sc_rows = [c for c in cells if c["structure"] == s and c["level"] == "scanner"]
        dfs = np.array([c["df"] for c in sc_rows], float)
        vs = np.array([c["sd_pct"] ** 2 for c in sc_rows])
        sp = (dfs * vs).sum() / dfs.sum()
        m = dfs.sum() * np.log(sp) - (dfs * np.log(vs)).sum()
        cc = 1 + (1 / (3 * (len(vs) - 1))) * ((1 / dfs).sum() - 1 / dfs.sum())
        b_sc = m / cc
        tests_row = {"structure": s, "n_cells": len(by_cell), "n_scanners": len(by_sc),
                     "bartlett_cells_stat": b_cell.statistic, "bartlett_cells_p": b_cell.pvalue,
                     "bf_cells_stat": bf_cell.statistic, "bf_cells_p": bf_cell.pvalue,
                     "bartlett_scanners_stat": b_sc, "bartlett_scanners_p": stats.chi2.sf(b_sc, len(vs) - 1),
                     "bf_scanners_stat": bf_sc.statistic, "bf_scanners_p": bf_sc.pvalue,
                     "pooled_repeat_sd": np.sqrt(sp),
                     "min_scanner_sd": np.sqrt(vs.min()), "max_scanner_sd": np.sqrt(vs.max())}
        for g in ("OXF1PRI", "OXF2PRI"):  # two people on the same scanner: person, not scanner, differs
            two = [q.y.to_numpy() for (p, gg), q in rep.groupby(["person", "group"]) if gg == g]
            if len(two) == 2:
                f = two[0].var(ddof=1) / two[1].var(ddof=1)
                tests_row[f"{g}_sd_ratio_two_people"] = np.sqrt(max(f, 1 / f))
                tests_row[f"{g}_F_p_two_sided"] = 2 * min(stats.f.sf(f, 5, 5), stats.f.cdf(f, 5, 5))
        tests.append(tests_row)
    return pd.DataFrame(cells), pd.DataFrame(tests)


# ----------------------------------------------------------------------------- SIMON

def simon_block(ps, pv, key):
    ref = pv[(pv.structure == key) & (pv.in_reference.astype(str) == "True")]
    methods = sorted(ref.method)
    w = ps[(ps.structure == key) & ps.method.isin(methods)].pivot(index="session", columns="method", values="ml")
    return 100 * np.log(w.dropna(axis=0)), ref


def simon_stats(y):
    n, k = y.shape
    mmean = y.mean(axis=0)
    r = y - mmean[None, :]
    c = r.mean(axis=1)
    e = r - c[:, None]
    s2e = float((e ** 2).sum() / ((n - 1) * (k - 1)))
    v_s = max(float(c.var(ddof=1)) - s2e / k, 0.0)
    v_m = float(mmean.var(ddof=1))
    cor = np.corrcoef(r.T)
    iu = np.triu_indices(k, 1)
    return {"V_s": v_s, "V_sm": s2e, "V_m": v_m, "mean_pair_r": float(np.mean(cor[iu])),
            "mean_pair_cov": float(np.mean(np.cov(r.T)[iu]))}, cor


def simon_all(ps, pv, ref_decomp, tta, years, n_boot, rng):
    rows, mats = [], {}
    for s, key in SIMON_KEYS.items():
        w, ref = simon_block(ps, pv, key)
        y = w.to_numpy()
        n, k = y.shape
        st, cor = simon_stats(y)
        mats[s] = (cor, list(w.columns))
        boot = np.array([[simon_stats(y[idx])[0][q] for q in ("V_s", "V_sm", "mean_pair_r")]
                         for idx in (rng.integers(0, n, n) for _ in range(n_boot))])
        rd = ref_decomp[ref_decomp.structure == key].iloc[0]
        repro = abs(np.sqrt(st["V_s"]) - rd.shared_sd_pct) < 1e-3 and abs(np.sqrt(st["V_sm"]) - rd.mxs_sd_pct) < 1e-3
        rot = ref[["method", "rotation_floor_pct", "rotation_n_sessions"]].dropna()
        rot = rot[rot.method.isin(w.columns)]
        v_rot = float((rot.rotation_floor_pct.astype(float) ** 2).mean())
        df_rot = float((rot.rotation_n_sessions.astype(float) * 3).sum())
        if s == "hippocampus":  # direct pooled within-image variance from the rotated copies
            t = tta[tta.method.isin(w.columns) & tta.session.isin(w.index)]
            n_img = t.groupby(["method", "session"]).ngroups
            v_rot_direct = float((t.dev ** 2).sum() / (n_img * 3))
        else:
            v_rot_direct = np.nan
        df_e = (n - 1) * (k - 1)
        f = st["V_sm"] / v_rot
        fs = w["fastsurfer"] - w["fastsurfer"].mean() if "fastsurfer" in w else None
        sep = st["V_s"] + st["V_m"]
        # rival "segmenters differ in their response to 17 years of ageing, not to the scanner": remove a
        # segmenter-specific linear trend in scan year from the two-way residual (k - 1 extra parameters)
        t = np.array([years[x] for x in w.index], float)
        t = t - t.mean()
        r = y - y.mean(axis=0, keepdims=True)
        e = r - r.mean(axis=1, keepdims=True)
        slopes = (e * t[:, None]).sum(axis=0) / (t ** 2).sum()
        e2 = e - t[:, None] * slopes[None, :]
        v_sm_trend = float((e2 ** 2).sum() / ((n - 1) * (k - 1) - (k - 1)))
        rows.append({
            "structure": s, "simon_key": key, "n_sessions": n, "k_segmenters": k, "segmenters": ",".join(w.columns),
            "reproduces_fig2_v3c": bool(repro),
            "shared_session_sd": np.sqrt(st["V_s"]), "shared_ci_lo": np.sqrt(np.percentile(boot[:, 0], 2.5)),
            "shared_ci_hi": np.sqrt(np.percentile(boot[:, 0], 97.5)),
            "interaction_sd": np.sqrt(st["V_sm"]), "interaction_ci_lo": np.sqrt(np.percentile(boot[:, 1], 2.5)),
            "interaction_ci_hi": np.sqrt(np.percentile(boot[:, 1], 97.5)),
            "fixed_segmenter_offset_sd": np.sqrt(st["V_m"]),
            "interaction_sd_after_segmenter_year_trends": np.sqrt(v_sm_trend),
            "segmenter_slopes_pct_per_year_minus_mean": ",".join(f"{m}:{b:.3f}" for m, b in zip(w.columns, slopes)),
            "mean_pair_r": st["mean_pair_r"], "pair_r_ci_lo": np.percentile(boot[:, 2], 2.5),
            "pair_r_ci_hi": np.percentile(boot[:, 2], 97.5), "mean_pair_cov": st["mean_pair_cov"],
            "interaction_share_of_session_var": st["V_sm"] / (st["V_s"] + st["V_sm"]),
            "interaction_over_scanner_plus_segmenter_var": st["V_sm"] / sep,
            "rotation_floor_sd_pooled": np.sqrt(v_rot), "rotation_floor_sd_direct": np.sqrt(v_rot_direct),
            "F_interaction_vs_rotation": f, "df1": df_e, "df2": df_rot, "p_F": stats.f.sf(f, df_e, df_rot),
            "fastsurfer_session_sd": float(fs.std(ddof=1)) if fs is not None else np.nan,
            # separate terms added as independent: scanner seen through segmenters (V_s + V_sm) plus segmenter
            # seen on one scan (V_m + V_sm) counts V_sm twice; the total of a random pair is V_s + V_m + V_sm
            "sd_sum_as_independent": np.sqrt(st["V_s"] + st["V_m"] + 2 * st["V_sm"]),
            "sd_total_two_way": np.sqrt(st["V_s"] + st["V_m"] + st["V_sm"]),
            "sd_session_only_shared": np.sqrt(st["V_s"]),
            "sd_session_through_one_segmenter": np.sqrt(st["V_s"] + st["V_sm"]),
        })
        print(f"[simon] {s}: shared {np.sqrt(st['V_s']):.2f} inter {np.sqrt(st['V_sm']):.2f} r {st['mean_pair_r']:.2f} "
              f"F {f:.1f} repro {repro}", flush=True)
    return pd.DataFrame(rows), mats


# ----------------------------------------------------------------------------- figures

def additive_cells(d, s):
    """Cell means of 100*ln(volume) and the least-squares additive fit person + scanner on them. Phase 1 and
    phase 2 people saw different scanner sets (GE MR750 only in phase 1), so centering on the person mean would
    shift whole phases; the additive fit removes person and scanner effects jointly."""
    cm = d.assign(y=100 * np.log(d[s])).groupby(["person", "group"], as_index=False).y.mean()
    xp = pd.get_dummies(cm.person).to_numpy(float)
    xs = pd.get_dummies(cm.group).to_numpy(float)[:, 1:]
    x = np.hstack([xp, xs])
    beta, *_ = np.linalg.lstsq(x, cm.y.to_numpy(), rcond=None)
    pe = xp @ beta[:xp.shape[1]]
    cm["off"] = cm.y - pe  # scanner offset seen in this person (up to a common constant)
    cm["off"] -= cm.groupby("group").off.transform("mean").mean()
    cm["resid"] = cm.y - x @ beta
    return cm


def fig_onharmony(d, cells, path):
    cm = additive_cells(d, "hippocampus")
    groups = sorted(cm.group.unique())
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [2.2, 2.2, 1.4]})
    for p, q in cm.groupby("person"):
        xs = [groups.index(g) for g in q.group]
        ax[0].plot(xs, q.off, "-o", ms=3, lw=0.7, alpha=0.6)
    sm = cm.groupby("group").off.mean()
    ax[0].plot(range(len(groups)), [sm[g] for g in groups], "k_", ms=30, mew=2.5)
    ax[0].set_xticks(range(len(groups)), groups, rotation=45, fontsize=8)
    ax[0].set_ylabel("hippocampus, cell mean minus fitted person effect (100 ln units, ~%)")
    ax[0].set_title("A. Scanner offset seen in each person (one line per person); black = scanner mean", fontsize=9)
    for k, g in enumerate(groups):
        v = cm.loc[cm.group == g, "resid"]
        ax[1].scatter(np.full(len(v), k) + bc.rng_jitter(len(v)), v, s=16, alpha=0.75,
                      color="#e34948" if g == GE else "#2a78d6")
    pooled = cells[(cells.structure == "hippocampus") & (cells.level == "scanner")]
    sp = np.sqrt((pooled.df * pooled.sd_pct ** 2).sum() / pooled.df.sum())
    ax[1].axhspan(-sp, sp, color="0.85", zorder=0)
    ax[1].set_xticks(range(len(groups)), groups, rotation=45, fontsize=8)
    ax[1].set_ylabel("residual of the additive fit person + scanner")
    ax[1].set_title(f"B. Residual per person and scanner (person x scanner + one-scan noise); grey = +/- repeat SD {sp:.2f}",
                    fontsize=9)
    c = cells[(cells.structure == "hippocampus") & (cells.level == "cell")].reset_index(drop=True)
    for i, r in c.iterrows():
        ax[2].errorbar(r.sd_pct, i, xerr=[[r.sd_pct - r.ci_lo], [r.ci_hi - r.sd_pct]], fmt="o", color="#2a78d6")
    ax[2].set_yticks(range(len(c)), [f"{r.scanner} ({r.person})" for r in c.itertuples()], fontsize=8)
    ax[2].set_xlabel("repeat SD, % (6 scans; 95% chi2 interval)")
    ax[2].set_title("C. Same-scanner repeat SD per repeat cell", fontsize=9)
    fig.suptitle("M6, ON-Harmony hippocampus (FastSurfer, 165 scans, exploratory). Red = GE MR750 (no repeats).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_simon(ps, pv, mats, path):
    w, _ = simon_block(ps, pv, "hippocampus")
    r = w - w.mean(axis=0)
    c = r.mean(axis=1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(r))
    for m in r.columns:
        ax[0].plot(x, r[m], "-o", ms=3, lw=0.9, alpha=0.75, label=m)
    ax[0].plot(x, c, "-", color="#e8830c", lw=3.5, label="mean of segmenters (shared)")
    ax[0].set_xticks(x, r.index, rotation=45, fontsize=8)
    ax[0].set_ylabel("hippocampus, 100 ln(ml) minus segmenter's own mean (~%)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("A. SIMON session offsets as seen by each reference segmenter", fontsize=9)
    cor, names = mats["hippocampus"]
    im = ax[1].imshow(cor, vmin=-1, vmax=1, cmap="RdBu_r")
    ax[1].set_xticks(range(len(names)), names, rotation=60, fontsize=7)
    ax[1].set_yticks(range(len(names)), names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax[1].text(j, i, f"{cor[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    ax[1].set_title("B. Pearson r of session offsets between two segmenters", fontsize=9)
    fig.suptitle("M6, SIMON hippocampus (one person, 9 sessions, exploratory): does the scanner offset depend on the segmenter?",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ["onharmony", "vc-ref", "simon-per-session", "simon-plotted", "simon-decomp-ref", "simon-tta", "simon-labels", "out"]:
        ap.add_argument(f"--{a}", required=True, type=Path)
    for a in ["n-boot-vc", "n-boot-simon", "seed"]:
        ap.add_argument(f"--{a}", required=True, type=int)
    ap.add_argument("--smoke-only", required=True, choices=["yes", "no"])
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "provenance").mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)

    d = bc.load_contrast_volumes(a.onharmony)
    if len(d) != 165 or d.person.nunique() != 20 or d.group.nunique() != 8:
        raise SystemExit(f"ON-Harmony table is not 165 scans / 20 people / 8 scanners: {d.shape}")
    smoke = onharmony_smoke(d)
    print("[smoke]", json.dumps(smoke), flush=True)
    (a.out / "smoke_reproduction.json").write_text(json.dumps(smoke, indent=2))
    if not smoke["reproduced"]:
        raise SystemExit("ON-Harmony components do not reproduce the paper's values; stopping")

    ps = pd.read_csv(a.simon_per_session, sep="\t")
    pv = pd.read_csv(a.simon_plotted, sep="\t")
    rd = pd.read_csv(a.simon_decomp_ref, sep="\t")
    tta = pd.read_csv(a.simon_tta, sep="\t")
    outputs = ["smoke_reproduction.json"]
    if a.smoke_only == "no":
        inter = onharmony_interaction(d, a.n_boot_vc, rng)
        ref = pd.read_csv(a.vc_ref, sep="\t").pivot_table(index=["set", "structure"], columns="component", values="sd_pct")
        inter["ref_ps_sd_budget_covariance_v1"] = [ref.loc[(r.set, r.structure), "ps"] for r in inter.itertuples()]
        inter.to_csv(a.out / "onharmony_interaction.tsv", sep="\t", index=False, float_format="%.4f")
        het = onharmony_hetero(d)
        het.to_csv(a.out / "onharmony_hetero_residual.tsv", sep="\t", index=False, float_format="%.4f")
        cells, tests = onharmony_repeats(d)
        # hippocampal RQ5 prediction (all 8 scanners) if the repeat SD of the least / most variable scanner
        # replaced the pooled residual
        hip = inter[(inter.set == "all 8 scanners") & (inter.structure == "hippocampus")].iloc[0]
        th = tests.set_index("structure")
        tests["pred_all8_with_min_scanner_repeat"] = [np.hypot(inter[(inter.set == "all 8 scanners") & (inter.structure == x)].scanner_sd.iloc[0], th.loc[x, "min_scanner_sd"]) for x in tests.structure]
        tests["pred_all8_with_max_scanner_repeat"] = [np.hypot(inter[(inter.set == "all 8 scanners") & (inter.structure == x)].scanner_sd.iloc[0], th.loc[x, "max_scanner_sd"]) for x in tests.structure]
        tests["pred_all8_pooled_model"] = [inter[(inter.set == "all 8 scanners") & (inter.structure == x)].pred_scanner_resid.iloc[0] for x in tests.structure]
        print(f"[b] hippocampus RQ5 prediction {hip.pred_scanner_resid:.3f}", flush=True)
        cells.to_csv(a.out / "onharmony_repeat_sd.tsv", sep="\t", index=False, float_format="%.4f")
        tests.to_csv(a.out / "onharmony_repeat_tests.tsv", sep="\t", index=False, float_format="%.4f")
        lab = pd.read_csv(a.simon_labels, sep="\t")
        years = {r.session: int(str(r.label).split()[0]) for r in lab.itertuples()}
        sim, mats = simon_all(ps, pv, rd, tta, years, a.n_boot_simon, rng)
        if not sim.reproduces_fig2_v3c.all():
            raise SystemExit("SIMON decomposition does not reproduce fig2_v3c; stopping")
        sim.to_csv(a.out / "simon_scanner_x_segmenter.tsv", sep="\t", index=False, float_format="%.4f")
        fig_onharmony(d, cells, a.out / "m6_onharmony_hippocampus.png")
        fig_simon(ps, pv, mats, a.out / "m6_simon_hippocampus.png")
        outputs += ["onharmony_interaction.tsv", "onharmony_hetero_residual.tsv", "onharmony_repeat_sd.tsv",
                    "onharmony_repeat_tests.tsv", "simon_scanner_x_segmenter.tsv", "m6_onharmony_hippocampus.png",
                    "m6_simon_hippocampus.png"]
    import matplotlib as _m
    import scipy as _s
    prov = {"command": [sys.executable] + sys.argv, "cwd": os.getcwd(), "start_utc": t0,
            "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version, "platform": platform.platform(),
            "versions": {"numpy": np.__version__, "scipy": _s.__version__, "pandas": pd.__version__,
                         "matplotlib": _m.__version__},
            "args": {k: str(v) for k, v in vars(a).items()},
            "script_sha256": sha256(Path(__file__)), "budget_covariance_sha256": sha256(HERE / "budget_covariance.py"),
            "inputs_sha256": {str(p): sha256(p) for p in [a.onharmony, a.vc_ref, a.simon_per_session, a.simon_plotted,
                                                          a.simon_decomp_ref, a.simon_tta, a.simon_labels]},
            "outputs_sha256": {o: sha256(a.out / o) for o in outputs},
            "label": "exploratory, post hoc (review item M6); no THP, no SRPBS read",
            "exit_code": "written by the caller to provenance/exit_code.txt"}
    (a.out / "provenance" / "provenance.json").write_text(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
