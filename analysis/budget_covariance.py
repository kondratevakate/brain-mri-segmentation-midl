"""Which errors of the volume error budget co-vary (exploratory, existing volume tables only).

Part 1, across structures within one error source: per-scan offsets in percent from the person mean (or the
change from the still scan in MR-ART), Spearman correlation between the six budget structures, percentile
bootstrap intervals over the independent unit (people; scanner models or sessions for one-person datasets).

Part 2, between sources in ON-Harmony (people x scanners x repeats): REML variance components
person + scanner + person:scanner + residual (= repeat), on 100 * ln(volume), with and without the GE MR750
(NOT3GEM), bootstrap over people, and a likelihood-ratio test of the person:scanner term.

No new segmentation is run. All inputs and settings are required arguments:

    python -I budget_covariance.py --onharmony <contrast_volumes.tsv> --srpbs <contrast_volumes.tsv>
        --scans <placebo scans.tsv with SIMON and MyConnectome> --mrart <change_long.tsv>
        --out <new dir> --n-boot <int> --n-boot-vc <int> --seed <int>
        --srpbs-expected-scans <int, 95 for the paper> --srpbs-flagged [PERSON:SITE ...]

SRPBS scans pass the identical-image rule of identical_images.py, the same rule as Table 2.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

# Many small (n < 300) dense solves: multithreaded BLAS is ~15x slower here than one thread.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import linalg, optimize, stats  # noqa: E402

import sys as _sys  # noqa: E402

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import identical_images as ii  # noqa: E402

STRUCTURES = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
LABELS = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus", "cortex": "Cortex",
          "white_matter": "White matter", "lateral_ventricles": "Lat. ventricles"}
MRART_NAMES = {"Hippocampus": "hippocampus", "Amygdala": "amygdala", "Thalamus": "thalamus",
               "Cerebral cortex (DKT sum)": "cortex", "Cerebral white matter": "white_matter",
               "Lateral ventricles": "lateral_ventricles"}
GE_MR750 = "NOT3GEM"
# ATT d1..d5 files are byte-identical to ATV (md5 checked 2026-12-07). Kept only for budget_fig3_segmenter_split.py;
# Fig 3a, Fig 3b and C8 use the identical-image rule of identical_images.py (load_srpbs_scan_set), as Table 2 does.
SRPBS_DUPLICATE_SITE = "ATT"


# ----------------------------------------------------------------------------- loading

def load_contrast_volumes(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t")
    d = d.rename(columns={f"{s}_ml": s for s in STRUCTURES})
    missing = [s for s in STRUCTURES if s not in d.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return d


def load_srpbs_scan_set(path: Path, expected_scans: int, flagged: set[tuple[str, str]]) -> pd.DataFrame:
    """SRPBS scans after the identical-image rule shared with Table 2 (contrast_offset_multi.py cmd_test).

    flagged: (person, site) pairs removed before the rule (sensitivity variant); every pair must exist.
    expected_scans: the number of scans the caller expects after the rule; a different count raises.
    """
    raw = pd.read_csv(path, sep="	")
    if flagged:
        hit = raw.apply(lambda r: (r["person"], r["group"]) in flagged, axis=1)
        if hit.sum() != len(flagged):
            raise ValueError(f"SRPBS flagged scans not all found: {sorted(flagged)}")
        raw = raw[~hit]
    kept, n = ii.drop_identical_images(raw, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
    print(f"SRPBS {path.name}: {len(raw)} rows, dropped {n['shared_between_people']} shared between people and "
          f"{n['repeated_copies']} repeated copies, kept {n['kept']}", flush=True)
    if n["kept"] != expected_scans:
        raise ValueError(f"SRPBS: {n['kept']} scans after the identical-image rule, expected {expected_scans}")
    d = kept.rename(columns={f"{s}_ml": s for s in STRUCTURES})
    if d.duplicated(["person", "group"]).any():
        raise ValueError("SRPBS: more than one scan per person and site after the identical-image rule")
    return d


def pct_from_mean(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Percent offset of each row from the mean of its group."""
    out = df.copy()
    for s in STRUCTURES:
        out[s] = 100.0 * (df[s] / df.groupby(by)[s].transform("mean") - 1.0)
    return out


def onharmony_sets(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = d.copy()
    d["cell"] = d["person"] + "|" + d["group"]
    sets = {}
    # repeats: cells with >= 2 scans, offset from the cell mean
    n_cell = d.groupby("cell")["cell"].transform("size")
    rep = pct_from_mean(d[n_cell >= 2], ["cell"])
    rep["unit"], rep["colour"] = rep["person"], rep["group"]
    sets["ON-Harmony repeats (same scanner)"] = rep
    # scanner offsets: cell means, offset from the person mean across scanners
    for tag, keep in [("all 8 scanners", d), ("without GE MR750", d[d["group"] != GE_MR750])]:
        cells = keep.groupby(["person", "group"], as_index=False)[STRUCTURES].mean()
        cells = cells[cells.groupby("person")["person"].transform("size") >= 2]
        off = pct_from_mean(cells, ["person"])
        off["unit"], off["colour"] = off["person"], off["group"]
        sets[f"ON-Harmony scanner offsets, {tag}"] = off
    return sets


def split_scanner_offsets(off: pd.DataFrame, label: str) -> dict[str, pd.DataFrame]:
    """Offsets from the person mean = scanner-mean part + person x scanner residual.
    The pooled correlation mixes both; the scanner part has as many independent units as scanners."""
    means = off.groupby("group", as_index=False)[STRUCTURES].mean()
    means["unit"], means["colour"] = means["group"], means["group"]
    resid = off.copy()
    for s in STRUCTURES:
        resid[s] = off[s] - off.groupby("group")[s].transform("mean")
    return {f"{label}: scanner means": means, f"{label}: person x scanner residual": resid}


def srpbs_set(d: pd.DataFrame) -> pd.DataFrame:
    """Site offsets from the person mean; d must come from load_srpbs_scan_set."""
    if d.duplicated(["person", "group"]).any():
        raise ValueError("SRPBS: more than one scan per person and site; load with load_srpbs_scan_set")
    off = pct_from_mean(d, ["person"])
    off["unit"], off["colour"] = off["person"], off["group"]
    return off


def drop_failed(scans: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(kept, dropped). Failed segmentation = any of the six volumes missing or not above zero."""
    v = scans[STRUCTURES].to_numpy(float)
    ok = (np.isfinite(v) & (v > 0)).all(axis=1)
    return scans[ok], scans[~ok]


def one_person_sets(scans: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sets = {}
    scans, dropped = drop_failed(scans[scans["dataset"].isin(["SIMON", "MyConnectome"])])
    print(f"one-person sets: dropped {len(dropped)} failed segmentation(s) (a volume missing or <= 0)")
    for r in dropped.itertuples():  # reported, not silently dropped
        print(f"  dropped {r.dataset} {r.session} ({r.scanner})")
    s = scans[scans["dataset"] == "SIMON"].copy()
    n_model = s.groupby("scanner")["scanner"].transform("size")
    w = pct_from_mean(s[n_model >= 2], ["scanner"])
    w["unit"], w["colour"] = w["session"], w["scanner"]  # bootstrap over sessions
    sets["SIMON within scanner model"] = w
    means = s.groupby("scanner", as_index=False)[STRUCTURES].mean()
    means["all"] = 1
    m = pct_from_mean(means, ["all"])
    m["unit"], m["colour"] = m["scanner"], m["scanner"]  # bootstrap over scanner models
    sets["SIMON scanner-model means"] = m
    c = scans[(scans["dataset"] == "MyConnectome") & (scans["scanner"] == "Skyra")].copy()
    c["all"] = 1
    c = pct_from_mean(c, ["all"])
    c["unit"], c["colour"] = c["session"], "Skyra"
    sets["MyConnectome, Skyra sessions"] = c
    return sets


def mrart_sets(path: Path) -> dict[str, pd.DataFrame]:
    d = pd.read_csv(path, sep="\t")
    d = d[d["structure"].isin(MRART_NAMES)]
    d["structure"] = d["structure"].map(MRART_NAMES)
    w = d.pivot_table(index=["sid", "sub", "score", "kate_failure"], columns="structure",
                      values="change_pct").reset_index()
    if w[STRUCTURES].isna().any().any():
        raise ValueError("MR-ART: missing structure values")
    w["unit"], w["colour"] = w["sub"], "score " + w["score"].astype(str)
    return {"MR-ART motion, all scans": w,
            "MR-ART motion, without visibly broken": w[~w["kate_failure"].astype(bool)].copy()}


# ----------------------------------------------------------------------------- part 1

def cluster_bootstrap_spearman(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict:
    x = df[STRUCTURES].to_numpy(float)
    units = df["unit"].to_numpy()
    uniq = np.unique(units)
    idx_by_unit = [np.flatnonzero(units == u) for u in uniq]
    rho = stats.spearmanr(x).statistic
    boot = np.full((n_boot, 6, 6), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([idx_by_unit[i] for i in pick])
        xb = x[rows]
        if len(rows) < 4:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot[b] = stats.spearmanr(xb).statistic
    lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    return {"rho": rho, "lo": lo, "hi": hi, "n_rows": len(x), "n_units": len(uniq)}


def pairs_table(name: str, res: dict) -> pd.DataFrame:
    rows = []
    for i in range(6):
        for j in range(i + 1, 6):
            rows.append({"set": name, "a": STRUCTURES[i], "b": STRUCTURES[j], "rho": res["rho"][i, j],
                         "ci_lo": res["lo"][i, j], "ci_hi": res["hi"][i, j],
                         "ci_excludes_0": bool(res["lo"][i, j] > 0 or res["hi"][i, j] < 0),
                         "n_rows": res["n_rows"], "n_units": res["n_units"]})
    return pd.DataFrame(rows)


def scatter_sheet(name: str, df: pd.DataFrame, res: dict, unit_word: str, path: Path) -> None:
    fig, axes = plt.subplots(5, 5, figsize=(15, 15))
    groups = sorted(df["colour"].astype(str).unique())
    cmap = plt.get_cmap("tab20" if len(groups) > 10 else "tab10")
    colour = {g: cmap(k % cmap.N) for k, g in enumerate(groups)}
    for r in range(5):
        for c in range(5):
            ax = axes[r, c]
            i, j = c, r + 1  # x = structure i, y = structure j, lower triangle
            if j <= i:
                ax.axis("off")
                continue
            for g in groups:
                sub = df[df["colour"].astype(str) == g]
                ax.scatter(sub[STRUCTURES[i]], sub[STRUCTURES[j]], s=12, alpha=0.7, color=colour[g],
                           label=g, edgecolors="none")
            ax.axhline(0, color="0.7", lw=0.6)
            ax.axvline(0, color="0.7", lw=0.6)
            ax.set_title(f"rho {res['rho'][i, j]:+.2f} [{res['lo'][i, j]:+.2f}, {res['hi'][i, j]:+.2f}]",
                         fontsize=9)
            if r == 4:
                ax.set_xlabel(f"{LABELS[STRUCTURES[i]]}, %")
            if c == 0:
                ax.set_ylabel(f"{LABELS[STRUCTURES[j]]}, %")
            ax.tick_params(labelsize=7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(groups) <= 20:
        axes[0, 2].legend(handles, labels, loc="upper left", fontsize=8, frameon=False, title="colour")
    fig.suptitle(f"{name}: per-scan offsets in percent; n = {res['n_rows']} rows, "
                 f"{res['n_units']} {unit_word}; Spearman rho [95% bootstrap over {unit_word}]", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def heatmap_sheet(results: dict[str, dict], path: Path) -> None:
    n = len(results)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows))
    for ax in axes.flat[n:]:
        ax.axis("off")
    short = [LABELS[s][:6] for s in STRUCTURES]
    for ax, (name, res) in zip(axes.flat, results.items()):
        m = np.where(np.tril(np.ones((6, 6)), -1) > 0, res["rho"], np.nan)
        ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
        for i in range(6):
            for j in range(i):
                sig = res["lo"][i, j] > 0 or res["hi"][i, j] < 0
                ax.text(j, i, f"{res['rho'][i, j]:+.2f}{'*' if sig else ''}", ha="center", va="center",
                        fontsize=8, fontweight="bold" if sig else "normal")
        ax.set_xticks(range(6), short, rotation=45, fontsize=8)
        ax.set_yticks(range(6), short, fontsize=8)
        ax.set_title(f"{name}\n({res['n_rows']} rows, {res['n_units']} units)", fontsize=9)
    fig.suptitle("Spearman rho between structures within each error source; * = 95% bootstrap interval "
                 "excludes 0 (no multiplicity correction; 15 pairs per panel)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- part 2

def _design(d: pd.DataFrame, terms: list[str]) -> list[np.ndarray]:
    cols = {"person": d["person"], "scanner": d["group"], "ps": d["person"] + "|" + d["group"]}
    return [pd.get_dummies(cols[t]).to_numpy(float) for t in terms]


def reml_fit(y: np.ndarray, zs: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """REML for y = mu + sum_k Z_k u_k + e, u_k ~ N(0, s_k^2 I), e ~ N(0, s_e^2 I).
    Returns (variances incl. residual last, REML log-likelihood, mu)."""
    n = len(y)
    x = np.ones((n, 1))
    zz = [z @ z.T for z in zs]

    def nll(logv: np.ndarray) -> float:
        v = np.exp(logv)
        cov = sum(vk * k for vk, k in zip(v[:-1], zz)) + v[-1] * np.eye(n)
        try:
            c = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            return 1e12
        ci_x = linalg.solve_triangular(c, x, lower=True)
        ci_y = linalg.solve_triangular(c, y, lower=True)
        xtvx = float(ci_x.T @ ci_x)
        beta = float(ci_x.T @ ci_y) / xtvx
        r = ci_y - ci_x[:, 0] * beta
        return 0.5 * (2 * np.log(np.diag(c)).sum() + np.log(xtvx) + r @ r)

    start = np.full(len(zs) + 1, np.log(max(np.var(y), 1e-6) / (len(zs) + 1)))
    best = None
    for shift in (0.0, -3.0, 2.0):  # a few starts; REML surfaces with boundary zeros are flat
        res = optimize.minimize(nll, start + shift, method="L-BFGS-B", bounds=[(-25, 10)] * len(start))
        if best is None or res.fun < best.fun:
            best = res
    v = np.exp(best.x)
    v[v < 1e-8] = 0.0
    return v, -float(best.fun), float(np.mean(y))


def fit_vc(d: pd.DataFrame, structure: str, with_interaction: bool) -> tuple[dict, float]:
    terms = ["person", "scanner"] + (["ps"] if with_interaction else [])
    y = 100.0 * np.log(d[structure].to_numpy(float))
    v, ll, _ = reml_fit(y, _design(d, terms))
    comp = dict(zip(terms + ["residual"], v))
    comp.setdefault("ps", 0.0)
    return comp, ll


def variance_components(d: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for tag, data in [("all 8 scanners", d), ("without GE MR750", d[d["group"] != GE_MR750])]:
        people = data["person"].unique()
        for s in STRUCTURES:
            comp, ll_full = fit_vc(data, s, True)
            _, ll_red = fit_vc(data, s, False)
            lr = max(0.0, 2 * (ll_full - ll_red))
            p_lr = 0.5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.0  # boundary: 50:50 mixture of chi2_0, chi2_1
            boot = []
            for _ in range(n_boot):
                pick = rng.choice(people, len(people), replace=True)
                bd = pd.concat([data[data["person"] == p].assign(person=f"b{k}") for k, p in enumerate(pick)])
                bc, _ = fit_vc(bd, s, True)
                boot.append([bc["person"], bc["scanner"], bc["ps"], bc["residual"]])
            boot = np.sqrt(np.clip(np.array(boot, float), 0, None))
            for k, key in enumerate(["person", "scanner", "ps", "residual"]):
                rows.append({"set": tag, "structure": s, "component": key,
                             "sd_pct": float(np.sqrt(max(comp[key], 0.0))),
                             "ci_lo": float(np.nanpercentile(boot[:, k], 2.5)) if n_boot else np.nan,
                             "ci_hi": float(np.nanpercentile(boot[:, k], 97.5)) if n_boot else np.nan,
                             "lr_interaction": lr, "p_interaction": p_lr,
                             "n_scans": len(data), "n_people": len(people)})
    return pd.DataFrame(rows)


def interaction_sheet(d: pd.DataFrame, path: Path) -> None:
    """Per-person offset on each scanner (cell mean vs the person's mean over scanners): parallel
    rows of dots = a shared scanner offset; scattered dots = a person-specific offset."""
    cells = d.groupby(["person", "group"], as_index=False)[STRUCTURES].mean()
    off = pct_from_mean(cells, ["person"])
    rep = pct_from_mean(d[d.groupby(["person", "group"])["person"].transform("size") >= 2], ["person", "group"])
    groups = sorted(d["group"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, s in zip(axes.flat, STRUCTURES):
        for k, g in enumerate(groups):
            v = off.loc[off["group"] == g, s]
            ax.scatter(np.full(len(v), k) + rng_jitter(len(v)), v, s=14, alpha=0.7,
                       color="#e34948" if g == GE_MR750 else "#2a78d6", edgecolors="none")
            ax.plot([k - 0.3, k + 0.3], [v.mean()] * 2, color="k", lw=1.5)
        sd_rep = rep[s].std(ddof=1)
        ax.axhspan(-sd_rep, sd_rep, color="0.85", zorder=0)
        ax.set_xticks(range(len(groups)), groups, rotation=45, fontsize=8)
        ax.set_title(f"{LABELS[s]}: grey band = +/- repeat SD ({sd_rep:.2f}%)", fontsize=10)
        ax.set_ylabel("cell mean minus person mean, %")
    fig.suptitle("ON-Harmony: offset of each person on each scanner (dots), scanner mean (black bar). "
                 "Spread of dots around the bar beyond the grey band = person x scanner interaction. "
                 "Red = GE MR750.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


_JIT = np.random.default_rng(0)


def rng_jitter(n: int) -> np.ndarray:
    return _JIT.uniform(-0.15, 0.15, n)


# ----------------------------------------------------------------------------- RQ4: segmenter vs image offsets

# Labels matched to the FastSurfer definitions used for the budget (contrast_offset_multi.py / simon_bone_vs_brain.py):
# hippocampus 17+53, amygdala 18+54, thalamus 10+49, cortex = cortical ribbon (3+42, or DKT parcels 1000-2999),
# white matter 2+41 (FastSurfer's deep segmentation has no separate corpus callosum label), lateral ventricles
# 4+5+43+44 (incl. inferior horns). Tools whose classes do not match these (Deep Atropos tissue classes, HD-BET and
# TotalSegmentator brain masks) are not compared; ANTsPyNet DKT has too few cases.
SEG_MATCH = {
    "synthseg": {"hippocampus": ["left hippocampus", "right hippocampus"],
                 "amygdala": ["left amygdala", "right amygdala"],
                 "thalamus": ["left thalamus", "right thalamus"],
                 "cortex": ["left cerebral cortex", "right cerebral cortex"],
                 "white_matter": ["left cerebral white matter", "right cerebral white matter"],
                 "lateral_ventricles": ["left lateral ventricle", "right lateral ventricle",
                                        "left inferior lateral ventricle", "right inferior lateral ventricle"]},
    "tigerbx": {"hippocampus": [17, 53], "amygdala": [18, 54], "thalamus": [10, 49], "cortex": [3, 42],
                "white_matter": [2, 41], "lateral_ventricles": [4, 5, 43, 44]},
    "brainchop_mindmap": {"hippocampus": ["Hippocampus"], "amygdala": ["Amygdala"], "thalamus": ["Thalamus"],
                          "cortex": ["Cerebral-Cortex"], "white_matter": ["Cerebral-White-Matter"],
                          "lateral_ventricles": ["Lateral-Ventricle", "Inferior-Lateral-Ventricle"]},
    "brainchop_mindsnap": {"hippocampus": ["Left-Hippocampus", "Right-Hippocampus"],
                           "amygdala": ["Left-Amygdala", "Right-Amygdala"],
                           "thalamus": ["Left-Thalamus-Proper*", "Right-Thalamus-Proper*"],
                           "cortex": "ctx-*",  # sum of all cortical parcels
                           "white_matter": ["Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter",
                                            "CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior",
                                            "CC_Anterior"],  # CC added back: FastSurfer counts it as WM
                           "lateral_ventricles": ["Left-Lateral-Ventricle", "Right-Lateral-Ventricle",
                                                  "Left-Inf-Lat-Vent", "Right-Inf-Lat-Vent"]},
}
SEG_FILES = {"tigerbx": "*_tseg.nii.gz", "brainchop_mindmap": "mindmap.nii.gz",
             "brainchop_mindsnap": "mindsnap.nii.gz"}
NOT_MATCHED = {"antspynet_atropos": "tissue classes (CSF, GM, WM, deep GM) do not match the six structures",
               "hdbet": "brain mask only; mask definitions differ between tools",
               "totalseg": "brain mask only (class 50); definition differs",
               "antspynet_dkt": "too few cases finished"}


def read_segextra(root: Path, model: str) -> pd.DataFrame:
    """Volumes (ml) of the six structures per finished case; cases without a DONE marker get no row."""
    import nibabel as nib

    rows = []
    names = None
    if model.startswith("brainchop_"):
        lab_list = json.loads((root / "labels" / f"{model}_colormap.json").read_text())["labels"]
        names = {n: i for i, n in enumerate(lab_list) if i > 0}
    for line in (root / "cases.tsv").read_text().splitlines():
        cid = line.split()[0]
        d = root / model / cid
        if not (d / "DONE").exists():
            continue
        row = {"case": cid}
        if model == "synthseg":
            v = pd.read_csv(d / "synthseg_vol.csv").iloc[0]
            for s_, labs in SEG_MATCH[model].items():
                row[s_] = float(sum(v[l] for l in labs)) / 1000  # SynthSeg writes mm3
        else:
            hits = sorted(d.glob(SEG_FILES[model]))
            if len(hits) != 1:
                raise FileNotFoundError(f"{d}: {len(hits)} files match {SEG_FILES[model]}")
            img = nib.load(hits[0])
            lab = np.asarray(img.dataobj).astype(np.int32)
            ids, counts = np.unique(lab[lab > 0], return_counts=True)
            cnt = dict(zip(ids.tolist(), counts.tolist()))
            vox_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000
            for s_, labs in SEG_MATCH[model].items():
                if labs == "ctx-*":
                    idx = [i for n, i in names.items() if n.startswith("ctx")]
                elif names is not None:
                    idx = [names[l] for l in labs]
                else:
                    idx = labs
                row[s_] = sum(cnt.get(i, 0) for i in idx) * vox_ml
        rows.append(row)
    out = pd.DataFrame(rows)
    sess, _, rot = out["case"].str.partition("_").T.values if len(out) else ([], [], [])
    out["session"], out["rotation"] = sess, rot
    out["method"] = model
    return out


def rq4_title(n_sessions: int) -> str:
    """Broken into lines by hand: one long suptitle is cut off at the figure edges."""
    return (f"PARTIAL (finished methods only). SIMON, {n_sessions} sessions on many scanners.\n"
            "Points on the diagonal = the session offset is the same for both segmenters (image or scanner); "
            "spread off the diagonal = segmenter-specific.")


def rq4(a: argparse.Namespace) -> None:
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    scans = pd.read_csv(a.scans, sep="\t")
    # the segextra longitudinal cases are run-1 images; a session with one run has a bare key
    fs = scans[(scans["dataset"] == "SIMON") & (scans["key"].str.endswith("_run-1") | ~scans["key"].str.contains("_run-"))].copy()
    fs = fs.assign(method="fastsurfer", rotation="")[["session", "rotation", "method", "scanner"] + STRUCTURES]
    other = pd.concat([read_segextra(a.segextra, m) for m in SEG_MATCH], ignore_index=True)
    long_ = other[other["rotation"] == ""].merge(fs[["session", "scanner"]], on="session", how="left")
    no_fs = sorted(long_.loc[long_["scanner"].isna(), "session"].unique())
    if no_fs:  # reported, not silently dropped
        print(f"sessions without a FastSurfer row in the scans table (left out of RQ4): {no_fs}")
        long_ = long_[~long_["session"].isin(no_fs)]
    sessions = sorted(long_["session"].unique())
    allm = pd.concat([fs[fs["session"].isin(sessions)], long_], ignore_index=True)
    allm.to_csv(a.out / "rq4_volumes_long.tsv", sep="\t", index=False, float_format="%.4f")
    counts = allm.groupby("method")["session"].nunique()
    methods = ["fastsurfer"] + [m for m in SEG_MATCH if m in counts.index]

    # log volumes, wide per structure: rows = session, cols = method
    fixed, pairs, offsets = [], [], {}
    for s_ in STRUCTURES:
        w = allm.pivot_table(index="session", columns="method", values=s_)[methods]
        lw = 100 * np.log(w)
        # (a) offset of each method against FastSurfer on the same session
        for m in methods[1:]:
            d = (lw[m] - lw["fastsurfer"]).dropna()
            bs = [d.sample(len(d), replace=True, random_state=rng.integers(1 << 31)).mean() for _ in range(a.n_boot)]
            fixed.append({"structure": s_, "method": m, "n_sessions": len(d),
                          "mean_offset_pct": d.mean(), "ci_lo": np.percentile(bs, 2.5),
                          "ci_hi": np.percentile(bs, 97.5), "sd_offset_across_sessions_pct": d.std(ddof=1)})
        # (b) per-session offsets within each method (from that method's own mean), correlated between methods
        off = lw - lw.mean()
        offsets[s_] = off
        for i, m1 in enumerate(methods):
            for m2 in methods[i + 1:]:
                pr = off[[m1, m2]].dropna()
                x, y = pr[m1].to_numpy(), pr[m2].to_numpy()
                rho = stats.spearmanr(x, y).statistic
                bs = []
                for _ in range(a.n_boot):
                    k = rng.integers(0, len(x), len(x))
                    bs.append(stats.spearmanr(x[k], y[k]).statistic)
                sd1, sd2 = x.std(ddof=1), y.std(ddof=1)
                pairs.append({"structure": s_, "method_a": m1, "method_b": m2, "n_sessions": len(x),
                              "spearman": rho, "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5),
                              "sd_a_pct": sd1, "sd_b_pct": sd2,
                              # shared part = covariance; method-specific part = half the variance of the difference
                              "sd_shared_pct": float(np.sqrt(max(np.cov(x, y)[0, 1], 0))),
                              "sd_method_specific_pct": float(np.sqrt(np.var(x - y, ddof=1) / 2))})
    fixed = pd.DataFrame(fixed)
    pairs = pd.DataFrame(pairs)
    fixed.to_csv(a.out / "rq4_fixed_offsets.tsv", sep="\t", index=False, float_format="%.3f")
    pairs.to_csv(a.out / "rq4_pair_correlations.tsv", sep="\t", index=False, float_format="%.3f")

    # rotation floor of each method: SD over r0/r1/r3/r5 within a session, RMS over sessions
    rot = other[other["rotation"] != ""]
    floor = []
    for (m, s_), g in rot.melt(id_vars=["method", "session", "rotation"], value_vars=STRUCTURES,
                               var_name="structure").groupby(["method", "structure"]):
        sd = g.groupby("session")["value"].apply(lambda v: (100 * np.log(v)).std(ddof=1))
        floor.append({"method": m, "structure": s_, "n_sessions": int(sd.notna().sum()),
                      "rms_rotation_sd_pct": float(np.sqrt(np.nanmean(sd ** 2)))})
    pd.DataFrame(floor).to_csv(a.out / "rq4_rotation_floor.tsv", sep="\t", index=False, float_format="%.3f")

    # sheet 1: each method's per-session offset against FastSurfer's, per structure
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    scanner_of = allm.drop_duplicates("session").set_index("session")["scanner"]
    marks = dict(zip(methods[1:], ["o", "s", "^", "D"]))
    colours = dict(zip(methods[1:], ["#2a78d6", "#1baf7a", "#eda100", "#e34948"]))
    for ax, s_ in zip(axes.flat, STRUCTURES):
        off = offsets[s_]
        for m in methods[1:]:
            pr = off[["fastsurfer", m]].dropna()
            r = pairs[(pairs.structure == s_) & (pairs.method_a == "fastsurfer") & (pairs.method_b == m)].iloc[0]
            ax.scatter(pr["fastsurfer"], pr[m], s=22, marker=marks[m], color=colours[m], alpha=0.8,
                       label=f"{m} (n {len(pr)}): rho {r.spearman:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]")
        lim = np.nanmax(np.abs(off.to_numpy())) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8)
        ax.axhline(0, color="0.85", lw=0.6)
        ax.axvline(0, color="0.85", lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(LABELS[s_])
        ax.set_xlabel("FastSurfer: session minus its own mean, %")
        ax.set_ylabel("other method: session minus its own mean, %")
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.suptitle(rq4_title(len(sessions)), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out / "rq4_scatter_vs_fastsurfer.png", dpi=110)
    plt.close(fig)
    (a.out / "rq4_config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(a).items()} | {"status": "PARTIAL", "methods_used": methods, "sessions_without_fastsurfer": no_fs,
                                                   "sessions_per_method": counts.to_dict(),
                                                   "not_matched": NOT_MATCHED}, indent=2))
    print(fixed.round(2).to_string())
    print(pairs.round(2).to_string())


# ----------------------------------------------------------------------------- main

def main_rq4() -> None:
    ap = argparse.ArgumentParser(description="RQ4: segmenter offsets vs image offsets on SIMON (partial)")
    ap.add_argument("rq4")
    for x in ["segextra", "scans", "out"]:
        ap.add_argument(f"--{x}", required=True, type=Path)
    ap.add_argument("--n-boot", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    rq4(ap.parse_args())


def main() -> None:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "rq4":
        main_rq4()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ["onharmony", "srpbs", "scans", "mrart", "out"]:
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--n-boot", required=True, type=int)
    ap.add_argument("--n-boot-vc", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--srpbs-expected-scans", required=True, type=int,
                    help="SRPBS scans after the identical-image rule (95 for the paper); a different count stops")
    ap.add_argument("--srpbs-flagged", required=True, nargs="*", metavar="PERSON:SITE",
                    help="scans seen as implausible outliers; reported as a sensitivity variant without them")
    ap.add_argument("--skip-vc", action="store_true", help="part 1 only")
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    onh = load_contrast_volumes(a.onharmony)
    sets: dict[str, tuple[pd.DataFrame, str]] = {}
    for k, v in onharmony_sets(onh).items():
        sets[k] = (v, "people")
        if "scanner offsets" in k:
            for k2, v2 in split_scanner_offsets(v, k.replace("scanner offsets, ", "")).items():
                sets[k2] = (v2, "scanners" if k2.endswith("means") else "people")
    srp = srpbs_set(load_srpbs_scan_set(a.srpbs, a.srpbs_expected_scans, set()))
    sets["SRPBS site offsets, 11 sites"] = (srp, "people")
    for k2, v2 in split_scanner_offsets(srp, "SRPBS").items():
        sets[k2] = (v2, "sites" if k2.endswith("means") else "people")
    if a.srpbs_flagged:
        flagged = {tuple(x.split(":")) for x in a.srpbs_flagged}
        raw = pd.read_csv(a.srpbs, sep="	")
        _, n_all = ii.drop_identical_images(raw, ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
        hit = raw.apply(lambda r: (r["person"], r["group"]) in flagged, axis=1)
        _, n_flag = ii.drop_identical_images(raw[~hit], ii.IDENTITY_COLUMNS, ii.IDENTITY_DECIMALS)
        sets["SRPBS site offsets, without flagged"] = (
            srpbs_set(load_srpbs_scan_set(a.srpbs, n_flag["kept"], flagged)), "people")
        print(f"SRPBS without flagged: {n_flag['kept']} scans (all: {n_all['kept']})", flush=True)
    scans = pd.read_csv(a.scans, sep="\t")
    for k, v in one_person_sets(scans).items():
        sets[k] = (v, "scanner models" if "means" in k else "sessions")
    for k, v in mrart_sets(a.mrart).items():
        sets[k] = (v, "people")

    results, tables, offsets = {}, [], []
    for k, (df, unit_word) in sets.items():
        res = cluster_bootstrap_spearman(df, a.n_boot, rng)
        results[k] = res
        tables.append(pairs_table(k, res))
        slug = "".join(ch if ch.isalnum() else "_" for ch in k).strip("_").lower()
        scatter_sheet(k, df, res, unit_word, a.out / f"scatter_{slug}.png")
        offsets.append(df.assign(set=k)[["set", "unit", "colour"] + STRUCTURES])
        print(f"[part1] {k}: {res['n_rows']} rows, {res['n_units']} units", flush=True)
    pd.concat(tables).to_csv(a.out / "structure_correlations.tsv", sep="\t", index=False, float_format="%.4f")
    pd.concat(offsets).to_csv(a.out / "offsets_long.tsv", sep="\t", index=False, float_format="%.4f")
    heatmap_sheet(results, a.out / "heatmap_all_sources.png")
    interaction_sheet(onh, a.out / "onharmony_person_by_scanner.png")

    if not a.skip_vc:
        vc = variance_components(onh, a.n_boot_vc, rng)
        vc.to_csv(a.out / "onharmony_variance_components.tsv", sep="\t", index=False, float_format="%.4f")
        print(vc.pivot_table(index=["set", "structure"], columns="component", values="sd_pct").round(2))

    (a.out / "run_config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(a).items()} | {"srpbs_scan_rule": "identical_images.drop_identical_images",
                                                   "identity_columns": ii.IDENTITY_COLUMNS,
                                                   "identity_decimals": ii.IDENTITY_DECIMALS,
                                                   "ge_mr750_group": GE_MR750,
                                                   "dropped_failed_segmentations": (
                                                       drop_failed(scans)[1][["dataset", "session"]]
                                                       .astype(str).to_dict("records")),
                                                   "myconnectome": "Skyra sessions only"}, indent=2))


if __name__ == "__main__":
    main()
