"""Main figure 3 of the error-budget paper: which volume errors move together, and do variances add up.

(a) Spearman correlation of per-scan errors between six structures, one matrix per error source.
(b) Preregistration 2.3, secondary leave-one-dataset-out test (descriptive): within-person SD across scanners
    observed on a dataset against sqrt(device variance + repeatability variance) estimated on other datasets.

    python budget_fig3_correlation.py --onharmony <tsv> --srpbs <tsv> --scans <tsv> --simon <scans_merged.tsv>
        --mrart <change_long.tsv> --out <dir> --n-boot <int> --n-boot-vc <int> --seed <int>
        --srpbs-expected-scans <int, 95 for the paper>

SRPBS scans pass the identical-image rule of identical_images.py (via budget_covariance.load_srpbs_scan_set),
the same rule as Table 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import budget_covariance as cov  # noqa: E402  (sets the BLAS thread count before numpy loads)
import budget_sources_v2 as src  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

S = cov.STRUCTURES
NAME = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus", "cortex": "Cortex",
        "white_matter": "White matter", "lateral_ventricles": "Ventricles"}
SHORT = {"hippocampus": "Hip", "amygdala": "Amy", "thalamus": "Tha", "cortex": "Ctx",
         "white_matter": "WM", "lateral_ventricles": "Vent"}
INK, MUTED, BLUE = "#0b0b0b", "#52514e", "#2a78d6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#a8261f"])


def quadrature(*variances: float) -> float:
    return float(np.sqrt(sum(variances)))


def inside(observed: float, lo: float, hi: float) -> str:
    return "above" if observed > hi else "below" if observed < lo else "inside"


def repeat_variances(scans: pd.DataFrame, simon: pd.DataFrame, onh: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Repeatability variance (percent^2) per structure and source dataset."""
    out = {"MyConnectome": {}, "SIMON": {}, "ON-Harmony": {}}
    myc = scans[(scans["dataset"] == "MyConnectome") & (scans["scanner"] == "Skyra")]
    myc, _ = cov.drop_failed(myc)
    ok = simon[simon["ok"].astype(bool)]
    for s in S:
        out["MyConnectome"][s] = src.protocol_split(100 * np.log(myc[s]), myc["voxel_mm"])[0] ** 2
        out["SIMON"][s] = src.pooled_within(ok, "session", f"{s}_ml")[0] ** 2
        out["ON-Harmony"][s] = cov.fit_vc(onh, s, True)[0]["residual"]
    return out


def components(d: pd.DataFrame, s: str, interaction: bool) -> tuple[float, float]:
    """(device variance, observed within-person variance across scanners)."""
    c, _ = cov.fit_vc(d, s, interaction)
    return c["scanner"], c["scanner"] + c["ps"] + c["residual"]


def resample_people(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    people = d["person"].unique()
    pick = rng.choice(people, len(people), replace=True)
    return pd.concat([d[d["person"] == p].assign(person=f"b{k}") for k, p in enumerate(pick)])


def boot_components(job: tuple) -> np.ndarray:
    """(n_boot, 2) bootstrap over people of components() for one dataset and structure."""
    d, s, interaction, n_boot, seed = job
    rng = np.random.default_rng(seed)
    return np.array([components(resample_people(d, rng), s, interaction) for _ in range(n_boot)])


def closure(onh: pd.DataFrame, srp: pd.DataFrame, rep: dict, n_boot: int, seed: int) -> pd.DataFrame:
    data = {"ON-Harmony": (onh, True), "SRPBS": (srp, False),
            "ON-Harmony without GE MR750": (onh[onh["group"] != cov.GE_MR750], True)}
    # target, device-component source (a different dataset), variant
    tests = [("ON-Harmony", "SRPBS", "primary"), ("SRPBS", "ON-Harmony", "primary"),
             ("ON-Harmony without GE MR750", "SRPBS", "without MR750"),
             ("SRPBS", "ON-Harmony without GE MR750", "without MR750")]
    keys = [(k, s) for k in data for s in S]
    jobs = [(data[k][0], s, data[k][1], n_boot, [seed, i]) for i, (k, s) in enumerate(keys)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        boots = {}
        for key, b in zip(keys, pool.map(boot_components, jobs)):
            boots[key] = b
            print(f"bootstrap {len(boots)}/{len(keys)} done: {key[0]}, {key[1]}", flush=True)
    rows = []
    for target, source, variant in tests:
        d_t, int_t = data[target]
        d_s, int_s = data[source]
        others = [k for k in rep if not target.startswith(k)]
        for s in S:
            device = components(d_s, s, int_s)[0]
            observed = quadrature(components(d_t, s, int_t)[1])
            r = float(np.mean([rep[k][s] for k in others]))
            lo, hi = np.percentile(np.sqrt(boots[(source, s)][:, 0] + r), [2.5, 97.5])
            obs_lo, obs_hi = np.percentile(np.sqrt(boots[(target, s)][:, 1]), [2.5, 97.5])
            pred = quadrature(device, r)
            single = [quadrature(device, rep[k][s]) for k in others]
            rows.append({"variant": variant, "target": target, "device_from": source,
                         "repeat_from": "+".join(others), "structure": s, "device_sd": np.sqrt(device),
                         "repeat_sd": np.sqrt(r), "predicted_sd": pred, "pred_lo": lo, "pred_hi": hi,
                         "pred_min_single_repeat": min(single), "pred_max_single_repeat": max(single),
                         "observed_sd": observed, "obs_lo": obs_lo, "obs_hi": obs_hi,
                         "observed_vs_interval": inside(observed, lo, hi)})
            print(f"{variant:14s} {target:28s} {s:20s} pred {pred:.2f} [{lo:.2f}, {hi:.2f}] obs {observed:.2f}",
                  flush=True)
    return pd.DataFrame(rows)


def figure(mats: dict[str, dict], clos: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#b5b4ae",
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(11, 6.8))
    top = fig.add_gridspec(1, 4, left=0.085, right=0.915, top=0.9, bottom=0.57, wspace=0.08)
    bot = fig.add_gridspec(1, 3, left=0.085, right=0.915, top=0.40, bottom=0.075, wspace=0.28)
    for k, (title, res) in enumerate(mats.items()):
        ax = fig.add_subplot(top[0, k])
        m = np.where(np.tril(np.ones((6, 6)), -1) > 0, res["rho"], np.nan)[1:, :5]
        im = ax.imshow(m, cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(5):
            for j in range(i + 1):
                sure = res["lo"][i + 1, j] > 0 or res["hi"][i + 1, j] < 0
                ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(m[i, j]) > 0.55 else INK, fontweight="bold" if sure else "normal")
        ax.set_xticks(range(5), [SHORT[s] for s in S[:5]])
        ax.set_yticks(range(5), [NAME[s] for s in S[1:]] if k == 0 else [""] * 5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{title}\n{res['n_rows']} scans, {res['n_units']} people", fontsize=9)
    cax = fig.add_axes([0.93, 0.6, 0.011, 0.27])
    fig.colorbar(im, cax=cax, label="Spearman correlation")
    prim = clos[clos["variant"] == "primary"]
    lim = float(np.ceil(prim[["observed_sd", "pred_hi"]].to_numpy().max() + 0.5))
    for k, (target, source) in enumerate([("ON-Harmony", "SRPBS"), ("SRPBS", "ON-Harmony")]):
        ax = fig.add_subplot(bot[0, k])
        t = prim[prim["target"] == target]
        ax.plot([0, lim], [0, lim], color="#b5b4ae", lw=1)
        ax.errorbar(t["predicted_sd"], t["observed_sd"],
                    xerr=[t["predicted_sd"] - t["pred_lo"], t["pred_hi"] - t["predicted_sd"]],
                    fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.4, capsize=0, mec="white", mew=0.8)
        for r in t.itertuples():
            ax.annotate(SHORT[r.structure], (r.predicted_sd, r.observed_sd), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color=INK)
        ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"Observed on {target}\n(scanner part from {source})", fontsize=9)
        ax.set_xlabel("Predicted SD, %")
        if k == 0:
            ax.set_ylabel("Observed SD, %")
    ax = fig.add_subplot(bot[0, 2])
    ax.plot([0, lim], [0, lim], color="#b5b4ae", lw=1)
    ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal", xlabel="Predicted SD, %")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Held-out phantom travelers (THP)\npreregistered test, hippocampus", fontsize=9)
    ax.text(0.5 * lim, 0.62 * lim, "result pending", ha="center", color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none"})
    fig.text(0.012, 0.975, "a  Errors of different structures move together", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.485, "b  Do separately measured variances add up to the error on another dataset?",
             fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("onharmony", "srpbs", "scans", "simon", "mrart", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    for k in ("n-boot", "n-boot-vc", "seed", "srpbs-expected-scans"):
        ap.add_argument(f"--{k}", required=True, type=int)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    onh = cov.load_contrast_volumes(a.onharmony)
    srp = cov.load_srpbs_scan_set(a.srpbs, a.srpbs_expected_scans, set())
    oh = cov.onharmony_sets(onh)
    sets = {"Repeat, same scanner\n(ON-Harmony)": oh["ON-Harmony repeats (same scanner)"],
            "Scanner change\n(ON-Harmony, 8 scanners)": oh["ON-Harmony scanner offsets, all 8 scanners"],
            "Site change\n(SRPBS, 11 sites)": cov.srpbs_set(srp),
            "Head motion\n(MR-ART)": cov.mrart_sets(a.mrart)["MR-ART motion, without visibly broken"]}
    mats = {k: cov.cluster_bootstrap_spearman(v, a.n_boot, rng) for k, v in sets.items()}
    pd.concat([cov.pairs_table(k.replace("\n", " "), v) for k, v in mats.items()]).to_csv(
        a.out / "fig3a_correlations.tsv", sep="\t", index=False, float_format="%.4f")
    scans = pd.read_csv(a.scans, sep="\t")
    rep = repeat_variances(scans, pd.read_csv(a.simon, sep="\t"), onh)
    pd.DataFrame(rep).apply(np.sqrt).to_csv(a.out / "fig3b_repeat_sd.tsv", sep="\t", float_format="%.4f")
    clos = closure(onh, srp, rep, a.n_boot_vc, a.seed)
    clos.to_csv(a.out / "fig3b_closure.tsv", sep="\t", index=False, float_format="%.4f")
    figure(mats, clos, a.out / "figure3_error_correlation.png")
    (a.out / "run_config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(a).items()} | {"srpbs_scan_rule": "identical_images.drop_identical_images",
                                                   "identity_columns": cov.ii.IDENTITY_COLUMNS,
                                                   "identity_decimals": cov.ii.IDENTITY_DECIMALS}, indent=2))


if __name__ == "__main__":
    main()
