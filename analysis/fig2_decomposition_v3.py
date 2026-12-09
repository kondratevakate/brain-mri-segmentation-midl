"""Figure 2 v3 (RQ4, image or segmenter) on SIMON: two-way decomposition of the session effect.

Usage (all arguments required):
  v3b: python -I fig2_decomposition_v3.py <fig2_v2_per_session.tsv> <fig2_v2_plotted_values.tsv>
                                         <simon_manifest.csv> <out_dir> <seed> <n_boot>
  v3c: python -I fig2_decomposition_v3.py v3c <fig2_v2_per_session.tsv> <fig2_v2_plotted_values.tsv>
                                         <simon_manifest.csv> <volumes_long.tsv> <out_dir> <seed> <n_boot>
  v3c-paper: same arguments as v3c; same numbers and TSVs, print-size figure (6.3 x 3.0 in, PNG + PDF).

v3c layout (Kate, 2026-12-08): panel a shows the hippocampus (the paper's anchor structure, Figure 1) as
distributions per session: a wide grey box of the reference segmenters' volumes, each centred on its own
mean; the orange all-segmenter mean; a narrow inner box of the test-time spread of single segmenters, from
the 4 copies of each image rotated by 0, 1, 3 and 5 degrees (r0, r1, r3, r5 in volumes_long.tsv; FS 7.4 has
no copies). Panel b is the v3b panel b.

v3b layout (Kate, 2026-12-08, option A): panel a shows one structure as it is (one line per segmenter,
the all-segmenter mean in orange); panel b gives the image share of the session variance per structure.
The v3 SD panel is still written as a separate file. v3 layout: one panel, structures on the y axis, and per structure three SDs in %:
  1. shared session SD: the part of the session-to-session change that all reference segmenters see alike
     ("image"; on one person scanner and 17 years of ageing cannot be separated);
  2. method x session SD: how much the session effect differs between segmenters ("segmenter");
  3. rotation floor: median over the reference methods of the v2 rotation floor (FS 7.4 has none).

Estimator, per structure, reference methods only (`in_reference` in the v2 plotted values), sessions where
every reference method has a volume (complete block):
  y[s, m] = 100 * ln(volume); remove each method's mean over sessions; c[s] = mean over methods (row mean);
  e[s, m] = residual after removing c[s]; residual variance s2e = sum(e^2) / ((n - 1)(k - 1));
  shared variance = var(c, ddof=1) - s2e / k (truncated at 0); method x session SD = sqrt(s2e).
Bootstrap 95 % percentile intervals resample sessions with replacement.
A sensitivity variant drops methods that miss a session (FS 7.4 misses ses-042) and keeps all sessions.
Inputs are read only; refuses to overwrite existing outputs.
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
C_SHARED, C_MXS, C_ROT = "#c2410c", "#6a4ce2", "#191919"
STRUCTURES = [
    ("tiv", "Intracranial volume"),
    ("brain_tissue", "Brain without CSF"),
    ("cerebral_wm", "Cerebral white matter"),
    ("cortex", "Cortex"),
    ("hippocampus", "Hippocampus"),
    ("amygdala", "Amygdala"),
    ("thalamus", "Thalamus"),
    ("lat_ventricles", "Lateral ventricles"),
    ("csf_ext", "CSF outside the brain"),
]
EXAMPLE = "thalamus"  # v3b example structure (picked as the extreme case)
EXAMPLE_V3C = "hippocampus"  # v3c: the anchor structure of Figure 1
OUT_FILES = ["fig2_v3b.png", "fig2_v3b_sd_panel.png", "fig2_v3b_plotted_values.tsv",
             "fig2_v3b_example_per_session.tsv", "run_config_v3b.json"]


def decompose(y: np.ndarray) -> tuple[float, float, float]:
    """Two-way decomposition of an n sessions x k methods array of 100*ln(volume).

    Returns (shared session SD, method x session SD, uncorrected SD of the row means)."""
    n, k = y.shape
    if n < 3 or k < 2:
        raise ValueError(f"need at least 3 sessions and 2 methods, got {n} x {k}")
    if not np.isfinite(y).all():
        raise ValueError("decompose needs a complete block (no missing volumes)")
    r = y - y.mean(axis=0, keepdims=True)
    c = r.mean(axis=1)
    e = r - c[:, None]
    s2e = float((e ** 2).sum() / ((n - 1) * (k - 1)))
    var_c = float(c.var(ddof=1))
    return float(np.sqrt(max(var_c - s2e / k, 0.0))), float(np.sqrt(s2e)), float(np.sqrt(var_c))


def bootstrap(y: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """Percentile 95 % intervals over sessions for (shared SD, method x session SD, image share of variance);
    shape (3, 2)."""
    n = y.shape[0]
    draws = np.array([decompose(y[rng.integers(0, n, n)])[:2] for _ in range(n_boot)])
    share = draws[:, 0] ** 2 / np.maximum(draws[:, 0] ** 2 + draws[:, 1] ** 2, 1e-12)
    return np.percentile(np.column_stack([draws, share]), [2.5, 97.5], axis=0).T


def block(ps: pd.DataFrame, methods: list, complete_sessions: bool) -> pd.DataFrame:
    """Sessions x methods table of 100*ln(ml); either complete sessions or methods present in every session."""
    w = ps[ps.method.isin(methods)].pivot(index="session", columns="method", values="ml")
    w = w.dropna(axis=0) if complete_sessions else w.dropna(axis=1)
    return 100 * np.log(w)


def summarise(ps: pd.DataFrame, pv: pd.DataFrame, seed: int, n_boot: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for key, title in STRUCTURES:
        ref = pv[(pv.structure == key) & (pv.in_reference.astype(str) == "True")]
        methods = sorted(ref.method)
        if len(methods) < 2:
            raise ValueError(f"{key}: fewer than 2 reference methods")
        sub = ps[ps.structure == key]
        w = block(sub, methods, complete_sessions=True)
        shared, mxs, raw = decompose(w.to_numpy())
        ci = bootstrap(w.to_numpy(), rng, n_boot)
        w_alt = block(sub, methods, complete_sessions=False)
        alt = decompose(w_alt.to_numpy())
        rot = pd.to_numeric(ref.rotation_floor_pct, errors="coerce").dropna()
        rows.append({
            "structure": key, "display_name": title, "n_sessions": w.shape[0], "k_methods": w.shape[1],
            "methods": ",".join(w.columns), "sessions_dropped": ",".join(sorted(set(sub.session) - set(w.index))),
            "shared_sd_pct": shared, "shared_ci_lo": ci[0, 0], "shared_ci_hi": ci[0, 1],
            "mxs_sd_pct": mxs, "mxs_ci_lo": ci[1, 0], "mxs_ci_hi": ci[1, 1],
            "shared_share_of_variance": shared ** 2 / (shared ** 2 + mxs ** 2),
            "share_ci_lo": ci[2, 0], "share_ci_hi": ci[2, 1],
            "row_mean_sd_uncorrected_pct": raw,
            "rotation_floor_median_pct": float(rot.median()), "rotation_floor_n_methods": int(rot.size),
            "sens_n_sessions": w_alt.shape[0], "sens_k_methods": w_alt.shape[1],
            "sens_shared_sd_pct": alt[0], "sens_mxs_sd_pct": alt[1],
        })
    return pd.DataFrame(rows)


def figure(summ: pd.DataFrame, path: Path) -> None:
    n = len(summ)
    fig, ax = plt.subplots(figsize=(7.2, 0.52 * n + 1.5))
    ys = np.arange(n)[::-1]
    off = 0.17
    xmax = float(np.ceil(max(summ.shared_ci_hi.max(), summ.mxs_ci_hi.max()) + 0.5))
    for y, (_, r) in zip(ys, summ.iterrows()):
        ax.axhspan(y - 0.5, y + 0.5, color="#f4f4f4" if y % 2 else "white", zorder=0, lw=0)
        for dy, col, mk, v, lo, hi in [(off, C_SHARED, "o", r.shared_sd_pct, r.shared_ci_lo, r.shared_ci_hi),
                                       (-off, C_MXS, "s", r.mxs_sd_pct, r.mxs_ci_lo, r.mxs_ci_hi)]:
            ax.plot([lo, hi], [y + dy] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(v, y + dy, marker=mk, ms=8, color=col, mec="white", mew=1.2, zorder=3)
        ax.plot(r.rotation_floor_median_pct, y, marker="|", ms=16, mew=2.2, color=C_ROT, zorder=4)
        ax.text(xmax + 0.15, y, f"{100 * r.shared_share_of_variance:.0f} %", va="center", ha="left",
                fontsize=9, color=TEXT)
    ax.text(xmax + 0.15, n - 0.35, "image share\nof variance", va="bottom", ha="left", fontsize=8.5, color=TEXT2)
    ax.set_yticks(ys, [f"{t}  (k={k})" for t, k in zip(summ.display_name, summ.k_methods)], fontsize=9.5,
                  color=TEXT)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlabel("SD over sessions, % (100 x ln volume)", fontsize=9.5, color=TEXT)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=TEXT2, labelsize=9)
    handles = [Line2D([], [], color=C_SHARED, marker="o", lw=2, ms=7, mec="white",
                      label="Shared by all segmenters (image: scanner + ageing)"),
               Line2D([], [], color=C_MXS, marker="s", lw=2, ms=7, mec="white",
                      label="Differs between segmenters (method x session)"),
               Line2D([], [], color=C_ROT, marker="|", lw=0, ms=12, mew=2,
                      label="Rotation floor (median over segmenters)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, frameon=False,
              fontsize=8.5, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def example_table(ps: pd.DataFrame, pv: pd.DataFrame, key: str) -> pd.DataFrame:
    """Sessions x methods of the example structure, each method centred on its own mean (100*ln units),
    plus the row mean (`all_methods_mean`, the shared part) in the last column."""
    ref = pv[(pv.structure == key) & (pv.in_reference.astype(str) == "True")]
    w = block(ps[ps.structure == key], sorted(ref.method), complete_sessions=True)
    r = w - w.mean(axis=0)
    r["all_methods_mean"] = r.mean(axis=1)
    return r


def session_labels(manifest: str, sessions: list) -> list:
    """'<year> <scanner model>' per session from the dataset manifest (run 1)."""
    m = pd.read_csv(manifest, encoding="utf-8-sig")
    m = m[m.run.astype(str) == "1"].copy()
    m["session"] = "ses-" + m.session_id.astype(int).astype(str).str.zfill(3)
    m = m.set_index("session")
    missing = [s for s in sessions if s not in m.index]
    if missing:
        raise ValueError(f"sessions missing from manifest: {missing}")
    return [f"{str(m.at[s, 'acquisition_date'])[:4]} {str(m.at[s, 'man_model_name']).replace('_', ' ')}"
            for s in sessions]


def figure_a(summ: pd.DataFrame, ex: pd.DataFrame, labels: list, path: Path) -> None:
    """Left: example structure, one grey line per segmenter and the all-segmenter mean in orange.
    Right: image share of the session variance per structure, with its bootstrap interval."""
    fig = plt.figure(figsize=(12.5, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(ex))
    meths = [c for c in ex.columns if c != "all_methods_mean"]
    for m in meths:
        ax.plot(x, ex[m], color="#9a9a9a", lw=1.1, zorder=2)
    ax.plot(x, ex["all_methods_mean"], color=C_SHARED, lw=3.2, marker="o", ms=7, mec="white", zorder=4)
    ax.axhline(0, color=TEXT2, lw=0.6, zorder=1)
    ax.set_xticks(x, labels, fontsize=8, color=TEXT, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Volume vs the segmenter's own mean, %", fontsize=9.5, color=TEXT)
    ttl = summ.set_index("structure").loc[EXAMPLE]
    ax.set_title(f"a  {ttl.display_name}: {len(meths)} segmenters on the same {len(ex)} scans",
                 loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=22)
    xr = len(ex) - 0.55
    ax.text(xr, ex["all_methods_mean"].iloc[-1], "orange = average of\nall segmenters: the\nchange the scan brings",
            fontsize=8.5, color=C_SHARED, ha="left", va="center")
    ax.text(xr, ex.values.min(), "grey = one line per\nsegmenter: the spread\naround orange is the\nsegmenter's own part",
            fontsize=8.5, color=TEXT2, ha="left", va="bottom")
    ax.set_xlim(-0.4, len(ex) + 1.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=9)

    bx = fig.add_subplot(gs[1])
    n = len(summ)
    ys = np.arange(n)[::-1]
    for y, (_, r) in zip(ys, summ.iterrows()):
        s = 100 * r.shared_share_of_variance
        bx.barh(y, s, color=C_SHARED, height=0.62, zorder=2)
        bx.barh(y, 100 - s, left=s, color=C_MXS, height=0.62, zorder=2)
        yc = y - 0.42
        bx.plot([100 * r.share_ci_lo, 100 * r.share_ci_hi], [yc, yc], color=TEXT, lw=1.2, zorder=3)
        bx.plot([s], [yc], marker="|", ms=7, mew=1.5, color=TEXT, zorder=3)
        bx.text(2, y, f"{s:.0f} %", va="center", ha="left", fontsize=9, color="white", fontweight="bold", zorder=4)
        bx.text(98, y, f"{100 - s:.0f} %", va="center", ha="right", fontsize=9, color="white", fontweight="bold",
                zorder=4)
    names = [f"{t} (k={k})" for t, k in zip(summ.display_name, summ.k_methods)]
    bx.set_yticks(ys, names, fontsize=9.5, color=TEXT)
    for lab, key in zip(bx.get_yticklabels(), summ.structure):
        if key == EXAMPLE:
            lab.set_fontweight("bold")
    bx.axvline(50, color="white", lw=1, ls=(0, (2, 2)), zorder=3)
    bx.set_xlim(0, 100)
    bx.set_ylim(-0.8, n - 0.25)
    bx.set_xlabel("Share of the session-to-session variance, %\n(black line: 95 % bootstrap interval)",
                  fontsize=9.5, color=TEXT)
    bx.set_title("b  Whose change is it?", loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=22)
    bx.text(0, n - 0.3, "the scan (shared by all segmenters)", color=C_SHARED, fontsize=9, ha="left", va="bottom")
    bx.text(100, n - 0.3, "the segmenter", color=C_MXS, fontsize=9, ha="right", va="bottom")
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.tick_params(axis="x", colors=TEXT2, labelsize=9)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.21)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(per_session: str, plotted: str, manifest: str, out: str, seed: str, n_boot: str) -> None:
    out = Path(out)
    if any((out / f).exists() for f in OUT_FILES):
        raise SystemExit(f"refusing to overwrite outputs in {out}")
    out.mkdir(parents=True, exist_ok=True)
    ps = pd.read_csv(per_session, sep="\t")
    pv = pd.read_csv(plotted, sep="\t")
    summ = summarise(ps, pv, int(seed), int(n_boot))
    ex = example_table(ps, pv, EXAMPLE)
    labels = session_labels(manifest, list(ex.index))
    summ.to_csv(out / OUT_FILES[2], sep="\t", index=False, float_format="%.4f")
    ex.to_csv(out / OUT_FILES[3], sep="\t", float_format="%.4f")
    figure_a(summ, ex, labels, out / OUT_FILES[0])
    figure(summ, out / OUT_FILES[1])
    (out / OUT_FILES[4]).write_text(json.dumps(
        {"per_session": Path(per_session).name, "plotted_values": Path(plotted).name,
         "manifest": Path(manifest).name, "example_structure": EXAMPLE, "seed": int(seed),
         "n_boot": int(n_boot), "estimator": "two-way decomposition of 100*ln(ml), reference methods, "
         "complete sessions; shared var = var(row means) - s2e/k"}, indent=2))
    print(summ[["structure", "n_sessions", "k_methods", "shared_sd_pct", "mxs_sd_pct", "shared_share_of_variance",
                "share_ci_lo", "share_ci_hi"]].round(2).to_string())


TTA_COPIES = ("r0", "r1", "r3", "r5")
OUT_FILES_V3C = ["fig2_v3c.png", "fig2_v3c_plotted_values.tsv", "fig2_v3c_example_per_session.tsv",
                 "fig2_v3c_tta_per_copy.tsv", "fig2_v3c_tta_per_session.tsv", "run_config_v3c.json"]
C_TTA = "#1d4ed8"


def tta_deviations(vol: pd.DataFrame, structure: str, methods: list, sessions: list) -> pd.DataFrame:
    """Test-time spread of single segmenters: per (method, session) the deviation of each rotated copy's
    100*ln(ml) from the mean over the copies of that image. Only methods with all 4 copies on every
    session enter; others (FS 7.4, no copies) are left out and listed by the caller."""
    q = vol[(vol.measure == structure) & vol.image.isin(TTA_COPIES) & vol.method.isin(methods)
            & vol.session.isin(sessions)].copy()
    if (q.ml <= 0).any():
        raise ValueError(f"{structure}: non-positive volume in the rotated copies")
    q["y"] = 100 * np.log(q.ml)
    n = q.groupby("method").apply(lambda g: g.groupby("session").image.nunique().reindex(sessions).fillna(0).min(),
                                  include_groups=False)
    full = sorted(n[n == len(TTA_COPIES)].index)
    q = q[q.method.isin(full)]
    if q.duplicated(["method", "session", "image"]).any():
        raise ValueError(f"{structure}: duplicate rotated copies")
    q["dev"] = q.y - q.groupby(["method", "session"]).y.transform("mean")
    return q[["method", "session", "image", "ml", "dev"]].sort_values(["session", "method", "image"])


def check_r0_matches(ps: pd.DataFrame, tta: pd.DataFrame, structure: str, tol: float = 1e-3) -> None:
    """The panel-a volumes (v2, r0 copy) and the TTA r0 copy must be the same segmentation."""
    a = ps[ps.structure == structure].set_index(["method", "session"]).ml
    b = tta[tta.image == "r0"].set_index(["method", "session"]).ml
    j = pd.concat([a, b], axis=1, keys=["v2", "r0"], join="inner")
    if j.empty or (j.v2 - j.r0).abs().max() > tol:
        raise ValueError(f"{structure}: v2 per-session volumes differ from the r0 copies")


def box_stats(v: np.ndarray) -> dict:
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "min": float(v.min()), "q1": float(q1), "median": float(med), "q3": float(q3),
            "max": float(v.max())}


def figure_v3c(summ: pd.DataFrame, ex: pd.DataFrame, tta_s: pd.DataFrame, labels: list, n_tta_methods: int,
               example: str, path: Path) -> None:
    """a: per session, grey box + dots of the centred segmenter volumes, orange mean, inner blue box of the
    pooled TTA deviations placed on the mean. b: v3b panel b."""
    fig = plt.figure(figsize=(13.0, 5.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    meths = [c for c in ex.columns if c != "all_methods_mean"]
    x = np.arange(len(ex))
    jit = np.linspace(-0.2, 0.2, len(meths))
    for i, (ses, row) in enumerate(ex.iterrows()):
        v = row[meths].to_numpy(float)
        b = box_stats(v)
        ax.plot([i, i], [b["min"], b["max"]], color="#b3b3b3", lw=1.2, zorder=1, solid_capstyle="round")
        ax.add_patch(plt.Rectangle((i - 0.3, b["q1"]), 0.6, b["q3"] - b["q1"], fc="#e6e6e6", ec="#b3b3b3",
                                   lw=0.8, zorder=1))
        ax.scatter(i + jit, np.sort(v), s=13, color="#8c8c8c", zorder=2, lw=0)
        t = tta_s.loc[ses]
        m = row["all_methods_mean"]
        ax.plot([i - 0.3, i + 0.3], [m, m], color=C_SHARED, lw=3.0, zorder=3, solid_capstyle="butt")
        ax.plot([i, i], [m + t["min"], m + t["max"]], color=C_TTA, lw=1.4, zorder=5)
        ax.add_patch(plt.Rectangle((i - 0.08, m + t["q1"]), 0.16, t["q3"] - t["q1"], fc=C_TTA, ec="white",
                                   lw=0.8, zorder=6))
    ax.plot(x, ex["all_methods_mean"], color=C_SHARED, lw=1.4, zorder=2, alpha=0.8)
    ax.axhline(0, color=TEXT2, lw=0.6, zorder=0)
    ax.set_xticks(x, labels, fontsize=8, color=TEXT, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Volume vs the segmenter's own mean, %", fontsize=9.5, color=TEXT)
    ttl = summ.set_index("structure").loc[example]
    ax.set_title(f"a  {ttl.display_name} (left + right): {len(meths)} segmenters on the same {len(ex)} scans",
                 loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=22)
    xr = len(ex) - 0.5
    ax.text(xr, ex["all_methods_mean"].iloc[-1] - 0.6, "orange = average of all\nsegmenters: the change\nthe scan brings",
            fontsize=8.3, color=C_SHARED, ha="left", va="top")
    ax.text(xr, ex[meths].values.min(), "grey = the segmenters\n(dots; box 25-75 %,\nline min-max): the\n"
            "segmenter's own part", fontsize=8.3, color=TEXT2, ha="left", va="bottom")
    ax.text(xr, ex[meths].values.max() + 0.8, f"blue = test-time spread\nof one segmenter: only\n4 rotated copies (0-5 deg),\n"
            f"{n_tta_methods} segmenters pooled\n(box 25-75 %, line min-max)", fontsize=8.3, color=C_TTA, ha="left", va="top")
    ax.set_xlim(-0.5, len(ex) + 2.1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=9)

    bx = fig.add_subplot(gs[1])
    n = len(summ)
    ys = np.arange(n)[::-1]
    for y, (_, r) in zip(ys, summ.iterrows()):
        s = 100 * r.shared_share_of_variance
        bx.barh(y, s, color=C_SHARED, height=0.62, zorder=2)
        bx.barh(y, 100 - s, left=s, color=C_MXS, height=0.62, zorder=2)
        yc = y - 0.42
        bx.plot([100 * r.share_ci_lo, 100 * r.share_ci_hi], [yc, yc], color=TEXT, lw=1.2, zorder=3)
        bx.plot([s], [yc], marker="|", ms=7, mew=1.5, color=TEXT, zorder=3)
        bx.text(2, y, f"{s:.0f} %", va="center", ha="left", fontsize=9, color="white", fontweight="bold", zorder=4)
        bx.text(98, y, f"{100 - s:.0f} %", va="center", ha="right", fontsize=9, color="white", fontweight="bold",
                zorder=4)
    bx.set_yticks(ys, [f"{t} (k={k})" for t, k in zip(summ.display_name, summ.k_methods)], fontsize=9.5,
                  color=TEXT)
    for lab, key in zip(bx.get_yticklabels(), summ.structure):
        if key == example:
            lab.set_fontweight("bold")
    bx.axvline(50, color="white", lw=1, ls=(0, (2, 2)), zorder=3)
    bx.set_xlim(0, 100)
    bx.set_ylim(-0.8, n - 0.25)
    bx.set_xlabel("Share of the session-to-session variance, %\n(black line: 95 % bootstrap interval)",
                  fontsize=9.5, color=TEXT)
    bx.set_title("b  Whose change is it?", loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=22)
    bx.text(0, n - 0.3, "the scan (shared by all segmenters)", color=C_SHARED, fontsize=9, ha="left", va="bottom")
    bx.text(100, n - 0.3, "the segmenter", color=C_MXS, fontsize=9, ha="right", va="bottom")
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.tick_params(axis="x", colors=TEXT2, labelsize=9)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.21)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- print-size layout (mode v3c-paper, 2026-12-08): 6.3 x 3.0 in, DejaVu Sans, >= 7 pt -------------------
# Same numbers as v3c; one legend replaces the explanatory text blocks inside panel a and the coloured headers
# of panel b. Colours shared with Figure 1 (budget_main_figure_v2.py): scanner/scan = Figure 1 scanner orange,
# image rotation = Figure 1 rotation pale blue; the segmenter-dependent part = violet (also in Figure 3).
P_SCAN, P_SEG, P_ROT, P_ROT_EDGE = "#f47230", "#6a4ce2", "#a9cdf2", "#257de0"
P_BOX, P_BOX_EDGE, P_DOT = "#ececec", "#b3b3b3", "#8c8c8c"
PAPER_W, PAPER_H = 6.3, 2.75
# v2 2026-12-09 (Kate: "more air"): panel a labels its x axis with the year only (the scanner models go to the
# caption); panel b shows 5 structures without "k=" (all 9 with k are the appendix figure, figure_v3c_b_full).
PAPER_B_STRUCTURES = ["tiv", "cortex", "hippocampus", "thalamus", "lat_ventricles"]
PAPER_RC = {"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": TEXT2, "axes.linewidth": 0.5,
            "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 7, "ytick.labelsize": 7,
            "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.width": 0.5,
            "ytick.major.width": 0.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelsize": 8,
            "axes.labelcolor": TEXT, "text.color": TEXT}


def _fig_ax(fig, x0, y0, x1, y1):
    """Axes from figure inches (left, bottom, right, top)."""
    return fig.add_axes([x0 / PAPER_W, y0 / PAPER_H, (x1 - x0) / PAPER_W, (y1 - y0) / PAPER_H])


def year_labels(labels: list) -> list:
    """'2001 T5' -> '2001': the x axis of panel a carries the acquisition year only."""
    out = [str(t).split()[0] for t in labels]
    if not all(len(y) == 4 and y.isdigit() for y in out):
        raise ValueError(f"session labels must start with a 4-digit year: {labels}")
    return out


def _paper_panel_b(bx, summ: pd.DataFrame, example: str, show_k: bool) -> None:
    """Share of the session variance per structure (shared part orange, segmenter part violet, 95% interval)."""
    n = len(summ)
    ys = np.arange(n)[::-1]
    gap = 0.7  # % units: white gap between the two parts of a bar
    for y, (_, r) in zip(ys, summ.iterrows()):
        s = 100 * r.shared_share_of_variance
        bx.barh(y, s, color=P_SCAN, height=0.55, zorder=2, lw=0)
        bx.barh(y, 100 - s - gap, left=s + gap, color=P_SEG, height=0.55, zorder=2, lw=0)
        yc = y - 0.42
        bx.plot([100 * r.share_ci_lo, 100 * r.share_ci_hi], [yc, yc], color=TEXT, lw=0.7, zorder=3,
                solid_capstyle="butt")
        bx.plot([s], [yc], marker="|", ms=3.5, mew=0.8, color=TEXT, zorder=3)
        bx.text(1.5, y, f"{s:.0f}%", va="center", ha="left", fontsize=7, color=TEXT, fontweight="bold", zorder=4)
        bx.text(98.5, y, f"{100 - s:.0f}%", va="center", ha="right", fontsize=7, color="white",
                fontweight="bold", zorder=4)
    names = [f"{t} (k={k})" if show_k else t for t, k in zip(summ.display_name, summ.k_methods)]
    bx.set_yticks(ys, names, color=TEXT)
    for lab, key in zip(bx.get_yticklabels(), summ.structure):
        if key == example:
            lab.set_fontweight("bold")
    bx.set_xlim(0, 100)
    bx.set_xticks([0, 25, 50, 75, 100])
    bx.set_ylim(-0.75, n - 0.45)
    bx.set_xlabel("Share of variance, %", labelpad=2)
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    bx.tick_params(axis="y", length=0)


def figure_v3c_paper(summ: pd.DataFrame, ex: pd.DataFrame, tta_s: pd.DataFrame, labels: list, example: str,
                     path: Path) -> None:
    """v3c at print size: a = per-session boxes of the segmenters, the all-segmenter mean and the test-time
    spread, x axis = acquisition year; b = share of the session variance for PAPER_B_STRUCTURES. Saves PNG
    (300 dpi) and PDF next to it."""
    from matplotlib.patches import Patch, Rectangle  # noqa: PLC0415

    missing = [k for k in PAPER_B_STRUCTURES if k not in set(summ.structure)]
    if missing:
        raise ValueError(f"panel b structures missing from the summary: {missing}")
    years = year_labels(labels)
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(PAPER_W, PAPER_H), dpi=300)
        ax = _fig_ax(fig, 0.58, 0.40, 3.25, 2.17)
        meths = [c for c in ex.columns if c != "all_methods_mean"]
        x = np.arange(len(ex))
        jit = np.linspace(-0.2, 0.2, len(meths))
        for i, (ses, row) in enumerate(ex.iterrows()):
            v = row[meths].to_numpy(float)
            b = box_stats(v)
            ax.plot([i, i], [b["min"], b["max"]], color=P_BOX_EDGE, lw=0.8, zorder=1, solid_capstyle="butt")
            ax.add_patch(Rectangle((i - 0.3, b["q1"]), 0.6, b["q3"] - b["q1"], fc=P_BOX, ec=P_BOX_EDGE, lw=0.5,
                                   zorder=1))
            ax.scatter(i + jit, np.sort(v), s=3.5, color=P_DOT, zorder=2, lw=0)
            t = tta_s.loc[ses]
            m = row["all_methods_mean"]
            ax.plot([i - 0.3, i + 0.3], [m, m], color=P_SCAN, lw=2.0, zorder=3, solid_capstyle="butt")
            ax.plot([i, i], [m + t["min"], m + t["max"]], color=P_ROT_EDGE, lw=0.7, zorder=5)
            ax.add_patch(Rectangle((i - 0.09, m + t["q1"]), 0.18, t["q3"] - t["q1"], fc=P_ROT, ec=P_ROT_EDGE,
                                   lw=0.5, zorder=6))
        ax.plot(x, ex["all_methods_mean"], color=P_SCAN, lw=0.9, zorder=2)
        ax.axhline(0, color=TEXT2, lw=0.5, zorder=0)
        ax.set_xticks(x, years, color=TEXT)
        ax.set_xlim(-0.6, len(ex) - 0.4)
        ax.set_ylabel("Volume vs the segmenter's\nown mean, %", labelpad=2, linespacing=1.1)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2.5))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ttl = summ.set_index("structure").loc[example]
        fig.text(0.04 / PAPER_W, 2.30 / PAPER_H, "a", fontsize=9, fontweight="bold", va="baseline")
        fig.text(0.17 / PAPER_W, 2.30 / PAPER_H, f"{ttl.display_name} (left + right): {len(meths)} segmenters, "
                 f"{len(ex)} scans", fontsize=8, va="baseline")

        sub = summ.set_index("structure").loc[PAPER_B_STRUCTURES].reset_index()
        bx = _fig_ax(fig, 4.45, 0.40, 6.14, 2.17)
        _paper_panel_b(bx, sub, example, show_k=False)
        fig.text(3.45 / PAPER_W, 2.30 / PAPER_H, "b", fontsize=9, fontweight="bold", va="baseline")
        fig.text(3.58 / PAPER_W, 2.30 / PAPER_H, "Session-to-session variance by structure", fontsize=8,
                 va="baseline")
        handles = [Patch(fc=P_BOX, ec=P_BOX_EDGE, lw=0.5, label="Single segmenters"),
                   Patch(color=P_SCAN, label="Shared by all segmenters (scan)"),
                   Patch(color=P_SEG, label="Differs between segmenters"),
                   Patch(fc=P_ROT, ec=P_ROT_EDGE, lw=0.5, label="Test-time spread (4 rotated copies)"),
                   plt.Line2D([], [], color=TEXT, lw=0.7, marker="|", ms=3.5, mew=0.8,
                              label="95% bootstrap interval")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04 / PAPER_W, 1 - 0.03 / PAPER_H),
                   ncol=3, frameon=False, fontsize=7, handlelength=1.2, handleheight=0.8, columnspacing=1.0,
                   handletextpad=0.4, borderaxespad=0.0, borderpad=0.0)
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)


B_FULL_W, B_FULL_H = 4.2, 2.65


def figure_v3c_b_full(summ: pd.DataFrame, example: str, path: Path) -> None:
    """Appendix figure: panel b with all structures and the number of segmenters k per structure."""
    from matplotlib.patches import Patch  # noqa: PLC0415

    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(B_FULL_W, B_FULL_H), dpi=300)
        bx = fig.add_axes([1.62 / B_FULL_W, 0.36 / B_FULL_H, 2.48 / B_FULL_W, 1.86 / B_FULL_H])  # legend: 2 rows above
        _paper_panel_b(bx, summ, example, show_k=True)
        fig.legend(handles=[Patch(color=P_SCAN, label="Shared by all segmenters (scan)"),
                            Patch(color=P_SEG, label="Differs between segmenters"),
                            plt.Line2D([], [], color=TEXT, lw=0.7, marker="|", ms=3.5, mew=0.8,
                                       label="95% bootstrap interval")],
                   loc="upper left", bbox_to_anchor=(0.04 / B_FULL_W, 1 - 0.03 / B_FULL_H), ncol=2,
                   frameon=False, fontsize=7, handlelength=1.2, handleheight=0.8, columnspacing=0.8,
                   handletextpad=0.4, borderaxespad=0.0, borderpad=0.0)
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)


def main_v3c(per_session: str, plotted: str, manifest: str, volumes: str, out: str, seed: str,
             n_boot: str, layout: str = "v3c") -> None:
    """layout "v3c": the original figure; "paper": the print-size figure (fig2_v3c_paper.png/.pdf,
    run_config_v3c_paper.json). The TSVs are the same in both."""
    if layout not in ("v3c", "paper"):
        raise ValueError(f"layout must be 'v3c' or 'paper', got {layout!r}")
    files = list(OUT_FILES_V3C)
    if layout == "paper":
        files[0], files[5] = "fig2_v3c_paper.png", "run_config_v3c_paper.json"
    out = Path(out)
    if any((out / f).exists() for f in files):
        raise SystemExit(f"refusing to overwrite outputs in {out}")
    ps = pd.read_csv(per_session, sep="\t")
    pv = pd.read_csv(plotted, sep="\t")
    vol = pd.read_csv(volumes, sep="\t")
    summ = summarise(ps, pv, int(seed), int(n_boot))
    ex = example_table(ps, pv, EXAMPLE_V3C)
    meths = [c for c in ex.columns if c != "all_methods_mean"]
    sessions = list(ex.index)
    labels = session_labels(manifest, sessions)
    tta = tta_deviations(vol, EXAMPLE_V3C, meths, sessions)
    check_r0_matches(ps, tta, EXAMPLE_V3C)
    tta_methods = sorted(tta.method.unique())
    if len(tta_methods) < 2:
        raise ValueError("fewer than 2 segmenters with rotated copies")
    tta_s = pd.DataFrame({s: box_stats(g.dev.to_numpy()) for s, g in tta.groupby("session")}).T.reindex(sessions)
    tta_s["sd_pooled"] = tta.groupby("session").apply(
        lambda g: float(np.sqrt((g.dev ** 2).sum() / (len(g) - g.method.nunique()))), include_groups=False)
    tta_s["methods"] = ",".join(tta_methods)
    exs = ex.copy()
    for k in ("min", "q1", "median", "q3", "max"):
        exs[f"segmenters_{k}"] = [box_stats(r[meths].to_numpy(float))[k] for _, r in ex.iterrows()]
    exs["label"] = labels
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / files[1], sep="\t", index=False, float_format="%.4f")
    exs.to_csv(out / files[2], sep="\t", float_format="%.4f")
    tta.to_csv(out / files[3], sep="\t", index=False, float_format="%.4f")
    tta_s.to_csv(out / files[4], sep="\t", index_label="session", float_format="%.4f")
    if layout == "paper":
        figure_v3c_paper(summ, ex, tta_s, labels, EXAMPLE_V3C, out / files[0])
        figure_v3c_b_full(summ, EXAMPLE_V3C, out / "fig2_v3c_b_all_structures.png")
    else:
        figure_v3c(summ, ex, tta_s, labels, len(tta_methods), EXAMPLE_V3C, out / files[0])
    (out / files[5]).write_text(json.dumps(
        {"per_session": Path(per_session).name, "plotted_values": Path(plotted).name,
         "manifest": Path(manifest).name, "volumes_long": Path(volumes).name, "example_structure": EXAMPLE_V3C,
         "seed": int(seed), "n_boot": int(n_boot), "layout": layout, "tta_copies": list(TTA_COPIES),
         "tta_rotation_deg": [0, 1, 3, 5], "tta_methods": tta_methods,
         "panel_a_methods": meths, "estimator": "two-way decomposition of 100*ln(ml), reference methods, "
         "complete sessions; shared var = var(row means) - s2e/k; TTA = deviation of each copy's 100*ln(ml) "
         "from the mean of the 4 copies of the same image, pooled over methods"}, indent=2))
    print(summ[["structure", "shared_share_of_variance", "share_ci_lo", "share_ci_hi"]].round(3).to_string())
    print(tta_s.round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) == 9 and sys.argv[1] in ("v3c", "v3c-paper"):
        main_v3c(*sys.argv[2:], layout="paper" if sys.argv[1] == "v3c-paper" else "v3c")
        sys.exit(0)
    if len(sys.argv) != 7:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(*sys.argv[1:])
