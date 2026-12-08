"""Figure 2 v3 (RQ4, image or segmenter) on SIMON: two-way decomposition of the session effect.

Usage (all arguments required):
  python -I fig2_decomposition_v3.py <fig2_v2_per_session.tsv> <fig2_v2_plotted_values.tsv> <out_dir> <seed> <n_boot>

Layout agreed with Kate on 2026-12-08: one panel, structures on the y axis, and per structure three SDs in %:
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
OUT_FILES = ["fig2_v3_decomposition.png", "fig2_v3_plotted_values.tsv", "run_config_v3.json"]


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
    """Percentile 95 % intervals over sessions for (shared SD, method x session SD); shape (2, 2)."""
    n = y.shape[0]
    draws = np.array([decompose(y[rng.integers(0, n, n)])[:2] for _ in range(n_boot)])
    return np.percentile(draws, [2.5, 97.5], axis=0).T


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


def main(per_session: str, plotted: str, out: str, seed: str, n_boot: str) -> None:
    out = Path(out)
    if any((out / f).exists() for f in OUT_FILES):
        raise SystemExit(f"refusing to overwrite outputs in {out}")
    out.mkdir(parents=True, exist_ok=True)
    ps = pd.read_csv(per_session, sep="\t")
    pv = pd.read_csv(plotted, sep="\t")
    summ = summarise(ps, pv, int(seed), int(n_boot))
    summ.to_csv(out / OUT_FILES[1], sep="\t", index=False, float_format="%.4f")
    figure(summ, out / OUT_FILES[0])
    (out / OUT_FILES[2]).write_text(json.dumps(
        {"per_session": Path(per_session).name, "plotted_values": Path(plotted).name, "seed": int(seed),
         "n_boot": int(n_boot), "estimator": "two-way decomposition of 100*ln(ml), reference methods, "
         "complete sessions; shared var = var(row means) - s2e/k"}, indent=2))
    print(summ[["structure", "n_sessions", "k_methods", "shared_sd_pct", "mxs_sd_pct",
                "rotation_floor_median_pct", "sens_shared_sd_pct", "sens_mxs_sd_pct"]].round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(*sys.argv[1:])
