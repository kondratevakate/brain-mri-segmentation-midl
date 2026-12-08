"""Figure 2 v2 (RQ4, image vs segmenter) on SIMON, plus a supplement figure (bone/head and vessels).

Usage (all arguments required):
  python -I fig2_segmenters_v2.py <volumes_long_v1.tsv> <volumes_v2_extra.tsv> <skull_cap_scans.tsv>
                                  <simon_manifest.csv> <figure1_values.tsv> <out_dir> <seed>

Kate's picks (2026-12-08): x axis +-10 %; main figure adds whole-brain tissue, cerebral white matter, a
rotation-floor bar per row and the SD over sessions of each method's offset; bone/head and vessels go to a
supplement figure.

Image set as in v1: r0 copy of run-1 (0.3 mm shift, 0 deg) for every method; FS 7.4 cross and long only on
the original run-1 image. Offsets: per session l = 100 * ln(volume / reference), reference = geometric median
over the reference methods of that structure on the same session. Mean and bootstrap 95 % interval of l over
sessions are drawn as true percent, 100 * (exp(l / 100) - 1). SDs (session SD, offset SD, rotation floor) are
SDs of 100 * ln(volume), i.e. close to a coefficient of variation in % at these sizes.
Rotation floor per method and structure: RMS over sessions of the SD across the r0, r1, r3, r5 copies
(0, 1, 3, 5 degrees) of the same scan; FS 7.4 has no rotated copies.
Refuses to overwrite existing outputs.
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
SCANNER_BAND, REPEAT_BAND, ROT = "#fbd3bd", "#bcd6f5", "#191919"
FAM = {"FreeSurfer family": "#6a4ce2", "Other deep-learning (aseg labels)": "#00b894", "ANTsPyNet": "#008a17",
       "Brain-mask tools": "#666666"}
METHODS = {
    "fs74_cross": ("FS 7.4 cross", "FreeSurfer family", "o"),
    "fs74_long": ("FS 7.4 long", "FreeSurfer family", "s"),
    "fs8": ("FS 8", "FreeSurfer family", "^"),
    "fastsurfer": ("FastSurfer", "FreeSurfer family", "D"),
    "samseg": ("SAMSEG", "FreeSurfer family", "v"),
    "synthseg": ("SynthSeg 2.0", "Other deep-learning (aseg labels)", "o"),
    "tigerbx": ("TigerBX", "Other deep-learning (aseg labels)", "s"),
    "brainchop_mindmap": ("brainchop mindmap", "Other deep-learning (aseg labels)", "^"),
    "brainchop_mindsnap": ("brainchop mindsnap", "Other deep-learning (aseg labels)", "D"),
    "antspynet_atropos": ("ANTsPyNet Atropos", "ANTsPyNet", "o"),
    "antspynet_dkt": ("ANTsPyNet DKT", "ANTsPyNet", "s"),
    "hdbet": ("HD-BET", "Brain-mask tools", "o"),
    "totalseg": ("TotalSegmentator", "Brain-mask tools", "s"),
}
ASEG10 = ["fs74_cross", "fs74_long", "fs8", "fastsurfer", "samseg", "synthseg", "tigerbx", "brainchop_mindmap",
          "brainchop_mindsnap", "antspynet_dkt"]
ASEG9 = ASEG10[:-1]
# structure -> (title, {method: measure} or None for ASEG10 with the structure key, reference methods or None
#               for "all not flagged", {method: flag for hollow markers})
STRUCT = {
    "tiv": ("Intracranial volume",
            {"fs8": "tiv_seg", "samseg": "tiv_seg", "synthseg": "tiv_seg", "tigerbx": "tiv_seg",
             "antspynet_atropos": "tiv_seg", "totalseg": "brain_mask"},
            ["fs8", "samseg", "synthseg", "tigerbx", "antspynet_atropos"],
            {"totalseg": "'brain' class, ICV-like on QC"}),
    "tiv_etiv": ("eTIV", {"fs74_cross": "tiv_etiv", "fs74_long": "tiv_etiv", "fs8": "tiv_etiv"}, [], {}),
    "brain_tissue": ("Brain without CSF",
                     {**{m: "brain_tissue" for m in ASEG9}, "antspynet_atropos": "brain_tissue_class",
                      "hdbet": "brain_mask"},
                     ASEG9, {"antspynet_atropos": "tissue classes", "hdbet": "brain mask"}),
    "cerebral_wm": ("Cerebral white matter",
                    {**{m: "cerebral_wm" for m in ASEG9}, "antspynet_atropos": "wm_tissue_class"},
                    ASEG9, {"antspynet_atropos": "WM tissue class"}),
    "cortex": ("Cortex",
               {"fs74_cross": "cortex_surface", "fs74_long": "cortex_surface", "fs8": "cortex_surface",
                "fastsurfer": "cortex_voxel", "samseg": "cortex_voxel", "synthseg": "cortex_voxel",
                "tigerbx": "cortex_voxel", "brainchop_mindmap": "cortex_voxel", "brainchop_mindsnap": "cortex_voxel",
                "antspynet_dkt": "cortex_voxel"}, None, {}),
    "hippocampus": ("Hippocampus", None, None, {"antspynet_dkt": "partial label"}),
    "amygdala": ("Amygdala", None, None, {"antspynet_dkt": "partial label (QC)"}),
    "thalamus": ("Thalamus", None, None, {}),
    "lat_ventricles": ("Lateral ventricles", None, None, {}),
    "csf_ext": ("CSF outside the brain",
                {"fs8": "csf_label24", "samseg": "csf_label24", "synthseg": "csf_label24", "tigerbx": "csf_label24"},
                None, {}),
    # supplement
    "choroid_plexus": ("Choroid plexus", {m: "choroid_plexus" for m in ["fs74_cross", "fs74_long", "fastsurfer",
                                                                        "samseg"]}, None, {}),
    "wm_hypointensities": ("WM hypointensities", {m: "wm_hypointensities" for m in
                                                  ["fs74_cross", "fs74_long", "fastsurfer", "samseg"]}, None, {}),
}
NOT_COMPARABLE = {
    "lat_ventricles": {"antspynet_dkt": "no inferior horns", "antspynet_atropos": "tissue classes only"},
    "cortex": {"antspynet_atropos": "GM class only"},
    "csf_ext": {"fs74_cross": "label 24 = 0.8 ml pocket", "fs74_long": "label 24 = 0.8 ml pocket",
                "fastsurfer": "label 24 = 0.9 ml pocket", "brainchop_mindsnap": "label 24 = 1.1 ml pocket",
                "antspynet_dkt": "label 24 = 0.5 ml pocket", "antspynet_atropos": "CSF class incl. ventricles"},
    "tiv": {"hdbet": "brain mask, no outer CSF", "fastsurfer": "no TIV in seg-only stage",
            "brainchop_mindmap": "no CSF label", "brainchop_mindsnap": "no TIV"},
    "brain_tissue": {"antspynet_dkt": "no WM label", "totalseg": "'brain' fills to inner skull"},
    "cerebral_wm": {"antspynet_dkt": "no WM label"},
    "choroid_plexus": {"fs8": "FS 8 writes 0"},
    "wm_hypointensities": {"fs8": "FS 8 writes ~0"},
}
MAIN = ["tiv", "brain_tissue", "cerebral_wm", "cortex", "hippocampus", "amygdala", "thalamus", "lat_ventricles",
        "csf_ext"]
SUPP_DOT = ["choroid_plexus", "wm_hypointensities"]
XCLIP = 10.0          # Kate 2026-12-08: +-10 % instead of +-20 %
XCLIP_SUPP = 80.0     # vessel-class labels are 1-2 ml; offsets reach about +-70 %
SESSIONS = ["ses-001", "ses-009", "ses-016", "ses-024", "ses-035", "ses-042", "ses-050", "ses-058", "ses-065",
            "ses-073"]


def pct(log_pct: float) -> float:
    return 100.0 * (np.exp(log_pct / 100.0) - 1.0)


def spec(s: str) -> tuple[dict, list]:
    title, meas, ref, flags = STRUCT[s]
    if meas is None:
        meas = {m: s for m in ASEG10 if not (s == "lat_ventricles" and m == "antspynet_dkt")}
    if ref is None:
        ref = [m for m in meas if m not in flags]
    return meas, ref


def select(t: pd.DataFrame) -> pd.DataFrame:
    t = t[~t["case"].str.endswith("_orig") & t["session"].isin(SESSIONS)]
    r0 = t[t["image"] == "r0"]
    fs74 = t[t["method"].str.startswith("fs74") & (t["image"] == "orig")]
    return pd.concat([r0, fs74], ignore_index=True)


def rotation_floor(t: pd.DataFrame) -> pd.DataFrame:
    """RMS over sessions of the SD of 100*ln(volume) across r0, r1, r3, r5 of the same scan."""
    q = t[t["image"].isin(["r0", "r1", "r3", "r5"]) & t["session"].isin(SESSIONS) & (t["ml"] > 0)].copy()
    q["l"] = 100 * np.log(q["ml"])
    g = q.groupby(["method", "measure", "session"])["l"].agg(["std", "count"]).reset_index()
    g = g[g["count"] == 4]
    return (g.groupby(["method", "measure"])
            .agg(rotation_floor_pct=("std", lambda x: float(np.sqrt(np.mean(np.square(x))))),
                 rotation_n_sessions=("std", "size")).reset_index())


def offsets(d: pd.DataFrame, structs: list, rng: np.random.Generator, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    per, summ, ref_med = [], [], {}
    for s in structs:
        meas, ref = spec(s)
        rows = []
        for m, k in meas.items():
            x = d[(d["method"] == m) & (d["measure"] == k)].set_index("session")["ml"]
            if len(x) == 0:
                raise ValueError(f"{s}: no rows for {m} {k}")
            if (x <= 0).any() or x.isna().any():
                raise ValueError(f"{m} {k}: non-positive or missing volume")
            rows.append(x.rename(m))
        w = pd.concat(rows, axis=1)
        if s == "tiv_etiv":
            ref_med[s] = ref_med["tiv"]
        else:
            ref_med[s] = np.exp(np.log(w[ref]).median(axis=1))
        off = 100 * np.log(w.div(ref_med[s], axis=0))
        for m in w.columns:
            o = off[m].dropna()
            idx = rng.integers(0, len(o), size=(n_boot, len(o)))
            bs = o.to_numpy()[idx].mean(axis=1)
            lw = 100 * np.log(w[m].dropna())
            summ.append({"structure": s, "method": m, "measure": meas[m], "n_sessions": len(o),
                         "in_reference": m in ref, "mean_ml": w[m].mean(),
                         "mean_offset_logpct": o.mean(), "mean_offset_pct": pct(o.mean()),
                         "ci_lo_pct": pct(np.percentile(bs, 2.5)), "ci_hi_pct": pct(np.percentile(bs, 97.5)),
                         "session_sd_pct": lw.std(ddof=1), "offset_sd_pct": o.std(ddof=1)})
            per.extend({"structure": s, "method": m, "session": ses, "ml": w.at[ses, m],
                        "reference_ml": ref_med[s][ses], "offset_logpct": v, "offset_pct": pct(v)}
                       for ses, v in o.items())
    return pd.DataFrame(summ), pd.DataFrame(per)


def bands(summ: pd.DataFrame, fig1: pd.DataFrame, structs: list) -> dict:
    out = {}
    for s in structs:
        q = summ[(summ.structure == s) & summ.in_reference]
        rep = fig1[(fig1.dataset == "simon") & (fig1.structure == s) & (fig1.source == "repeat")]["sd_pct"]
        out[s] = {"scanner_years_sd": float(q["session_sd_pct"].median()),
                  "repeat_sd": float(rep.iloc[0]) if len(rep) else np.nan}
    return out


def style() -> None:
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


def draw_panel(ax, s: str, q: pd.DataFrame, b: dict, clip: float, sd_col: float) -> list:
    """One structure panel; returns the clipped points (for the TSV)."""
    clipped = []
    ax.axvspan(-b["scanner_years_sd"], b["scanner_years_sd"], color=SCANNER_BAND, lw=0, zorder=0)
    if not np.isnan(b["repeat_sd"]):
        ax.axvspan(-b["repeat_sd"], b["repeat_sd"], color=REPEAT_BAND, lw=0, zorder=1)
    ax.axvline(0, color=TEXT2, lw=0.8, zorder=2)
    ax.text(sd_col, -0.95, "SD", ha="center", va="center", fontsize=8.5, color=TEXT2)
    for i, m in enumerate(METHODS):
        fam = METHODS[m][1]
        c = FAM[fam]
        if m not in q.index:
            why = NOT_COMPARABLE.get(s, {}).get(m, "not comparable")
            ax.text(0, i, why, ha="center", va="center", fontsize=7.5, color=TEXT2, style="italic", zorder=8,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
            continue
        for _, r in q.loc[[m]].iterrows():
            hollow = not r["in_reference"]
            v, lo, hi = r["mean_offset_pct"], r["ci_lo_pct"], r["ci_hi_pct"]
            vx = float(np.clip(v, -clip, clip))
            ax.plot([float(np.clip(lo, -clip, clip)), float(np.clip(hi, -clip, clip))], [i, i], color=c, lw=2, zorder=4, solid_capstyle="round")
            rot = r.get("rotation_floor_pct", np.nan)
            if np.isfinite(rot) and abs(v) <= clip:
                ax.plot([vx - rot, vx + rot], [i + 0.3, i + 0.3], color=ROT, lw=2.2, zorder=4,
                        solid_capstyle="butt")
            ax.plot(vx, i, METHODS[m][2], ms=7.5, mfc="white" if hollow else c, mec=c, mew=1.8, zorder=5)
            if abs(v) > clip:
                sgn = 1 if v > 0 else -1
                ax.annotate("", (sgn * (clip + 2.0), i), (vx, i), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=0, shrinkB=0),
                            zorder=6)
                ax.text(sgn * (clip - 0.3), i - 0.38, f"{v:+.0f}%", ha="right" if v > 0 else "left", va="center",
                        fontsize=8.5, color=TEXT, zorder=7,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
                clipped.append((s, m, v))
            elif lo < -clip or hi > clip:
                clipped.append((s, m, v))
            if not r.get("etiv", False):
                ax.text(sd_col, i, f"{r['offset_sd_pct']:.1f}", ha="center", va="center", fontsize=8.5,
                        color=TEXT2 if hollow else TEXT)
    ax.set_xlim(-clip - 3.0, sd_col + 2.2)
    ax.set_xticks([-clip, -clip / 2, 0, clip / 2, clip])
    ax.set_title(STRUCT[s][0], loc="left", fontsize=11.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("% from median of methods", fontsize=10)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    return clipped


def panel_frame(summ: pd.DataFrame, s: str) -> pd.DataFrame:
    q = summ[summ.structure == s].set_index("method")
    if s == "tiv":
        q = pd.concat([q, summ[summ.structure == "tiv_etiv"].set_index("method").assign(etiv=True)])
    return q


def legend_handles(extra_rot: bool = True) -> list:
    h = [Line2D([], [], marker="o", ls="", ms=9, mfc=c, mec=c, label=f) for f, c in FAM.items()]
    h += [Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=TEXT2,
                 label="open = not in the median (other definition or flagged label; TIV row of FS 7.4: eTIV)"),
          Line2D([], [], color=TEXT2, lw=2, label="line = 95% CI of the mean offset over sessions")]
    if extra_rot:
        h.append(Line2D([], [], color=ROT, lw=2.2,
                        label="black bar = ± rotation floor: same scan re-sliced at 0, 1, 3, 5 deg (none for FS 7.4)"))
    h += [plt.Rectangle((0, 0), 1, 1, color=SCANNER_BAND,
                        label="± median SD across the 10 sessions within one method (scanner + years)"),
          plt.Rectangle((0, 0), 1, 1, color=REPEAT_BAND, label="± same-scanner repeat SD (Figure 1, hippocampus only)"),
          Line2D([], [], ls="", label="SD column = SD over sessions of the method's offset (small = fixed offset)")]
    return h


def main_figure(summ: pd.DataFrame, bd: dict, path: Path) -> list:
    sd_col = XCLIP + 5.0
    fig, axes = plt.subplots(1, len(MAIN), figsize=(27, 7.8), sharey=True)
    clipped = []
    for ax, s in zip(axes, MAIN):
        clipped += draw_panel(ax, s, panel_frame(summ, s), bd[s], XCLIP, sd_col)
    axes[0].set_yticks(range(len(METHODS)), [METHODS[m][0] for m in METHODS])
    axes[0].set_ylim(len(METHODS) - 0.4, -1.4)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("SIMON, one person, 10 sessions (2001-2018, 10 scanners), one segmentation per scan: mean offset of "
                 "each segmenter from the median of segmenters on the same scan; arrows = beyond ±10 %",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95), w_pad=0.6)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return clipped


def supplement(summ: pd.DataFrame, bd: dict, head: pd.DataFrame, labels: dict, path: Path) -> list:
    fig = plt.figure(figsize=(20, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(SESSIONS))
    cols = {"skull_cap_scale_cubed": ("#c0392b", "o", "skull-cap similarity scale cubed (registration, run-1)"),
            "samseg_skull": ("#6a4ce2", "v", "SAMSEG Skull"),
            "samseg_icv": ("#00b894", "s", "SAMSEG Intra-Cranial"),
            "samseg_soft_nonbrain": ("#999999", "D", "SAMSEG Soft_Nonbrain_Tissue")}
    for k, (c, mk, lab) in cols.items():
        g = head[head.quantity == k].set_index("session").reindex(SESSIONS)
        sd = g["pct_from_own_mean"].std(ddof=1)
        ax.plot(x, g["pct_from_own_mean"], color=c, marker=mk, lw=1.6, ms=6.5,
                label=f"{lab}: SD {sd:.1f} % over {g['pct_from_own_mean'].notna().sum()} sessions")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, [labels[s] for s in SESSIONS], fontsize=8)
    ax.set_ylabel("% from the quantity's own mean over sessions")
    ax.set_title("Bone and head: per-session change (not identical quantities)", loc="left", fontsize=11.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    clipped = []
    sd_col = XCLIP_SUPP * 1.42
    order = ["fs74_cross", "fs74_long", "fs8", "fastsurfer", "samseg"]
    for j, s in enumerate(SUPP_DOT):
        a = fig.add_subplot(gs[j + 1])
        q = summ[summ.structure == s].set_index("method")
        b = bd[s]
        a.axvspan(-b["scanner_years_sd"], b["scanner_years_sd"], color=SCANNER_BAND, lw=0, zorder=0)
        a.axvline(0, color=TEXT2, lw=0.8, zorder=2)
        a.text(sd_col, -0.8, "SD", ha="center", fontsize=8.5, color=TEXT2)
        for i, m in enumerate(order):
            c = FAM[METHODS[m][1]]
            if m not in q.index:
                a.text(0, i, NOT_COMPARABLE[s][m], ha="center", va="center", fontsize=8, style="italic",
                       color=TEXT2, zorder=8, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
                continue
            r = q.loc[m]
            v = r["mean_offset_pct"]
            a.plot(list(np.clip([r["ci_lo_pct"], r["ci_hi_pct"]], -XCLIP_SUPP, XCLIP_SUPP)), [i, i], color=c, lw=2, zorder=4)
            rot = r.get("rotation_floor_pct", np.nan)
            if np.isfinite(rot):
                a.plot([v - rot, v + rot], [i + 0.25, i + 0.25], color=ROT, lw=2.2, zorder=4, solid_capstyle="butt")
            a.plot(v, i, METHODS[m][2], ms=8, mfc=c, mec=c, zorder=5)
            a.text(sd_col, i, f"{r['offset_sd_pct']:.0f}", ha="center", va="center", fontsize=8.5)
            if r["ci_lo_pct"] < -XCLIP_SUPP or r["ci_hi_pct"] > XCLIP_SUPP:
                clipped.append((s, m, v))
        a.set_yticks(range(len(order)), [METHODS[m][0] for m in order] if j == 0 else [""] * len(order))
        a.set_ylim(len(order) - 0.4, -1.3)
        a.set_xlim(-XCLIP_SUPP - 5, sd_col + 15)
        a.set_xticks([-80, -40, 0, 40, 80])
        a.set_xlabel("% from median of methods (axis ±80 %)", fontsize=10)
        a.set_title(f"{STRUCT[s][0]} (mean {q['mean_ml'].median():.1f} ml)", loc="left", fontsize=11.5)
        a.grid(axis="x", color=GRID, lw=0.6)
        a.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Supplement to Figure 2, SIMON 10 sessions: quantities with no segmenter-wide counterpart. "
                 "Vessel label (0-0.2 ml) dropped; FS 8 venous sinus is a separate structure, not shown.",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.47, 0.03, "Right panels: dot = mean offset, line = 95% CI over sessions, black bar = ± rotation floor\n"
             "(0, 1, 3, 5 deg; none for FS 7.4), band = ± median SD across sessions within one method,\n"
             "SD column = SD over sessions of the offset.", fontsize=9.5, color=TEXT2)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return clipped


def head_table(vol: pd.DataFrame, cap: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cap = cap.copy()
    cap["session"] = cap["key"].str.split("_").str[0]
    cap = cap[cap["session"].isin(SESSIONS) & ~cap["key"].str.contains("run-2") & ~cap["unstable"].astype(bool)]
    if cap["session"].duplicated().any():
        raise ValueError("more than one skull-cap scan per session")
    l3 = 300 * np.log(cap.set_index("session")["skull_cap_scale"])
    rows.append(("skull_cap_scale_cubed", l3))
    v = vol[(vol.method == "samseg") & (vol.image == "r0") & vol.session.isin(SESSIONS)]
    for k, meas in [("samseg_skull", "skull"), ("samseg_icv", "tiv_seg"), ("samseg_soft_nonbrain", "soft_nonbrain")]:
        rows.append((k, 100 * np.log(v[v.measure == meas].set_index("session")["ml"])))
    out = []
    for k, l in rows:
        c = l - l.mean()
        out.extend({"quantity": k, "session": s, "log_value": float(l[s]), "pct_from_own_mean": pct(float(c[s]))}
                   for s in l.index)
    return pd.DataFrame(out)


def session_labels(manifest: Path) -> dict:
    mf = pd.read_csv(manifest, encoding="utf-8-sig")
    mf = mf[mf["run"] == 1].drop_duplicates("session_id")
    out = {}
    for s in SESSIONS:
        r = mf[mf["session_id"] == int(s.split("-")[1])].iloc[0]
        out[s] = f"{str(r['acquisition_date'])[:4]}\n{str(r['man_model_name']).split()[0][:10]}\n{r['json_field_strength']:g} T"
    return out


def main(vol1: str, vol2: str, capf: str, manifest: str, fig1: str, out: str, seed: str) -> None:
    out = Path(out)
    targets = ["fig2_v2_dotplot.png", "fig2s_v2_head_vessels.png", "fig2_v2_plotted_values.tsv",
               "fig2_v2_per_session.tsv", "fig2s_v2_head_per_session.tsv", "run_config_v2.json"]
    if any((out / f).exists() for f in targets):
        raise SystemExit(f"{out}: outputs exist; results are never overwritten")
    rng = np.random.default_rng(int(seed))
    t = pd.concat([pd.read_csv(vol1, sep="\t"), pd.read_csv(vol2, sep="\t")], ignore_index=True)
    if t.duplicated(["method", "case", "measure"]).any():
        raise SystemExit("duplicate method/case/measure rows between the two volume tables")
    d = select(t)
    structs = ["tiv", "tiv_etiv"] + MAIN[1:] + SUPP_DOT
    summ, per = offsets(d, structs, rng, 4000)
    summ = summ.merge(rotation_floor(t), on=["method", "measure"], how="left")
    bd = bands(summ, pd.read_csv(fig1, sep="\t"), structs)
    summ["band_scanner_years_sd_pct"] = summ.structure.map(lambda s: bd[s]["scanner_years_sd"])
    summ["band_repeat_sd_pct"] = summ.structure.map(lambda s: bd[s]["repeat_sd"])
    summ["display_name"] = summ.method.map(lambda m: METHODS[m][0])
    summ["figure"] = np.where(summ.structure.isin(SUPP_DOT), "supplement", "main")
    style()
    cl = main_figure(summ, bd, out / "fig2_v2_dotplot.png")
    head = head_table(t, pd.read_csv(capf, sep="\t"))
    cl += supplement(summ, bd, head, session_labels(Path(manifest)), out / "fig2s_v2_head_vessels.png")
    cset = {(s, m) for s, m, _ in cl}
    summ["clipped_on_axis"] = [(s, m) in cset for s, m in zip(summ.structure, summ.method)]
    summ.to_csv(out / "fig2_v2_plotted_values.tsv", sep="\t", index=False, float_format="%.3f")
    per.to_csv(out / "fig2_v2_per_session.tsv", sep="\t", index=False, float_format="%.4f")
    head.to_csv(out / "fig2s_v2_head_per_session.tsv", sep="\t", index=False, float_format="%.4f")
    (out / "run_config_v2.json").write_text(json.dumps(
        {"volumes_v1": vol1, "volumes_v2_extra": vol2, "skull_cap_scans": capf, "manifest": manifest,
         "figure1_values": fig1, "seed": int(seed), "n_boot": 4000, "xclip_pct": XCLIP,
         "xclip_supplement_pct": XCLIP_SUPP, "sessions": SESSIONS,
         "image_set": "r0 for all methods; FS7.4 on original run-1"}, indent=2))
    print(summ[["structure", "display_name", "in_reference", "mean_ml", "mean_offset_pct", "ci_lo_pct", "ci_hi_pct",
                "offset_sd_pct", "rotation_floor_pct", "clipped_on_axis"]].round(2).to_string(index=False))
    print(head.pivot(index="session", columns="quantity", values="pct_from_own_mean").round(2))


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit(__doc__)
    main(*sys.argv[1:])
