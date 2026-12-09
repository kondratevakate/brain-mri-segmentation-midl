"""Main figure 3, v2 (exploratory): which errors move together, which can be predicted, and data or segmenter.

Draws from saved tables only (no refit):
(a) Spearman correlation of per-scan errors between structures: same-scanner repeats and scanner change on
    ON-Harmony (fig3a_correlations.tsv of budget_fig3_correlation.py; the SRPBS and MR-ART matrices go to the
    supplement).
(b) predicted vs observed within-person SD across scanners (fig3b_closure.tsv); a third square for the held-out
    THP: in the paper layout the measured RQ5 result from thp_rq5_verdict.tsv (--thp-verdict), or 'pending'.
(c) per structure, variance of the volume error: repeat floor (mean of the repeat variances of MyConnectome,
    SIMON and ON-Harmony, fig3b_repeat_sd.tsv) + SRPBS site variance split into the part both segmenters see
    and the part that depends on the segmenter (budget_fig3_segmenter_split.py); text columns: constant offset
    between the segmenters (a bias, not stacked) and whether the panel (b) prediction holds.

    python -I budget_fig3_v2.py --fig3-dir <budget_fig3_correlation output> --split <split_site_variance.tsv>
        --out <new dir> [--layout full|paper]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

S = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
NAME = {"hippocampus": "Hippocampus", "amygdala": "Amygdala", "thalamus": "Thalamus", "cortex": "Cortex",
        "white_matter": "White matter", "lateral_ventricles": "Ventricles"}
SHORT = {"hippocampus": "Hip", "amygdala": "Amy", "thalamus": "Tha", "cortex": "Ctx",
         "white_matter": "WM", "lateral_ventricles": "Vent"}
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#b5b4ae", "#2a78d6"
REPEAT, DATA, MODEL = "#c9c8c2", "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#a8261f"])
MATRICES = {"Repeat, same scanner (ON-Harmony)": "Repeat, same scanner",
            "Scanner change (ON-Harmony, 8 scanners)": "Scanner change (8 scanners)"}
MARK = {"inside": "✓", "above": "▲", "below": "▼"}


def matrix(pairs: pd.DataFrame, name: str) -> dict:
    p = pairs[pairs["set"] == name]
    if len(p) != 15:
        raise ValueError(f"{name}: expected 15 structure pairs, found {len(p)}")
    out = {k: np.full((6, 6), np.nan) for k in ("rho", "lo", "hi")}
    for r in p.itertuples():
        i, j = S.index(r.a), S.index(r.b)
        for k, col in [("rho", r.rho), ("lo", r.ci_lo), ("hi", r.ci_hi)]:
            out[k][i, j] = out[k][j, i] = col
    out["n_rows"], out["n_units"] = int(p["n_rows"].iloc[0]), int(p["n_units"].iloc[0])
    return out


def lever_table(split: pd.DataFrame, repeat_sd: pd.DataFrame, closure: pd.DataFrame) -> pd.DataFrame:
    """One row per structure: variances (percent^2) of the three stacked parts, offset, model share, transfer."""
    sp = split.set_index("structure").loc[S]
    rep = (repeat_sd.loc[S] ** 2).mean(axis=1)
    prim = closure[closure["variant"] == "primary"].set_index(["target", "structure"])
    t = pd.DataFrame({"repeat_var": rep.to_numpy(), "site_var_data": sp["site_var_common"].to_numpy(),
                      "site_var_model": sp["site_var_tool"].to_numpy(),
                      "offset_pct": sp["offset_fs8_vs_fastsurfer_pct"].to_numpy(),
                      "n_sessions": sp["n_sessions"].to_numpy(), "n_sites": sp["n_sites"].to_numpy()}, index=S)
    t["model_share_of_site"] = t["site_var_model"] / (t["site_var_data"] + t["site_var_model"])
    for target in ("ON-Harmony", "SRPBS"):
        t[f"transfer_{target}"] = [prim.loc[(target, s), "observed_vs_interval"] for s in S]
    t.index.name = "structure"
    return t


def panel_a(fig, gs, mats: dict) -> None:
    for k, (title, res) in enumerate(mats.items()):
        ax = fig.add_subplot(gs[0, k])
        m = np.where(np.tril(np.ones((6, 6)), -1) > 0, res["rho"], np.nan)[1:, :5]
        im = ax.imshow(m, cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(5):
            for j in range(i + 1):
                sure = res["lo"][i + 1, j] > 0 or res["hi"][i + 1, j] < 0
                ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(m[i, j]) > 0.55 else INK, fontweight="bold" if sure else "normal")
        ax.set_xticks(range(5), [SHORT[s] for s in S[:5]])
        ax.set_yticks(range(5), [NAME[s] for s in S[1:]] if k == 0 else [""] * 5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        unit = "scans" if title.startswith("Repeat") else "person-scanner means"
        ax.set_title(f"{MATRICES[title]}\n{res['n_rows']} {unit}, {res['n_units']} people", fontsize=9)
    return im


def panel_b(fig, gs, clos: pd.DataFrame) -> None:
    prim = clos[clos["variant"] == "primary"]
    lim = float(np.ceil(prim[["observed_sd", "pred_hi"]].to_numpy().max() + 0.5))
    for k, (target, source) in enumerate([("ON-Harmony", "SRPBS"), ("SRPBS", "ON-Harmony")]):
        ax = fig.add_subplot(gs[0, k])
        t = prim[prim["target"] == target]
        ax.plot([0, lim], [0, lim], color=GRID, lw=1)
        ax.errorbar(t["predicted_sd"], t["observed_sd"],
                    xerr=[t["predicted_sd"] - t["pred_lo"], t["pred_hi"] - t["predicted_sd"]],
                    fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.4, capsize=0, mec="white", mew=0.8)
        for r in t.itertuples():
            ax.annotate(SHORT[r.structure], (r.predicted_sd, r.observed_sd), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color=INK)
        ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal", xlabel="Predicted SD, %")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"Observed on {target}\n(scanner part from {source})", fontsize=9)
        if k == 0:
            ax.set_ylabel("Observed SD, %")
    ax = fig.add_subplot(gs[0, 2])
    ax.plot([0, lim], [0, lim], color=GRID, lw=1)
    ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal", xlabel="Predicted SD, %")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Held-out Traveling Human Phantom\n(THP, 8 sites), hippocampus", fontsize=9)
    ax.text(0.5 * lim, 0.62 * lim, "result pending", ha="center", color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none"})


def panel_c(ax, lev: pd.DataFrame) -> None:
    y = np.arange(len(S))
    parts = [("repeat_var", REPEAT), ("site_var_data", DATA), ("site_var_model", MODEL)]
    left = np.zeros(len(S))
    xmax = float((lev["repeat_var"] + lev["site_var_data"] + lev["site_var_model"]).max()) * 1.02
    for col, colour in parts:
        w = lev[col].to_numpy()
        ax.barh(y, w, left=left, height=0.62, color=colour, edgecolor="white", linewidth=1.5)
        for yi, li, wi in zip(y, left, w):
            if wi > 0.09 * xmax:  # label a segment with its SD where it fits
                ax.text(li + wi / 2, yi, f"{np.sqrt(wi):.1f}", ha="center", va="center", fontsize=7,
                        color="white" if colour != REPEAT else INK)
        left = left + w
    ax.set_yticks(y, [NAME[s] for s in S])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Variance of the volume error, %$^2$ (numbers in bars: SD, %)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    # text columns right of the bars (axes coordinates in x)
    def pct(v: float) -> str:
        return "0 %" if round(v) == 0 else f"{v:+.0f} %"

    cols = [(1.09, "Models'\nshare", [f"{100 * v:.0f} %" for v in lev["model_share_of_site"]], MODEL, "bold"),
            (1.25, "Fixed\noffset", [pct(v) for v in lev["offset_pct"]], INK, "normal"),
            (1.41, "(b) on\nON-H", [MARK[v] for v in lev["transfer_ON-Harmony"]], INK, "normal"),
            (1.55, "(b) on\nSRPBS", [MARK[v] for v in lev["transfer_SRPBS"]], INK, "normal")]
    for x, head, vals, colour, weight in cols:
        ax.text(x, -0.55, head, transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontsize=7.5,
                color=MUTED)
        for yi, v in zip(y, vals):
            ax.text(x, yi, v, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=8.5,
                    color=colour, fontweight=weight)
    ax.text(1.48, len(S) - 0.15, "✓ inside interval\n▲ above  ▼ below",
            transform=ax.get_yaxis_transform(), ha="center", va="top", fontsize=7, color=MUTED)
    ax.legend(handles=[Patch(color=REPEAT, label="Repeat floor (same scanner, other datasets)"),
                       Patch(color=DATA, label="Site effect both segmenters see: lever = data"),
                       Patch(color=MODEL, label="Site effect that depends on the segmenter: lever = models")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.13), frameon=False, fontsize=7.5, ncol=1,
              handlelength=1.2, borderaxespad=0.2)


def figure(mats: dict, clos: pd.DataFrame, lev: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(12, 7.6))
    top = fig.add_gridspec(1, 2, left=0.08, right=0.41, top=0.87, bottom=0.55, wspace=0.06)
    im = panel_a(fig, top, mats)
    cax = fig.add_axes([0.42, 0.6, 0.008, 0.22])
    fig.colorbar(im, cax=cax, label="Spearman correlation")
    axc = fig.add_axes([0.575, 0.585, 0.235, 0.24])
    panel_c(axc, lev)
    n = lev[["n_sessions", "n_sites"]].iloc[0]
    fig.text(0.512, 0.935, f"SRPBS: FastSurfer and FreeSurfer 8 on the same {n['n_sessions']} sessions, "
             f"{n['n_sites']} sites", fontsize=8, color=MUTED)
    bot = fig.add_gridspec(1, 3, left=0.085, right=0.86, top=0.38, bottom=0.07, wspace=0.28)
    panel_b(fig, bot, clos)
    fig.text(0.012, 0.965, "a  Which errors move together", fontsize=11, fontweight="bold")
    fig.text(0.50, 0.965, "c  Where is the next lever: data or models?", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.465, "b  Can the error on one dataset be predicted from the others?",
             fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=220)
    plt.close(fig)


# ---- print-size layout (--layout paper; v3 2026-12-09) -------------------------------------------------------
# Kate, 2026-12-09: "the old ones are better everywhere". This is the full figure() above (commit 35d25e2)
# redrawn at print size: 6.3 in wide, DejaVu Sans, every text >= 7 pt. Same panels, colours and columns:
# a = correlation heatmaps, b = predicted vs observed (three squares; the THP square shows the measured RQ5
# result from thp_rq5_verdict.tsv, or 'pending'), c = SRPBS between-site variance by segmenter. Wording is neutral:
# the legend names what each part is, and the THP square shows the measured result.
PAPER_W, PAPER_H = 6.3, 5.3
PAPER_RC = {"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
            "axes.edgecolor": GRID, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7, "xtick.major.size": 2.0,
            "ytick.major.size": 2.0, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5}
HEAT_CELL, HEAT_X0, HEAT_TOP = 0.255, 0.69, 4.30  # in; the colour bar lies under the two matrices
C_Y0, C_Y1, C_X0, C_X1 = 3.02, 4.05, 4.02, 4.90  # in; panel c bars
C_COLS = (5.10, 5.44, 5.77, 6.10)  # in; centres of the text columns right of the bars
SQ_SIDE, SQ_Y0, SQ_LEFTS = 1.30, 0.30, (0.42, 2.12, 3.82)  # in; three squares, one shared scale
THP_NOTE_X = 5.26  # in; the RQ5 result is written right of the THP square
# point labels that would touch a neighbour at 7 pt: (dx, dy in points, ha, va)
PAPER_LABEL_OFFSET = {("ON-Harmony", "white_matter"): (-3, 3, "right", "bottom"),
                      ("ON-Harmony", "hippocampus"): (-3, 3, "right", "bottom"),
                      ("ON-Harmony", "amygdala"): (-3, 3, "right", "bottom"),
                      ("SRPBS", "white_matter"): (-3, -3, "right", "top"),
                      ("SRPBS", "cortex"): (-4, 0, "right", "center"),
                      ("THP", "thalamus"): (-3, 3, "right", "bottom"),
                      ("THP", "cortex"): (-4, 0, "right", "center"),
                      ("THP", "white_matter"): (3, -3, "left", "top"),
                      ("THP", "hippocampus"): (4, 0, "left", "center"),
                      ("THP", "amygdala"): (4, 0, "left", "center"),
                      ("THP", "lateral_ventricles"): (4, -2, "left", "center")}


def _ax(fig, x0, y0, x1, y1):
    """Axes from figure inches (left, bottom, right, top), for any figure size."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])


def rho_label(v: float) -> str:
    """Correlation without the leading zero (fits a 0.23 in cell at 7 pt): .52, −.40."""
    t = f"{abs(v):.2f}".lstrip("0")
    return ("−" if v < 0 else "") + t


def paper_panel_a(fig, mats: dict) -> None:
    """The two lower-triangle Spearman matrices (repeat, scanner change) with full row names and a colour bar."""
    cell = HEAT_CELL
    im = None
    for k, (title, res) in enumerate(mats.items()):
        left = HEAT_X0 + k * (5 * cell + 0.06)
        ax = _ax(fig, left, HEAT_TOP - 5 * cell, left + 5 * cell, HEAT_TOP)
        m = np.where(np.tril(np.ones((6, 6)), -1) > 0, res["rho"], np.nan)[1:, :5]
        im = ax.imshow(m, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
        for i in range(5):
            for j in range(i + 1):
                sure = res["lo"][i + 1, j] > 0 or res["hi"][i + 1, j] < 0
                ax.text(j, i, rho_label(m[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if abs(m[i, j]) > 0.55 else INK, fontweight="bold" if sure else "normal")
        ax.set_xticks(range(5), [SHORT[s] for s in S[:5]])
        ax.set_yticks(range(5), [NAME[s] for s in S[1:]] if k == 0 else [""] * 5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        unit = "scans" if title.startswith("Repeat") else "person-scanner\nmeans"
        head = MATRICES[title].replace(", same", ",\nsame").replace(" (8", "\n(8")
        ax.set_title(f"{head}\n{res['n_rows']} {unit}, {res['n_units']} people", fontsize=7, pad=3,
                     linespacing=1.1)
    cy = HEAT_TOP - 5 * cell - 0.42  # under the structure abbreviations
    cx = HEAT_X0 + 5 * cell + 0.03 - 0.7
    cax = _ax(fig, cx, cy, cx + 1.4, cy + 0.06)
    cb = fig.colorbar(im, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1], orientation="horizontal")
    cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    cb.set_label("Spearman correlation", fontsize=7, labelpad=2)
    cb.outline.set_visible(False)


def thp_note(thp) -> str:
    """RQ5 result for the hippocampus, from the verdict table, wrapped for the column right of the THP square."""
    h = thp[thp["structure"] == "hippocampus"]
    if len(h) != 1:
        raise SystemExit("THP verdict: expected one primary hippocampus row")
    h = h.iloc[0]
    where = "inside" if h["ci_lo"] <= h["predicted_sd_pct"] <= h["ci_hi"] else "outside"
    return (f"RQ5, hippocampus:\npredicted {h['predicted_sd_pct']:.2f}%\nobserved {h['observed_sd_pct']:.2f}%\n"
            f"95% interval of the\nobserved value\n{h['ci_lo']:.2f} to {h['ci_hi']:.2f}:\nprediction {where}\n"
            f"the interval")


def paper_panel_b(fig, clos: pd.DataFrame, thp) -> None:
    """Predicted vs observed within-person SD across scanners: ON-Harmony and SRPBS (bars: 95% interval of the
    prediction) and the held-out THP (bars: 95% interval of the observed SD, as in thp_rq5_verdict.tsv). thp None
    draws the THP square as pending; it is never left out. One scale for all three squares (that of the two seen
    datasets); a bar that runs past it is cut at the frame and named in the caption."""
    prim = clos[clos["variant"] == "primary"]
    lim = float(np.ceil(prim[["observed_sd", "pred_hi"]].to_numpy().max() + 0.5))
    titles = [f"Observed on {t}\n(scanner part from {s})" for t, s in [("ON-Harmony", "SRPBS"),
                                                                       ("SRPBS", "ON-Harmony")]]
    titles.append("Observed on THP, held out\n(scanner part from ON-Harmony)")
    for k, (left, title) in enumerate(zip(SQ_LEFTS, titles)):
        ax = _ax(fig, left, SQ_Y0, left + SQ_SIDE, SQ_Y0 + SQ_SIDE)
        ax.plot([0, lim], [0, lim], color=GRID, lw=0.8, zorder=1)
        t = None
        if k < 2:
            t = prim[prim["target"] == ("ON-Harmony", "SRPBS")[k]]
            x, yv = t["predicted_sd"], t["observed_sd"]
            err = dict(xerr=[t["predicted_sd"] - t["pred_lo"], t["pred_hi"] - t["predicted_sd"]])
        elif thp is not None:
            t = thp
            x, yv = t["predicted_sd_pct"], t["observed_sd_pct"]
            err = dict(yerr=[t["observed_sd_pct"] - t["ci_lo"], t["ci_hi"] - t["observed_sd_pct"]])
            W, H = fig.get_size_inches()
            fig.text(THP_NOTE_X / W, (SQ_Y0 + SQ_SIDE) / H, thp_note(thp), ha="left", va="top", fontsize=7,
                     color=INK, linespacing=1.15)
        else:
            ax.text(0.5 * lim, 0.62 * lim, "pending", ha="center", color=MUTED, fontsize=7, style="italic",
                    bbox={"facecolor": "white", "edgecolor": "none"})
        if t is not None:
            ax.errorbar(x, yv, fmt="o", ms=3.5, color=BLUE, ecolor=BLUE, elinewidth=0.9, capsize=0, mec="white",
                        mew=0.5, zorder=3, **err)
            target = ("ON-Harmony", "SRPBS", "THP")[k]
            for xi, yi, st in zip(x, yv, t["structure"]):
                dx, dy, ha, va = PAPER_LABEL_OFFSET.get((target, st), (3, 3, "left", "bottom"))
                ax.annotate(SHORT[st], (xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                            color=INK, ha=ha, va=va, annotation_clip=True)
        ax.set_title(title, fontsize=7, pad=3, linespacing=1.1)
        ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal")
        ax.set_xticks(range(0, int(lim) + 1, 2))
        ax.set_yticks(range(0, int(lim) + 1, 2))
        ax.set_xlabel("Predicted SD, %", labelpad=2)
        if k == 0:
            ax.set_ylabel("Observed SD, %", labelpad=2)
        ax.spines[["top", "right"]].set_visible(False)


def paper_panel_c(fig, lev: pd.DataFrame) -> None:
    """SRPBS: repeat floor + site effect both segmenters see + site effect that depends on the segmenter, with the
    text columns of the full figure (models' share, fixed offset, panel b result on ON-Harmony and SRPBS)."""
    ax = _ax(fig, C_X0, C_Y0, C_X1, C_Y1)
    y = np.arange(len(S))
    parts = [("repeat_var", REPEAT), ("site_var_data", DATA), ("site_var_model", MODEL)]
    left = np.zeros(len(S))
    xmax = float((lev["repeat_var"] + lev["site_var_data"] + lev["site_var_model"]).max()) * 1.02
    min_w = 0.2 / (C_X1 - C_X0) * xmax  # a part carries its SD when it is at least 0.2 in long
    for col, colour in parts:
        w = lev[col].to_numpy()
        ax.barh(y, w, left=left, height=0.62, color=colour, edgecolor="white", linewidth=0.8)
        for yi, li, wi in zip(y, left, w):
            if wi > min_w:
                ax.text(li + wi / 2, yi, f"{np.sqrt(wi):.1f}", ha="center", va="center", fontsize=7,
                        color="white" if colour != REPEAT else INK)
        left = left + w
    ax.set_yticks(y, [NAME[s] for s in S])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xticks(range(0, int(xmax) + 1, 10))
    ax.set_xlabel("Variance of the volume error, %$^2$\n(numbers in bars: SD, %)", labelpad=2, linespacing=1.1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e6e5e0", lw=0.5)
    ax.set_axisbelow(True)

    def pct(v: float) -> str:
        return "0 %" if round(v) == 0 else f"{v:+.0f} %".replace("-", "−")

    cols = [("Models'\nshare", [f"{100 * v:.0f} %" for v in lev["model_share_of_site"]], MODEL, "bold"),
            ("Fixed\noffset", [pct(v) for v in lev["offset_pct"]], INK, "normal"),
            ("(b) on\nON-H", [MARK[v] for v in lev["transfer_ON-Harmony"]], INK, "normal"),
            ("(b) on\nSRPBS", [MARK[v] for v in lev["transfer_SRPBS"]], INK, "normal")]
    for xc, (head, vals, colour, weight) in zip(C_COLS, cols):
        xf = (xc - C_X0) / (C_X1 - C_X0)
        ax.text(xf, -0.55, head, transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontsize=7,
                color=MUTED, linespacing=1.1)
        for yi, v in zip(y, vals):
            ax.text(xf, yi, v, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7,
                    color=colour, fontweight=weight)
    xk = (PAPER_W - 0.04 - C_X0) / (C_X1 - C_X0)  # right-aligned under the two result columns
    ax.text(xk, len(S) - 0.1, "✓ inside interval\n▲ above  ▼ below", transform=ax.get_yaxis_transform(),
            ha="right", va="top", fontsize=7, color=MUTED, linespacing=1.1)
    n = lev[["n_sessions", "n_sites"]].iloc[0]
    W, H = fig.get_size_inches()
    fig.text(3.30 / W, 5.00 / H, f"SRPBS: FastSurfer and FreeSurfer 8 on the same\n{n['n_sessions']} sessions, "
             f"{n['n_sites']} sites", fontsize=7, color=MUTED, va="top", linespacing=1.1)
    fig.legend(handles=[Patch(color=REPEAT, label="Repeat floor (same scanner, other datasets)"),
                        Patch(color=DATA, label="Site effect both segmenters see"),
                        Patch(color=MODEL, label="Site effect that depends on the segmenter")],
               loc="upper left", bbox_to_anchor=(3.30 / W, 4.70 / H), frameon=False, fontsize=7, ncol=1,
               handlelength=1.2, handleheight=0.8, labelspacing=0.25, handletextpad=0.5, borderaxespad=0.0,
               borderpad=0.0)


def figure_paper(mats: dict, clos: pd.DataFrame, lev: pd.DataFrame, path: Path, thp) -> None:
    """Print-size Figure 3 (6.3 x 5.3 in) in the layout of figure(): a heatmaps, c SRPBS by segmenter (top row),
    b predicted vs observed with the THP square (bottom row). PNG (300 dpi) + PDF."""
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(PAPER_W, PAPER_H), dpi=300)
        paper_panel_a(fig, mats)
        paper_panel_c(fig, lev)
        paper_panel_b(fig, clos, thp)
        for x, y, text in [(0.03, 5.17, "a  Which errors move together"),
                           (3.30, 5.17, "c  Site effect: data or segmenter?"),
                           (0.03, 2.02, "b  Can the error on one dataset be predicted from the others?")]:
            fig.text(x / PAPER_W, y / PAPER_H, text, fontsize=8, fontweight="bold", va="baseline")
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)


def load_thp_verdict(arg: str):
    """--thp-verdict is a path to thp_rq5_verdict.tsv or the word 'pending'; there is no default. Returns the
    primary rows (all 8 scanners) or None for pending."""
    if arg == "pending":
        return None
    v = pd.read_csv(arg, sep="\t")
    need = {"structure", "role", "predicted_sd_pct", "observed_sd_pct", "ci_lo", "ci_hi", "result"}
    missing = need - set(v.columns)
    if missing:
        raise SystemExit(f"{arg}: missing columns {sorted(missing)}")
    prim = v[v["role"] == "primary"]
    if prim.empty or prim["structure"].duplicated().any():
        raise SystemExit(f"{arg}: expected one primary row per structure")
    return prim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("fig3-dir", "split", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--layout", choices=["full", "paper"], default="full",
                    help="full: the 12 x 7.6 in layout (default, unchanged); paper: the same layout at print "
                         "size, 6.3 x 5.3 in")
    ap.add_argument("--thp-verdict", default=None,
                    help="paper layout only, required there: path to thp_rq5_verdict.tsv, or 'pending'")
    a = ap.parse_args()
    if a.layout == "paper" and a.thp_verdict is None:
        raise SystemExit("--layout paper needs --thp-verdict <tsv|pending>; the THP square is never left out")
    thp = load_thp_verdict(a.thp_verdict) if a.layout == "paper" else None
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results are never overwritten")
    pairs = pd.read_csv(a.fig3_dir / "fig3a_correlations.tsv", sep="\t")
    clos = pd.read_csv(a.fig3_dir / "fig3b_closure.tsv", sep="\t")
    rep = pd.read_csv(a.fig3_dir / "fig3b_repeat_sd.tsv", sep="\t", index_col=0)
    lev = lever_table(pd.read_csv(a.split, sep="\t"), rep, clos)
    a.out.mkdir(parents=True)
    lev.to_csv(a.out / "fig3c_lever.tsv", sep="\t", float_format="%.4f")
    mats = {k: matrix(pairs, k) for k in MATRICES}
    if a.layout == "paper":
        figure_paper(mats, clos, lev, a.out / "figure3_v2_paper.png", thp)
    else:
        figure(mats, clos, lev, a.out / "figure3_v2.png")
    (a.out / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))


if __name__ == "__main__":
    main()
