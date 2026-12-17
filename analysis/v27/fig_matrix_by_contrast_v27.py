"""Main-text Figure 3, v27 draft: hippocampus segmenter x scanner residuals, scanners ordered by the measured
cortex / white matter intensity ratio (gm_wm).

  left   SIMON, 9 segmenters x 9 sessions: unchanged from fig_matrix_by_contrast.png
         (matrix_order.draw_side(..., bars=False) on the run matrix_order_v1_20261211 read; same data, same ticks,
         same cell pixels)
  right  SRPBS, 7 segmenters x 9 sites (UTO excluded): the existing run matrix_srpbs_tool_site_A_c7
         (matrix_srpbs_segmenter_site.py; its config.json names the inputs). Replaces the old one-row
         "FS 8 minus FastSurfer" panel. Site ticks: site code and gm_wm from properties_srpbs_site_aggregates.tsv.

SRPBS is credentialed: only site-level aggregate tables are read (residuals.tsv / summary.json of the matrix run,
the figure CSV, shared_fraction.tsv, properties_srpbs_site_aggregates.tsv); no per-subject rows, no images.

The canvas is fixed at the old figure's size (2352 x 771 px at 300 dpi, no bbox cropping) and the SIMON heatmap is
placed on the old figure's pixel box, so the page layout of \\maybefig[0.92\\linewidth] does not change.

Asserts: SIMON order, values, ticks and interaction SD equal the old figure's source run; the drawn SRPBS residuals
equal the matrix run and the run's figure CSV; their SD equals 2.056 (tol 1e-3) and the config / shared table;
the output PNG has the old pixel size; the SIMON half of the new PNG matches the old PNG.

    python -I fig_matrix_by_contrast_v27.py --simon-order-dir DIR --srpbs-fig DIR --old-png PNG
        --out-stem midl2027/fig_matrix_by_contrast_v27 --values-csv NEW_DIR/values.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "v24_p1"))
import matrix as mx  # noqa: E402
import matrix_order as mo  # noqa: E402

STRUCTURE = "hippocampus"
TOL = 1e-3
SRPBS_SD_EXPECTED = 2.056
VMAX = 6.0
DPI = 300
# Geometry of the old figure (matrix_order.draw_side(..., bars=False), 8.6 x 2.45 in, saved with bbox_inches="tight",
# pad 0.1 in), read from that call; re-running it reproduces fig_matrix_by_contrast.png byte for byte.
OLD_FIG_IN = (8.6, 2.45)
OLD_TIGHT_IN = (0.0984722222222223, -0.056744452842160016, 7.64152777777778, 2.3727444528421597)  # x0, y0, w, h
OLD_PAD_IN = 0.1
OLD_SIMON_AX = (0.125, 0.12804081289889158, 0.3509963768115943, 0.6983540476990258)  # heatmap, figure fraction
# the old title sits on the (empty) bar axes above the heatmap; the new titles use the same box as an anchor
OLD_TITLE_AX = (0.125, 0.8412025529056096, 0.3509963768115943, 0.03879744709439037)
FIG_W_IN = OLD_TIGHT_IN[2] + 2 * OLD_PAD_IN               # 7.8415 in -> 2352 px
FIG_H_IN = OLD_TIGHT_IN[3] + 2 * OLD_PAD_IN               # 2.5727 in -> 771 px
W_PX, H_PX = 2352, 771
# SIMON heatmap in the new canvas, inches from the bottom-left corner (the old box shifted by the crop origin)
SIMON_IN = (OLD_SIMON_AX[0] * OLD_FIG_IN[0] - (OLD_TIGHT_IN[0] - OLD_PAD_IN),
            OLD_SIMON_AX[1] * OLD_FIG_IN[1] - (OLD_TIGHT_IN[1] - OLD_PAD_IN),
            OLD_SIMON_AX[2] * OLD_FIG_IN[0], OLD_SIMON_AX[3] * OLD_FIG_IN[1])
TITLE_IN = (OLD_TITLE_AX[0] * OLD_FIG_IN[0] - (OLD_TIGHT_IN[0] - OLD_PAD_IN),
            OLD_TITLE_AX[1] * OLD_FIG_IN[1] - (OLD_TIGHT_IN[1] - OLD_PAD_IN),
            OLD_TITLE_AX[2] * OLD_FIG_IN[0], OLD_TITLE_AX[3] * OLD_FIG_IN[1])
ROW_IN = SIMON_IN[3] / 9                                   # 0.19 in per segmenter row
# old SIMON heatmap pixel box in the old PNG (top-left origin, end exclusive), measured on the file
SIMON_BOX = {"x0": 323, "x1": 1229, "y0": 117, "y1": 630}
# new SRPBS heatmap: same top and row height as SIMON, 7 rows; x in inches
SRPBS_X0_IN, SRPBS_X1_IN = 1600 / DPI, 2342 / DPI


def resid_sd(r: np.ndarray) -> float:
    return float(np.sqrt((r ** 2).sum() / ((r.shape[0] - 1) * (r.shape[1] - 1))))


def check(name: str, mine: float, theirs: float, tol: float = TOL) -> str:
    if abs(mine - theirs) > tol:
        raise SystemExit(f"FAIL {name}: {mine} vs {theirs}")
    return f"OK {name}: {mine:.4f} vs {theirs:.4f}"


def simon_panel(order_dir: Path, log: list) -> dict:
    """Rebuild exactly what matrix_order.draw_side drew for SIMON in matrix_order_v1_20261211."""
    cfg = json.loads((order_dir / "config.json").read_text())
    ds = mo.load_run(Path(cfg["inputs"]["simon_run"]))
    p = pd.read_csv(order_dir / "properties_simon.tsv", sep="\t", index_col=0)
    order = list(p.sort_values("gm_wm").index)
    if order != cfg["order_simon"]:
        raise SystemExit(f"FAIL SIMON order {order} != old config {cfg['order_simon']}")
    log.append("OK SIMON session order equals the old figure's config")
    if float(cfg["vmax"]) != VMAX:
        raise SystemExit("FAIL old vmax is not 6")
    meta = ds["meta"]
    meta["scanner_tick"] = {s: meta["scanner_tick"][s] for s in order}
    tools = meta["tool_order"]
    if tools != list(mx.SIMON_TOOLS):
        raise SystemExit(f"FAIL SIMON tool order {tools}")
    v = ds["res"][ds["res"].structure == STRUCTURE].pivot(index="tool", columns="scanner",
                                                          values="residual").loc[tools, order]
    ticks = []
    for t, s in zip(mx.tick_labels(meta, order), order):      # the tick() of draw_side
        w = t.split(" ")
        ticks.append("\n".join([w[0], " ".join(w[1:-2]), " ".join(w[-2:]), f"{p.at[s, 'gm_wm']:.2f}"]))
    sd = ds["overall"][STRUCTURE]["interaction_sd"]
    log.append(check("SIMON drawn residual SD vs run summary", resid_sd(v.to_numpy()), sd))
    return {"v": v, "ticks": ticks, "ylab": [mx.TOOL_LABEL.get(t, t) for t in tools], "sd": sd,
            "title": f"{meta['short']}, {mx.TITLES[STRUCTURE].lower()}, 9 sessions; interaction SD {sd:.2f}%",
            "source": cfg["inputs"]["simon_run"]}


def srpbs_panel(fig_dir: Path, log: list) -> dict:
    cfg = json.loads((fig_dir / "config.json").read_text())
    inp = cfg["inputs"]
    sites, tools = cfg["site_order"], cfg["rows"]
    if "UTO" in sites or len(sites) != 9 or len(tools) != 7:
        raise SystemExit(f"FAIL SRPBS layout: {sites} x {tools}")
    ds = mo.load_run(Path(inp["matrix_run"]))
    v = ds["res"][ds["res"].structure == STRUCTURE].pivot(index="tool", columns="scanner",
                                                          values="residual").loc[tools, sites]
    csv = pd.read_csv(fig_dir / "fig_matrix_srpbs_segmenter_site.csv", index_col=0)
    labels = [mx.TOOL_LABEL.get(t, t) for t in tools]
    drawn = csv.loc[labels, sites].to_numpy(float)
    d = float(np.abs(drawn - v.to_numpy()).max())
    if d > TOL:
        raise SystemExit(f"FAIL SRPBS run residuals differ from the figure CSV by {d}")
    log.append(f"OK SRPBS run residuals equal the run's figure CSV (max diff {d:.1e})")
    sd = resid_sd(v.to_numpy())
    log.append(check("SRPBS drawn residual SD vs expected 2.056", sd, SRPBS_SD_EXPECTED))
    log.append(check("SRPBS drawn residual SD vs config", sd, cfg["interaction_sd"]))
    log.append(check("SRPBS drawn residual SD vs run summary", sd, ds["overall"][STRUCTURE]["interaction_sd"]))
    sh = pd.read_csv(inp["shared"], sep="\t")
    sh = sh[(sh.dataset == "srpbs") & (sh.tool_set == cfg["tool_set"]) & (sh.structure == STRUCTURE)].iloc[0]
    log.append(check("SRPBS drawn residual SD vs shared_fraction.tsv", sd, sh.interaction_sd))
    log.append(check("SRPBS shared fraction vs config", float(sh.shared_fraction), cfg["shared_fraction"]))
    props = pd.read_csv(inp["properties"], sep="\t", index_col=0)
    gm = props.loc[sites, "gm_wm"]
    if list(gm.sort_values(kind="stable").index) != sites:
        raise SystemExit("FAIL SRPBS site order is not ascending gm_wm")
    d = float(np.abs(gm.to_numpy() - csv.loc["gm_wm ratio", sites].to_numpy(float)).max())
    if d > TOL:
        raise SystemExit(f"FAIL gm_wm of properties and figure CSV differ by {d}")
    log.append("OK SRPBS sites ordered by gm_wm; ratios equal the run's figure CSV")
    return {"v": v, "ticks": [f"{s}\n{gm[s]:.2f}" for s in sites], "ylab": labels, "sd": sd,
            "shared_fraction": float(sh.shared_fraction),
            "title": f"SRPBS, {mx.TITLES[STRUCTURE].lower()}, 9 sites, 7 tools; interaction SD {sd:.2f}%",
            "source": str(fig_dir)}


def _axes_in(fig, x, y, w, h):
    """Axes from a box in inches from the bottom-left corner."""
    return fig.add_axes([x / FIG_W_IN, y / FIG_H_IN, w / FIG_W_IN, h / FIG_H_IN])


def _heatmap(ax, v: np.ndarray, ylab: list, ticks: list):
    im = ax.imshow(v, cmap=mx._cmap(), vmin=-VMAX, vmax=VMAX, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                    color="#ffffff" if abs(v[i, j]) > 0.6 * VMAX else mx.INK)
    ax.set_yticks(range(v.shape[0]))
    ax.set_yticklabels(ylab, fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(range(v.shape[1]))
    ax.set_xticklabels(ticks, fontsize=5.6)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.5, v.shape[1] - 0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def draw(simon: dict, srpbs: dict, stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": mx.INK2,
                         "xtick.color": mx.INK2, "ytick.color": mx.INK2, "text.color": mx.INK})
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI)
    axl = _axes_in(fig, *SIMON_IN)
    _heatmap(axl, simon["v"].to_numpy(), simon["ylab"], simon["ticks"])
    tl = _axes_in(fig, *TITLE_IN)
    tl.axis("off")
    tl.set_title(simon["title"], loc="left", fontsize=7.5)
    top = SIMON_IN[1] + SIMON_IN[3]
    axr = _axes_in(fig, SRPBS_X0_IN, top - 7 * ROW_IN, SRPBS_X1_IN - SRPBS_X0_IN, 7 * ROW_IN)
    im = _heatmap(axr, srpbs["v"].to_numpy(), srpbs["ylab"], srpbs["ticks"])
    # title at the old title height, starting at the left edge of the row labels (longer than the heatmap)
    fig.canvas.draw()
    lab_x0 = min(t.get_window_extent().x0 for t in axr.get_yticklabels()) / DPI
    tr = _axes_in(fig, lab_x0, TITLE_IN[1], SRPBS_X1_IN - lab_x0, TITLE_IN[3])
    tr.axis("off")
    tr.set_title(srpbs["title"], loc="left", fontsize=7.5)
    # horizontal colour bar under the SRPBS ticks
    cax = _axes_in(fig, SRPBS_X0_IN + 0.2, (H_PX - 655) / DPI, SRPBS_X1_IN - SRPBS_X0_IN - 0.4, 23 / DPI)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("tool-specific residual (log %)", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(stem.with_suffix(".png"), dpi=DPI)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def compare_simon_half(old_png: Path, new_png: Path, log: list) -> None:
    from PIL import Image
    old = np.asarray(Image.open(old_png).convert("RGB")).astype(int)
    new = np.asarray(Image.open(new_png).convert("RGB")).astype(int)
    if new.shape != old.shape:
        raise SystemExit(f"FAIL pixel size {new.shape[1]}x{new.shape[0]} != old {old.shape[1]}x{old.shape[0]}")
    log.append(f"OK pixel size {new.shape[1]}x{new.shape[0]} equals the old figure")
    b = SIMON_BOX
    cells = np.abs(old[b["y0"]:b["y1"], b["x0"]:b["x1"]] - new[b["y0"]:b["y1"], b["x0"]:b["x1"]])
    half = np.abs(old[:, :1260] - new[:, :1260])
    frac_cells = float((cells.max(axis=2) > 0).mean())
    frac_half = float((half.max(axis=2) > 0).mean())
    if frac_cells > 0:
        raise SystemExit(f"FAIL SIMON heatmap pixels differ from the old PNG in {100 * frac_cells:.2f}% of pixels")
    log.append(f"OK SIMON heatmap pixels vs old PNG: {100 * frac_cells:.3f}% differ; whole left half "
               f"(x < 1260 px, labels, ticks, title): {100 * frac_half:.3f}% differ")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon-order-dir", "srpbs-fig", "old-png", "out-stem", "values-csv"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    stem = a.out_stem.with_suffix("")
    for f in (stem.with_suffix(".png"), stem.with_suffix(".pdf"), a.values_csv):
        if f.resolve() == a.old_png.resolve():
            raise SystemExit("refusing to overwrite the old figure")
    if a.values_csv.exists():
        raise SystemExit(f"{a.values_csv} exists; values go to a new folder")
    log: list = []
    simon, srpbs = simon_panel(a.simon_order_dir, log), srpbs_panel(a.srpbs_fig, log)
    draw(simon, srpbs, stem)
    compare_simon_half(a.old_png, stem.with_suffix(".png"), log)
    rows = []
    for name, p in (("SIMON", simon), ("SRPBS", srpbs)):
        for t, lab in zip(p["v"].index, p["ylab"]):
            for s, tick in zip(p["v"].columns, p["ticks"]):
                rows.append({"panel": name, "tool": lab, "column": s, "column_label": tick.replace("\n", " "),
                             "residual_logpct": p["v"].at[t, s], "drawn": f"{p['v'].at[t, s]:+.1f}"})
    a.values_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.values_csv, index=False, float_format="%.4f")
    (a.values_csv.parent / "config.json").write_text(json.dumps({
        "inputs": {k: str(x) for k, x in vars(a).items()}, "simon_source": simon["source"],
        "srpbs_source": srpbs["source"], "simon_interaction_sd": simon["sd"], "srpbs_interaction_sd": srpbs["sd"],
        "srpbs_shared_fraction": srpbs["shared_fraction"], "vmax": VMAX, "px": [W_PX, H_PX], "dpi": DPI,
        "checks": log, "command": sys.argv}, indent=1))
    print("\n".join(log))


if __name__ == "__main__":
    main()
