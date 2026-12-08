"""Print-size layouts of the three main figures (2026-12-08): canvas size, minimum font size, nothing drawn
outside the canvas, and the withdrawn Figure 3c framing is gone. Synthetic inputs only."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.text import Text  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _capture(monkeypatch, module):
    """Keep the figure the module closes, so the test can inspect it."""
    figs = []
    monkeypatch.setattr(module.plt, "close", lambda fig=None: figs.append(fig))
    return figs


def _shown_texts(fig):
    """Every non-empty visible text artist that is drawn; tick labels only for major ticks inside the view
    limits (an axis keeps stale tick objects that are never drawn)."""
    fig.canvas.draw()
    tick_texts, drawn_ticks = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_texts.update({id(tick.label1), id(tick.label2)})
            lo, hi = sorted(axis.get_view_interval())
            for loc, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels()):
                if lo - 1e-9 <= loc <= hi + 1e-9:
                    drawn_ticks.append(lab)
    out = [t for t in fig.findobj(Text) if id(t) not in tick_texts] + drawn_ticks
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def _check_print_size(fig, w, h, min_pt=7.0):
    assert tuple(np.round(fig.get_size_inches(), 3)) == (w, h)
    rend = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = _shown_texts(fig)
    assert texts
    for t in texts:
        assert t.get_fontsize() >= min_pt - 1e-9, (t.get_text(), t.get_fontsize())
        assert t.get_fontfamily()[0] in ("DejaVu Sans", "sans-serif"), t.get_fontfamily()
        bb = t.get_window_extent(rend)
        assert bb.x0 >= -1 and bb.y0 >= -1 and bb.x1 <= W + 1 and bb.y1 <= H + 1, (t.get_text(), bb)
    return " | ".join(t.get_text() for t in texts)


def test_fig1_paper_layout_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    import budget_main_figure_v2 as mf
    from test_budget_sources_v2 import _figure_sources

    src = tmp_path / "sources_long.tsv"
    _figure_sources(1.4548).to_csv(src, sep="\t", index=False)
    figs = _capture(monkeypatch, mf)
    png = mf.figure_paper(tmp_path / "out", src, "protocol_split", brain_fn=None)
    assert png.exists() and png.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], mf.PAPER_W, mf.PAPER_H)
    # explanatory text and the empty rows stay out of the print layout
    for gone in ("image rotation, not in total", "rounding, part of the repeat", "Sources measured per dataset",
                 "Maclaren", "Traveling Human Phantom", "SRPBS: the files", "≈"):
        assert gone not in text, gone
    for kept in ("SIMON", "MR-ART", "a", "b", "c", "d"):
        assert kept in text
    # the values table is the same as in the full layout
    t = pd.read_csv(tmp_path / "out" / "figure_values_paper.tsv", sep="\t")
    parts, rot, rnd = mf.values(_figure_sources(1.4548), "protocol_split")
    assert len(t) == sum(len(p) for p in parts.values()) + len(rot) + len(rnd)


def test_fig1_paper_columns_fit_labels():
    """Same rule as the full layout: every label ends inside its column and the last tick stays 1% inside."""
    import budget_main_figure_v2 as mf

    parts = {("simon", c): {"repeat": 1.4, "scanner": 3.0} for c in mf.COLS}
    parts[("mrart", "amygdala")] = {"motion": 10.3}
    sub = {("simon", c): ("rotation", 0.3) for c in mf.COLS}
    with plt.rc_context(mf.PAPER_RC):
        xlim = mf.fit_xlim(parts, sub, layout="paper")
        fig = plt.figure(figsize=(mf.PAPER_W, mf.PAPER_H), dpi=300)
        axes = mf.paper_axes(fig, xlim)
        fits = {c: mf.draw_column(axes[c], c, parts, sub, xlim[c], mf.PAPER_LAY, mf.PAPER_STYLE) for c in mf.COLS}
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        for c in mf.COLS:
            inv = axes[c].transData.inverted()
            right = max(inv.transform((t.get_window_extent(rend).x1, 0))[0] for t in fits[c])
            assert right <= xlim[c] - mf.PAPER_COL_GAP + 0.05, c
            assert max(axes[c].get_xticks()) <= xlim[c] - 1.0 + 1e-9, c
        plt.close(fig)
    assert xlim["amygdala"] > 10.3


def _fig2_inputs():
    import fig2_decomposition_v3 as f2

    rows = []
    for i, (key, title) in enumerate(f2.STRUCTURES):
        s = 0.2 + 0.07 * i
        rows.append(dict(structure=key, display_name=title, k_methods=9, shared_share_of_variance=s,
                         share_ci_lo=max(s - 0.2, 0), share_ci_hi=min(s + 0.2, 1)))
    summ = pd.DataFrame(rows)
    sessions = [f"ses-{i:03d}" for i in range(9)]
    rng = np.random.default_rng(0)
    ex = pd.DataFrame(rng.normal(0, 3, (9, 9)), index=sessions, columns=[f"m{j}" for j in range(9)])
    ex["all_methods_mean"] = ex.mean(axis=1)
    tta = pd.DataFrame({s: f2.box_stats(rng.normal(0, 0.4, 28)) for s in sessions}).T
    labels = ["2001 T5", "2010 Achieva", "2014 TrioTim", "2015 SonataVision", "2016 Intera", "2017 Prisma fit",
              "2018 Prisma fit", "2018 TrioTim", "2018 Achieva dStream"]  # the SIMON session labels
    return summ, ex, tta, labels


def test_fig2_paper_layout_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    import fig2_decomposition_v3 as f2

    summ, ex, tta, labels = _fig2_inputs()
    figs = _capture(monkeypatch, f2)
    path = tmp_path / "fig2_v3c_paper.png"
    f2.figure_v3c_paper(summ, ex, tta, labels, "hippocampus", path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], f2.PAPER_W, f2.PAPER_H)
    for gone in ("Whose change is it?", "orange =", "grey =", "blue =", "the scan (shared by all segmenters)"):
        assert gone not in text, gone
    assert "?" not in text


def test_fig2_main_v3c_rejects_unknown_layout(tmp_path):
    import fig2_decomposition_v3 as f2

    with pytest.raises(ValueError, match="layout"):
        f2.main_v3c("a", "b", "c", "d", str(tmp_path), "1", "10", layout="wide")


def _fig3_inputs():
    import budget_fig3_v2 as f3

    S = f3.S
    pairs = []
    for name in f3.MATRICES:
        for i in range(6):
            for j in range(i + 1, 6):
                r = 0.6 - 0.2 * j if S[j] != "lateral_ventricles" else -0.5
                pairs.append(dict(set=name, a=S[i], b=S[j], rho=r, ci_lo=r - 0.2, ci_hi=r + 0.2, n_rows=54,
                                  n_units=9))
    mats = {k: f3.matrix(pd.DataFrame(pairs), k) for k in f3.MATRICES}
    clos = []
    for target in ("ON-Harmony", "SRPBS"):
        for k, s in enumerate(S):
            clos.append(dict(variant="primary", target=target, structure=s, predicted_sd=2 + k, pred_lo=1.5 + k,
                             pred_hi=2.8 + k, observed_sd=2.5 + 0.8 * k, observed_vs_interval="inside"))
    clos = pd.DataFrame(clos)
    split = pd.DataFrame(dict(structure=S, site_var_common=[6.0, 12.2, 20.1, 11.2, 6.0, 13.3],
                              site_var_tool=[2.0, 3.6, 6.5, 0.55, 0.4, 8.0],
                              offset_fs8_vs_fastsurfer_pct=[1.0, 7.6, -10.4, -3.1, -0.3, 22.6], n_sessions=86,
                              n_sites=10))
    rep = pd.DataFrame({"MyConnectome": 1.0, "SIMON": 1.2, "ON-Harmony": 1.1}, index=S)
    return mats, clos, f3.lever_table(split, rep, clos)


def test_fig3_paper_layout_neutral_wording_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    import budget_fig3_v2 as f3

    mats, clos, lev = _fig3_inputs()
    figs = _capture(monkeypatch, f3)
    path = tmp_path / "figure3_v2_paper.png"
    f3.figure_paper(mats, clos, lev, path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], f3.PAPER_W, f3.PAPER_H)
    for gone in ("lever", "Models'", "data or models", "?", "(b) on", "inside interval"):
        assert gone not in text, gone
    for kept in ("Between-site variance on SRPBS, two segmenters", "Same-scanner repeat (other datasets)",
                 "Site effect shared by FastSurfer and FreeSurfer 8", "Site effect that differs between them",
                 "Fixed\noffset"):
        assert kept in text, kept


def test_fig3_rho_label_drops_leading_zero_and_uses_true_minus():
    import budget_fig3_v2 as f3

    assert f3.rho_label(0.523) == ".52"
    assert f3.rho_label(-0.4) == "−.40"
    assert f3.rho_label(0.05) == ".05"


def test_fig3_titles_name_thp_and_avoid_preregistration_wording():
    """Regression (2026-12-08): the THP panel title said 'phantom travelers' and 'preregistered test'."""
    src = (Path(__file__).resolve().parents[1] / "analysis" / "budget_fig3_v2.py").read_text(encoding="utf-8")
    assert "preregist" not in src.lower()
    assert "phantom travelers" not in src.lower()
    assert "Traveling Human Phantom" in src
