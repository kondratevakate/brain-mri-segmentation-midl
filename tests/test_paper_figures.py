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
    png = mf.figure_paper(tmp_path / "out", src, "protocol_split")
    assert png.exists() and png.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], mf.PAPER_W, mf.PAPER_H)
    # explanatory text and the empty rows stay out of the print layout
    for gone in ("image rotation, not in total", "rounding, part of the repeat", "Sources measured per dataset",
                 "Maclaren", "Traveling Human Phantom", "SRPBS: the files", "≈"):
        assert gone not in text, gone
    for kept in ("SIMON", "MR-ART", "a", "b", "c"):
        assert kept in text
    # the values table is the same as in the full layout
    t = pd.read_csv(tmp_path / "out" / "figure_values_paper.tsv", sep="\t")
    parts, rot, rnd = mf.values(_figure_sources(1.4548), "protocol_split")
    assert len(t) == sum(len(p) for p in parts.values()) + len(rot) + len(rnd)


def _fig1_paper_fig(monkeypatch, tmp_path):
    import budget_main_figure_v2 as mf
    from test_budget_sources_v2 import _figure_sources

    src = tmp_path / "sources_long.tsv"
    _figure_sources(1.4548).to_csv(src, sep="\t", index=False)
    figs = _capture(monkeypatch, mf)
    mf.figure_paper(tmp_path / "out", src, "protocol_split")
    fig = figs[-1]
    return mf, fig, [t.get_text() for t in _shown_texts(fig)], mf.values(_figure_sources(1.4548), "protocol_split")


def test_fig1_paper_no_brain_strip_and_no_panel_d(monkeypatch, tmp_path):
    """v2 layout (Kate, 2026-12-09): the brain strip moved to the appendix; the main figure has bar panels only."""
    mf, fig, texts, _ = _fig1_paper_fig(monkeypatch, tmp_path)
    assert "d" not in texts
    assert not any("Within-person SD by region" in t for t in texts)
    assert len(fig.axes) == len(mf.COLS)  # one axes per bar column, no image axes
    assert not any(ax.images for ax in fig.axes)


def test_fig1_paper_no_dataset_subtitles(monkeypatch, tmp_path):
    mf, _, texts, _ = _fig1_paper_fig(monkeypatch, tmp_path)
    for _, members in mf.PAPER_GROUPS:
        for _, name, subtitle in members:
            assert name in texts
            assert subtitle not in texts, subtitle
    assert not any("people" in t or "scanners," in t for t in texts if t not in [g for g, _ in mf.PAPER_GROUPS])


def test_fig1_paper_one_bar_per_dataset_without_sub_bars(monkeypatch, tmp_path):
    """Rotation and rounding are in the caption and the TSV, not drawn: every bar row has one bar height."""
    from matplotlib.patches import Rectangle

    mf, fig, texts, (parts, rot, rnd) = _fig1_paper_fig(monkeypatch, tmp_path)
    for (k, c), v in list(rot.items()) + list(rnd.items()):
        assert mf.fmt_pct(v) not in texts or any(mf.fmt_pct(np.sqrt(sum(x * x for x in p.values()))) == mf.fmt_pct(v)
                                                 for p in parts.values()), (k, c, v)
    heights = {round(r.get_height(), 6) for ax in fig.axes for r in ax.patches if isinstance(r, Rectangle)}
    assert heights == {mf.PAPER_STYLE["bar_h"]}
    t = pd.read_csv(tmp_path / "out" / "figure_values_paper.tsv", sep="\t")
    assert {"rotation_apart", "rounding_inside_repeat"} <= set(t.source)  # values kept for the caption


def test_fig1_paper_totals_only_no_numbers_inside_parts(monkeypatch, tmp_path):
    mf, _, texts, (parts, _, _) = _fig1_paper_fig(monkeypatch, tmp_path)
    numbers = [t for t in texts if t.endswith("%") and t[0].isdigit()]
    totals = {mf.fmt_pct(np.sqrt(sum(v * v for v in p.values()))) for p in parts.values()}
    assert numbers and set(numbers) <= totals
    part_labels = {f"{v:.1f}" for p in parts.values() if len(p) > 1 for v in p.values()}
    assert not part_labels & set(texts)


def test_fig1_brain_strip_is_its_own_appendix_figure(monkeypatch, tmp_path):
    import budget_main_figure_v2 as mf

    calls = []

    def fake_brain(fig, ax, paper=False):
        calls.append(paper)
        ax.text(0.5, 0.5, "brain", fontsize=7)

    figs = _capture(monkeypatch, mf)
    png = mf.figure_brain_paper(tmp_path, fake_brain)
    assert png.name == "budget_brain_strip_paper.png" and png.exists() and png.with_suffix(".pdf").exists()
    assert calls == [True]
    assert tuple(np.round(figs[-1].get_size_inches(), 3)) == (mf.PAPER_BRAIN_W, mf.PAPER_BRAIN_H)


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


def test_fig2_paper_x_axis_years_only_and_five_structures_without_k(monkeypatch, tmp_path):
    """v2 layout (Kate, 2026-12-09): panel a labels sessions by year only; panel b has 5 structures, no k=."""
    import fig2_decomposition_v3 as f2

    summ, ex, tta, labels = _fig2_inputs()
    figs = _capture(monkeypatch, f2)
    f2.figure_v3c_paper(summ, ex, tta, labels, "hippocampus", tmp_path / "f.png")
    fig = figs[-1]
    ax_a, ax_b = fig.axes[0], fig.axes[1]
    assert [t.get_text() for t in ax_a.get_xticklabels()] == [l.split()[0] for l in labels]
    assert all(t.get_rotation() == 0 for t in ax_a.get_xticklabels())
    names = dict(f2.STRUCTURES)
    assert [t.get_text() for t in ax_b.get_yticklabels()] == [names[k] for k in f2.PAPER_B_STRUCTURES]
    assert "k=" not in " ".join(t.get_text() for t in _shown_texts(fig))


def test_fig2_year_labels_rejects_labels_without_year():
    import fig2_decomposition_v3 as f2

    assert f2.year_labels(["2001 T5", "2018 Achieva dStream"]) == ["2001", "2018"]
    with pytest.raises(ValueError, match="year"):
        f2.year_labels(["T5 2001"])


def test_fig2_appendix_panel_b_keeps_all_structures_with_k(monkeypatch, tmp_path):
    import fig2_decomposition_v3 as f2

    summ, _, _, _ = _fig2_inputs()
    figs = _capture(monkeypatch, f2)
    path = tmp_path / "b_full.png"
    f2.figure_v3c_b_full(summ, "hippocampus", path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], f2.B_FULL_W, f2.B_FULL_H)
    assert text.count("(k=") == len(f2.STRUCTURES)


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
    text = _check_print_size(figs[-2], f3.PAPER_W, f3.PAPER_H)  # figs[-1] is the appendix heatmap figure
    for gone in ("lever", "Models'", "data or models", "?", "(b) on", "inside interval"):
        assert gone not in text, gone
    for kept in ("Between-site variance on SRPBS", "Same-scanner repeat (other datasets)",
                 "Site effect seen by both segmenters", "Site effect that differs between them", "Offset"):
        assert kept in text, kept


def test_fig3_paper_one_row_two_panels_no_heatmaps_no_thp(monkeypatch, tmp_path):
    """v2 layout (Kate, 2026-12-09): one row (a predicted vs observed, b SRPBS); heatmaps go to the appendix;
    the empty THP panel is not drawn until RQ5 has run."""
    import budget_fig3_v2 as f3

    mats, clos, lev = _fig3_inputs()
    figs = _capture(monkeypatch, f3)
    path = tmp_path / "figure3_v2_paper.png"
    f3.figure_paper(mats, clos, lev, path)
    main, heat = figs[-2], figs[-1]
    texts = [t.get_text() for t in _shown_texts(main)]
    assert "a" in texts and "b" in texts and "c" not in texts
    assert not any(ax.images for ax in main.axes)
    assert not any("Traveling Human Phantom" in t or "THP" in t or "pending" in t for t in texts)
    assert len(main.axes) == 3  # two scatter squares and the bar panel
    bottoms = {round(ax.get_position().y0, 3) for ax in main.axes}
    assert len(bottoms) == 1  # one row
    assert path.with_name("figure3_v2_paper_heatmaps.png").exists()
    _check_print_size(heat, f3.HEAT_W, f3.HEAT_H)
    assert sum(1 for ax in heat.axes if ax.images) == 2


def test_fig3_rho_label_drops_leading_zero_and_uses_true_minus():
    import budget_fig3_v2 as f3

    assert f3.rho_label(0.523) == ".52"
    assert f3.rho_label(-0.4) == "−.40"
    assert f3.rho_label(0.05) == ".05"


def test_fig3_source_avoids_preregistration_wording():
    """Regression (2026-12-08): the THP panel title said 'phantom travelers' and 'preregistered test'."""
    src = (Path(__file__).resolve().parents[1] / "analysis" / "budget_fig3_v2.py").read_text(encoding="utf-8")
    assert "preregist" not in src.lower()
    assert "phantom travelers" not in src.lower()


# ---- Paper text must match the figure panels ----

def _paper_tex():
    return (Path(__file__).resolve().parents[1] / "midl2027" / "midl27.tex").read_text(encoding="utf-8")


def test_tex_fig3_references_use_only_panels_a_and_b():
    tex = _paper_tex()
    assert r"\ref{fig:correlation}c" not in tex
    assert "reserved for the held-out" not in tex
    assert r"\label{fig:heatmaps}" in tex and r"\ref{fig:heatmaps}" in tex


def test_tex_fig1_caption_has_no_panel_d_and_appendix_figures_exist():
    tex = _paper_tex()
    cap = tex[tex.index(r"\caption{Error budget of brain"):tex.index(r"\label{fig:budget}")]
    assert "(D)" not in cap and "Panel D" not in tex
    for label in ("fig:brainstrip", "fig:segmenters_all", "fig:heatmaps"):
        assert rf"\label{{{label}}}" in tex
    for png in ("fig_brain_strip.png", "fig2_all_structures.png", "fig3_heatmaps.png"):
        assert (Path(__file__).resolve().parents[1] / "midl2027" / png).exists()


def test_tex_has_no_em_dashes_or_preregistration_wording():
    tex = _paper_tex().lower()
    assert "—" not in tex and "---" not in tex
    assert "preregist" not in tex and "pre-regist" not in tex and "lever" not in tex
