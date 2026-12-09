"""Print-size layouts of the three main figures (v0.6, 2026-12-09: the 35d25e2 layouts redrawn at 6.3 in):
canvas size, minimum font size, nothing drawn outside the canvas, measured THP result shown, empty rows kept as
pending, no lever or preregistration wording. Synthetic inputs only."""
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
            if not ax.axison or not axis.get_visible():
                continue  # axis("off"): tick labels are never drawn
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



def _fake_brain(fig, ax, paper=False):
    """Stand-in for budget_brain_panel.make_brain_fn: one image and one label, no MRI read."""
    assert paper
    ax.imshow(np.zeros((4, 20)), aspect="auto")
    ax.axis("off")
    ax.text(0.5, 0.5, "brain", fontsize=7, transform=ax.transAxes)


def _fig1_paper_fig(monkeypatch, tmp_path, thp="verdict"):
    import budget_main_figure_v2 as mf
    from test_budget_sources_v2 import _figure_sources

    src = tmp_path / "sources_long.tsv"
    _figure_sources(1.4548).to_csv(src, sep="\t", index=False)
    figs = _capture(monkeypatch, mf)
    png = mf.figure_paper(tmp_path / "out", src, "protocol_split", _thp_verdict() if thp == "verdict" else None,
                          _fake_brain)
    assert png.exists() and png.with_suffix(".pdf").exists()
    fig = figs[-1]
    return mf, fig, [t.get_text() for t in _shown_texts(fig)], mf.values(_figure_sources(1.4548), "protocol_split")


def test_fig1_paper_layout_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    """The 35d25e2 layout at print size: every text >= 7 pt and inside the canvas (the legend included)."""
    mf, fig, _, (parts, rot, rnd) = _fig1_paper_fig(monkeypatch, tmp_path)
    _check_print_size(fig, mf.PAPER_W, mf.PAPER_H)
    assert fig.legends
    rend = fig.canvas.get_renderer()
    bb = fig.legends[0].get_window_extent(rend)
    assert bb.x0 >= -1 and bb.y1 <= fig.bbox.height + 1 and bb.x1 <= fig.bbox.width + 1
    t = pd.read_csv(tmp_path / "out" / "figure_values_paper.tsv", sep="\t")
    assert len(t) == sum(len(p) for p in parts.values()) + len(rot) + len(rnd)


def test_fig1_paper_has_old_layout_elements(monkeypatch, tmp_path):
    """Kate (2026-12-09): the 35d25e2 look: panels A-D, dataset subtitles, coverage grid, sub-bars, brain strip."""
    mf, fig, texts, _ = _fig1_paper_fig(monkeypatch, tmp_path)
    for kept in ("B  Bone", "C  Cortex", "D  Deep structures", "Sources measured", "Repeat", "Rounding",
                 mf.PAPER_ROT_LABEL, mf.PAPER_ROUND_LABEL):
        assert kept in texts, kept
    assert any(t.startswith("A  Within-person SD by region") for t in texts)
    for _, members in mf.PAPER_GROUPS:
        for _, name, subtitle in members:
            assert name in texts and subtitle in texts, (name, subtitle)
    assert sum(1 for ax in fig.axes if ax.images) == 1  # the brain strip
    # v0.7 (Kate, "render first"): the brain strip is panel A, above every bar panel and above the legend
    brain = next(ax for ax in fig.axes if ax.images)
    rend = fig.canvas.get_renderer()
    assert all(brain.get_position().y0 >= ax.get_position().y1 for ax in fig.axes if ax is not brain
               and not ax.images and ax.get_position().y1 < 0.99)
    assert brain.get_position().y0 * fig.bbox.height >= fig.legends[0].get_window_extent(rend).y1 - 1
    heights = {round(r.get_height(), 6) for ax in fig.axes for r in ax.patches}
    assert mf.PAPER_STYLE["sub_h"] in heights  # rotation / rounding sub-bars are drawn


def test_fig1_paper_thp_row_shows_measured_verdict_and_maclaren_pending(monkeypatch, tmp_path):
    """RQ5 has run: the THP row states the measured hippocampus result; Maclaren stays as a pending row."""
    _, _, texts, _ = _fig1_paper_fig(monkeypatch, tmp_path)
    joined = " ".join(texts)
    for name in ("Maclaren", "THP", "Not yet in the budget", "pending"):
        assert name in texts, name
    assert "predicted 2.00%, observed 2.20%" in joined  # synthetic hippocampus row of _thp_verdict
    assert "prediction inside" in joined
    assert "RQ5 test pending" not in joined and "held out for RQ5" not in joined
    assert "Traveling Human Phantom" not in joined


def test_fig1_paper_thp_row_explicit_pending(monkeypatch, tmp_path):
    _, _, texts, _ = _fig1_paper_fig(monkeypatch, tmp_path, thp=None)
    assert "RQ5 test pending" in texts and "held out for RQ5" in texts


def test_fig1_thp_verdict_argument_has_no_default(monkeypatch, tmp_path):
    import budget_main_figure_v2 as mf

    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "full", "--layout", "paper", "--out", str(out),
                                      "--sources", "s.tsv"])
    with pytest.raises(SystemExit):
        mf.main()
    assert not out.exists()


def test_fig1_paper_part_labels_do_not_touch_totals(monkeypatch, tmp_path):
    """Regression (2026-12-09): ON-Harmony "2.9" sat flush against "3.0%" at 7 pt."""
    mf, fig, _, _ = _fig1_paper_fig(monkeypatch, tmp_path)
    rend = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(rend)) for t in _shown_texts(fig)
             if t.get_text().replace(".", "").replace("%", "").isdigit()]
    for i, (ta, a) in enumerate(boxes):
        for tb, b in boxes[i + 1:]:
            if abs(a.y0 - b.y0) < 1:  # same row
                assert a.x1 + 1 <= b.x0 or b.x1 + 1 <= a.x0, (ta, tb)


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


def _thp_verdict():
    """Synthetic primary rows in the column layout of thp_rq5_verdict.tsv."""
    import budget_fig3_v2 as f3

    return pd.DataFrame([dict(structure=s, prediction_set="all 8 scanners", role="primary",
                              predicted_sd_pct=2.0 + 0.3 * k, observed_sd_pct=2.2 + 0.2 * k, ci_lo=1.5 + 0.2 * k,
                              ci_hi=3.0 + 0.2 * k, result="inside") for k, s in enumerate(f3.S)])


def test_fig3_paper_layout_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    import budget_fig3_v2 as f3

    mats, clos, lev = _fig3_inputs()
    figs = _capture(monkeypatch, f3)
    path = tmp_path / "figure3_v2_paper.png"
    f3.figure_paper(mats, clos, lev, path, _thp_verdict())
    assert path.exists() and path.with_suffix(".pdf").exists()
    assert len(figs) == 1  # no separate appendix figure any more
    text = _check_print_size(figs[-1], f3.PAPER_W, f3.PAPER_H)
    for gone in ("lever", "preregist", "result pending", "phantom travelers"):
        assert gone not in text.lower(), gone


def test_fig3_paper_has_old_layout_elements(monkeypatch, tmp_path):
    """Kate (2026-12-09): the 35d25e2 look: a heatmaps with colour bar, b three squares, c SRPBS bars + columns."""
    import budget_fig3_v2 as f3

    mats, clos, lev = _fig3_inputs()
    figs = _capture(monkeypatch, f3)
    f3.figure_paper(mats, clos, lev, tmp_path / "figure3_v2_paper.png", _thp_verdict())
    fig = figs[-1]
    texts = [t.get_text() for t in _shown_texts(fig)]
    joined = " | ".join(texts)
    for kept in ("a  Which errors move together", "b  Can the error on one dataset be predicted from the others?",
                 "Spearman correlation", "Models'\nshare", "Fixed\noffset", "(b) on\nON-H", "(b) on\nSRPBS",
                 "Repeat floor (same scanner, other datasets)", "Site effect both segmenters see",
                 "Site effect that depends on the segmenter", "White matter"):
        assert kept in joined, kept
    assert any(t.startswith("c  ") for t in texts)
    assert sum(1 for ax in fig.axes if ax.images) == 2  # two heatmaps
    titles = [ax.get_title() for ax in fig.axes]
    assert "Observed on THP, held out\n(scanner part from ON-Harmony)" in titles
    thp_ax = fig.axes[titles.index("Observed on THP, held out\n(scanner part from ON-Harmony)")]
    assert any(len(ln.get_xdata()) == len(f3.S) for ln in thp_ax.lines)  # one point per structure
    assert "RQ5, hippocampus:\npredicted 2.00%\nobserved 2.20%" in joined
    assert "prediction inside" in joined


def test_fig3_paper_thp_square_drawn_as_pending_never_dropped(monkeypatch, tmp_path):
    """Kate (2026-12-09): an empty dataset is never dropped from a figure; it is drawn as pending."""
    import budget_fig3_v2 as f3

    mats, clos, lev = _fig3_inputs()
    figs = _capture(monkeypatch, f3)
    f3.figure_paper(mats, clos, lev, tmp_path / "figure3_v2_paper.png", None)
    texts = [t.get_text() for t in _shown_texts(figs[-1])]
    assert "pending" in texts and not any(t.startswith("RQ5, hippocampus") for t in texts)
    titles = [ax.get_title() for ax in figs[-1].axes]
    assert "Observed on THP, held out\n(scanner part from ON-Harmony)" in titles



def test_fig3_thp_verdict_argument_has_no_default(tmp_path):
    import budget_fig3_v2 as f3

    assert f3.load_thp_verdict("pending") is None
    bad = tmp_path / "v.tsv"
    pd.DataFrame(dict(structure=["hippocampus"], role=["primary"])).to_csv(bad, sep="	", index=False)
    with pytest.raises(SystemExit):
        f3.load_thp_verdict(str(bad))
    good = tmp_path / "g.tsv"
    _thp_verdict().to_csv(good, sep="	", index=False)
    assert len(f3.load_thp_verdict(str(good))) == len(f3.S)
    out = tmp_path / "o"
    sys.argv = ["x", "--fig3-dir", str(tmp_path), "--split", str(good), "--out", str(out), "--layout", "paper"]
    with pytest.raises(SystemExit):
        f3.main()
    assert not out.exists()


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


def test_tex_figure_panels_match_restored_layouts():
    """Fig 1: brain strip is panel A, bars B-D (v0.7); Fig 6 has a (heatmaps), b (prediction), c (SRPBS); the
    appendix copies of the brain strip and heatmaps are gone; Fig 5 keeps its v0.5 layout (five structures in b,
    all nine in the appendix figure)."""
    tex = _paper_tex()
    cap1 = tex[tex.index(r"\caption{Error budget of brain"):tex.index(r"\label{fig:budget}")]
    assert "Panel A: within-person" in cap1 and "Panels B to D" in cap1 and "Panel D" not in cap1
    assert "Maclaren" in cap1 and "pending" in cap1 and "RQ5 result" in cap1
    cap5 = tex[tex.index(r"\maybefig{fig2_segmenters.png}"):tex.index(r"\label{fig:segmenters}")]
    assert "For five structures" in cap5 and r"Figure~\ref{fig:segmenters_all}" in cap5
    assert r"\label{fig:segmenters_all}" in tex
    assert (Path(__file__).resolve().parents[1] / "midl2027" / "fig2_all_structures.png").exists()
    cap3 = tex[tex.index(r"\maybefig{fig3_correlation.png}"):tex.index(r"\label{fig:correlation}")]
    for panel in ("(a) Spearman", "(b) Observed", "(c) Variance"):
        assert panel in cap3, panel
    assert "Models' share" in cap3
    for gone in ("fig:brainstrip", "fig:heatmaps", "fig_brain_strip.png", "fig3_heatmaps.png"):
        assert gone not in tex, gone
    for png in ("fig_brain_strip.png", "fig3_heatmaps.png"):
        assert not (Path(__file__).resolve().parents[1] / "midl2027" / png).exists()
    assert r"Figure~\ref{fig:correlation}b)" in tex  # C8 / C9: the prediction squares
    assert r"Figure~\ref{fig:correlation}c uses" in tex  # SRPBS appendix: the bars


def test_brain_strip_and_3d_render_share_the_violet_map():
    """Kate (2026-12-09): the brain colour is violet again, in the Fig 1 strip and in the 3D render."""
    root = Path(__file__).resolve().parents[1] / "analysis"
    panel = (root / "budget_brain_panel.py").read_text(encoding="utf-8")
    assert 'from_list("violet", ["#ece8fc", "#bcaff3", "#8a74ea", "#5a3fc9", "#2c1c6e"])' in panel
    assert "bluegrey" not in panel.split("CMAP =")[1].splitlines()[0]
    render = (root / "extension_render_budget3d_v7.py").read_text(encoding="utf-8")
    assert "from budget_brain_panel import CMAP" in render
    assert "from extension_render_figures import CMAP" not in render


def test_tex_cited_figure_labels_exist():
    import re

    tex = _paper_tex()
    labels = set(re.findall(r"\\label\{(fig:[^}]+)\}", tex))
    refs = set(re.findall(r"\\ref\{(fig:[^}]+)\}", tex))
    assert refs <= labels, refs - labels


def test_figure_scripts_have_no_lever_or_preregistered_in_paper_layouts():
    root = Path(__file__).resolve().parents[1] / "analysis"
    for name, marker in (("budget_fig3_v2.py", "# ---- print-size layout"),
                         ("budget_main_figure_v2.py", "# ---- print-size layout"),
                         ("fig2_decomposition_v3.py", "# ---- print-size layout")):
        src = (root / name).read_text(encoding="utf-8")
        paper = src[src.index(marker):]
        paper = paper[:paper.index("def main")] if "def main" in paper else paper
        low = paper.lower().replace("lever_table", "")
        assert "lever" not in low and "preregist" not in low, name



def test_tex_has_no_em_dashes_or_preregistration_wording():
    tex = _paper_tex().lower()
    assert "—" not in tex and "---" not in tex
    assert "preregist" not in tex and "pre-regist" not in tex and "lever" not in tex


def test_tex_thp_result_reported_not_pending():
    tex = _paper_tex()
    assert "has not been run" not in tex
    assert "no volume from it has been read" not in tex
    assert r"\label{sec:rq5rule}" in tex and "1.89" in tex
