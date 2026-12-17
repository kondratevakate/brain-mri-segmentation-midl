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


def _ds4332_tsv(tmp_path, cells=None):
    """Synthetic motion_by_cell.tsv (columns used by budget_main_figure_v2.ds004332_parts); the nod / PMC off / wore
    cell carries 9.9, 20.4, 2.5 and 4.7 for hippocampus, amygdala, thalamus and cortex."""
    sd = {"hippocampus": 9.9, "amygdala": 20.4, "thalamus": 2.5, "cortex": 4.7}
    cells = cells or [("a_all", "nod", "off", "wore"), ("a_all", "nod", "on", "wre"), ("c_without_flagged", "nod", "off", "wore")]
    rows = [dict(variant=v, condition=c, pmc=pm, rec=r, short=st, sd_pct=val if (v, c, pm, r) == ("a_all", "nod", "off", "wore") else 1.0)
            for v, c, pm, r in cells for st, val in sd.items()]
    path = tmp_path / "motion_by_cell.tsv"
    pd.DataFrame(rows).to_csv(path, sep="	", index=False)
    return path


def _fig1_paper_fig(monkeypatch, tmp_path, thp="verdict"):
    import budget_main_figure_v2 as mf
    from test_budget_sources_v2 import _figure_sources

    src = tmp_path / "sources_long.tsv"
    _figure_sources(1.4548).to_csv(src, sep="\t", index=False)
    figs = _capture(monkeypatch, mf)
    png = mf.figure_paper(tmp_path / "out", src, "protocol_split", _thp_verdict() if thp == "verdict" else None,
                          _fake_brain, _ds4332_tsv(tmp_path))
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
    assert len(t) == sum(len(p) for p in parts.values()) + len(rot) + len(rnd) + 4  # v0.21: + 4 ds004332 cells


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
    """Without Maclaren and THP rows in the sources table both rows stay pending; the THP row states the verdict."""
    _, _, texts, _ = _fig1_paper_fig(monkeypatch, tmp_path)
    joined = " ".join(texts)
    for name in ("Maclaren", "THP", "Held-out test (RQ5)", "pending", "3 people, 40 scans each"):
        assert name in texts, name
    assert "not segmented yet" not in joined and "Not yet in the budget" not in joined
    assert "predicted 2.00%, observed 2.20%" in joined  # synthetic hippocampus row of _thp_verdict
    assert "prediction inside" in joined
    assert "RQ5 test pending" not in joined and "held out for RQ5" not in joined
    assert "Traveling Human Phantom" not in joined


def _with_maclaren_thp(df, thp_hip=(1.7256, 0.7601)):
    import budget_main_figure_v2 as mf

    rows = [("Maclaren", st, "repeat", 1.0 + 0.1 * i) for st, i in mf.STRUCT_I.items()]
    for st in mf.STRUCT_I:
        rep, sca = thp_hip if st == "hippocampus" else (1.5, 1.0)
        rows += [("THP", st, "repeat", rep), ("THP", st, "scanner", sca)]
    return pd.concat([df, pd.DataFrame(rows, columns=df.columns)], ignore_index=True)


def test_fig1_paper_draws_maclaren_and_thp_bars_from_the_sources_table(monkeypatch, tmp_path):
    """v0.14 (Kate accepted the Maclaren QC): both rows carry numbers from sources_long.tsv, no pending text; the
    THP hippocampus bar adds up to the observed RQ5 SD (anchor)."""
    import budget_main_figure_v2 as mf
    from test_budget_sources_v2 import _figure_sources

    src = tmp_path / "sources_long.tsv"
    df = _with_maclaren_thp(_figure_sources(1.4548))
    df.to_csv(src, sep="	", index=False)
    parts, _, _ = mf.values(df, "protocol_split")
    assert parts[("maclaren", "hippocampus")] == {"repeat": pytest.approx(1.0)}
    assert set(parts[("thp", "cortex")]) == {"repeat", "scanner"}
    thp = _thp_verdict()
    thp.loc[thp.structure == "hippocampus", "observed_sd_pct"] = float(np.hypot(1.7256, 0.7601))
    figs = _capture(monkeypatch, mf)
    mf.figure_paper(tmp_path / "out", src, "protocol_split", thp, _fake_brain, _ds4332_tsv(tmp_path))
    texts = [t.get_text() for t in _shown_texts(figs[-1])]
    # v0.21: no row is pending; ds004332 draws the nod / PMC off / wore cell (Kate 2026-12-10, decision 1a)
    assert "pending" not in texts and mf.DS004332_PAPER_TEXT not in texts and "ds004332" in texts
    assert "22 people, nodding, no correction" in texts and "20.4%" in texts and "9.9%" in texts
    assert "Maclaren" in texts and "Held-out test (RQ5)" in texts
    t = pd.read_csv(tmp_path / "out" / "figure_values_paper.tsv", sep="	")
    parts, rot, rnd = mf.values(df, "protocol_split")
    assert len(t) == sum(len(p) for p in parts.values()) + len(rot) + len(rnd) + 4  # v0.21: + 4 ds004332 cells
    assert {"maclaren", "thp"} <= set(t["dataset"])


def test_fig1_paper_thp_anchor_fails_on_mismatch(monkeypatch, tmp_path):
    import budget_main_figure_v2 as mf
    from test_budget_sources_v2 import _figure_sources

    src = tmp_path / "sources_long.tsv"
    _with_maclaren_thp(_figure_sources(1.4548)).to_csv(src, sep="	", index=False)
    _capture(monkeypatch, mf)
    with pytest.raises(SystemExit, match="anchor"):
        mf.figure_paper(tmp_path / "out", src, "protocol_split", _thp_verdict(), _fake_brain, _ds4332_tsv(tmp_path))


def test_thp_parts_add_up_to_residual_and_site_with_person_by_site(tmp_path):
    import budget_sources_v2 as bs

    rows = [dict(structure=st, component=c, sd_pct=v) for st in bs.STRUCT
            for c, v in (("person", 5.0), ("scanner", 0.6), ("ps", 0.8), ("residual", 1.7))]
    f = tmp_path / "c.tsv"
    pd.DataFrame(rows).to_csv(f, sep="	", index=False)
    p = bs.thp_parts(f)
    assert p["hippocampus"]["repeat"] == pytest.approx(1.7) and p["cortex"]["scanner"] == pytest.approx(1.0)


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


def test_fig1_ds004332_argument_has_no_default(monkeypatch, tmp_path):
    """v0.21: the paper layout never falls back to a default motion_by_cell.tsv; the path must be passed."""
    import budget_main_figure_v2 as mf

    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "full", "--layout", "paper", "--out", str(out),
                                      "--sources", "s.tsv", "--myc-skull", "protocol_split", "--thp-verdict", "pending"])
    with pytest.raises(SystemExit):
        mf.main()
    assert not out.exists()


def test_fig1_ds004332_parts_read_the_nod_pmc_off_wore_cell(tmp_path):
    import budget_main_figure_v2 as mf

    parts = mf.ds004332_parts(_ds4332_tsv(tmp_path))
    assert parts[("ds004332", "hippocampus")] == {"motion": pytest.approx(9.9)}
    assert parts[("ds004332", "amygdala")] == {"motion": pytest.approx(20.4)}
    assert ("ds004332", "skull") not in parts  # not measured, drawn as n.m.
    with pytest.raises(SystemExit, match="rows"):
        mf.ds004332_parts(_ds4332_tsv(tmp_path, cells=[("a_all", "nod", "on", "wre")]))


def test_fig1_ds004332_skull_parts_read_one_nod_pmc_off_wore_row(tmp_path):
    """v0.25: the ds004332 skull cell comes from skull_cell.tsv (one row, the nod / PMC off / wore cell);
    any other cell or row count is refused, so the drawn 0.15% cannot come from the wrong condition."""
    import budget_main_figure_v2 as mf

    good = tmp_path / "skull_cell.tsv"
    pd.DataFrame({"cell": ["nod / PMC off / wore"], "n": [22], "sd_pct": [0.15]}).to_csv(good, sep="\t", index=False)
    assert mf.ds004332_skull_parts(good) == {("ds004332", "skull"): {"motion": pytest.approx(0.15)}}
    wrong = tmp_path / "wrong.tsv"
    pd.DataFrame({"cell": ["nod / PMC on / wore"], "n": [22], "sd_pct": [0.1]}).to_csv(wrong, sep="\t", index=False)
    with pytest.raises(SystemExit, match="not the nod"):
        mf.ds004332_skull_parts(wrong)
    two = tmp_path / "two.tsv"
    pd.DataFrame({"cell": ["nod / PMC off / wore"] * 2, "sd_pct": [0.15, 0.2]}).to_csv(two, sep="\t", index=False)
    with pytest.raises(SystemExit, match="one row"):
        mf.ds004332_skull_parts(two)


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
    parts[("ds004332", "amygdala")] = {"motion": 20.4}  # v0.21: the widest bar of the paper figure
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
    assert xlim["amygdala"] > 20.4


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
    f2.figure_v3c_paper(summ, ex, tta, labels, 7, "hippocampus", path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    _check_print_size(figs[-1], f2.PAPER_W, f2.PAPER_H)


def test_fig2_paper_has_old_layout_elements(monkeypatch, tmp_path):
    """Kate (2026-12-09): the 35d25e2 look: full session labels, colour texts in a, all structures with k in b."""
    import fig2_decomposition_v3 as f2

    summ, ex, tta, labels = _fig2_inputs()
    figs = _capture(monkeypatch, f2)
    f2.figure_v3c_paper(summ, ex, tta, labels, 7, "hippocampus", tmp_path / "f.png")
    fig = figs[-1]
    ax_a, ax_b = fig.axes[0], fig.axes[1]
    assert [t.get_text() for t in ax_a.get_xticklabels()] == labels
    text = " | ".join(t.get_text() for t in _shown_texts(fig))
    # v0.19 (Kate): only a short legend inside panel a; the details are in the caption
    flat = text.replace("\n", " ")
    for kept in ("b  Whose change is it?", "segmentation tools (9)", "average of 9", "rotation range",
                 "the scan (shared", "by all tools)", "the tool"):
        assert kept in flat, kept
    assert "segmenter" not in flat.lower()  # Kate, 2026-12-12: "segmentation tool(s)" / "tool(s)" in figures
    assert ax_a.get_legend() is not None and not fig.legends  # legend inside the axes, no side block
    assert "Original scan" not in flat and "One person" not in flat
    assert "test-time" not in flat and "box 25-75" not in flat  # rotated copies only; TTA was not run
    names = [f"{t} (k=9)" for _, t in f2.STRUCTURES]
    assert [t.get_text() for t in ax_b.get_yticklabels()] == names[::-1] or \
        [t.get_text() for t in ax_b.get_yticklabels()] == names
    assert text.count("(k=") == len(f2.STRUCTURES)


def test_fig2_main_has_no_appendix_figure():
    import fig2_decomposition_v3 as f2

    assert not hasattr(f2, "figure_v3c_b_full")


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
    for kept in ("a  Which discrepancies move together", "b  Can the discrepancy on one dataset be predicted from the others?",
                 "Spearman correlation", "Models'\nshare", "Fixed\noffset", "(b) on\nON-H", "(b) on\nSRPBS",
                 "Repeat floor (same scanner, other datasets)", "Site effect both segmentation tools see",
                 "Site effect that depends on the segmentation tool", "White matter"):
        assert kept in joined, kept
    assert "segmenter" not in joined.lower()  # Kate, 2026-12-12: "segmentation tool(s)" in figures
    assert any(t.startswith("c  ") for t in texts)
    assert sum(1 for ax in fig.axes if ax.images) == 2  # two heatmaps
    titles = [ax.get_title() for ax in fig.axes]
    assert "Observed on THP, held out\n(scanner part from ON-Harmony)" in titles
    thp_ax = fig.axes[titles.index("Observed on THP, held out\n(scanner part from ON-Harmony)")]
    assert any(len(ln.get_xdata()) == len(f3.S) for ln in thp_ax.lines)  # one point per structure
    # v0.14 (Kate): no note of the expected value next to the THP square; the square itself shows the result
    assert "RQ5, hippocampus" not in joined and "prediction inside" not in joined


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
    appendix copies of the brain strip, heatmaps and Fig 5b are gone; Fig 5 has the v0.6 layout (all nine
    structures with k in b, v0.8)."""
    tex = _paper_tex()
    # Overleaf v1249 caption start (d48f7bd)
    cap1 = tex[tex.index(r"\caption{Sources of discrepancy in volumetric"):tex.index(r"\label{fig:budget}")]
    assert "Panel A: within-person" in cap1 and "Panels B to D" in cap1 and "Panel D" not in cap1
    # v0.14: Maclaren has numbers; v0.18: only ds004332 is pending
    cap1 = _fig1_caption_and_details(tex)  # v0.22: row notes in Appendix app:fig1
    assert "Maclaren" in cap1 and "pending" not in cap1.replace("ds004332 is pending", "") and "held-out" in cap1
    cap5 = tex[tex.index(r"\maybefig{fig2_segmenters.png}"):tex.index(r"\label{fig:segmenters}")]
    assert "For each structure" in cap5 and "segmenters_all" not in cap5  # v0.8: all nine structures in Fig 5b
    cap3 = tex[tex.index(r"{fig3_correlation.png}"):tex.index(r"\label{fig:correlation}")]
    for panel in ("(a) Spearman", "(b) Observed", r"(c) \acsp{SD} in the bars"):  # v0.9: shorter (c)
        assert panel in cap3, panel
    assert "Models' share" in cap3
    for gone in ("fig:brainstrip", "fig:segmenters_all", "fig:heatmaps", "fig_brain_strip.png",
                 "fig2_all_structures.png", "fig3_heatmaps.png"):
        assert gone not in tex, gone
    for png in ("fig_brain_strip.png", "fig2_all_structures.png", "fig3_heatmaps.png"):
        assert not (Path(__file__).resolve().parents[1] / "midl2027" / png).exists()
    assert r"Figure~\ref{fig:correlation}b)" in tex  # RQ5 results: the prediction squares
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


# ---- v0.9 (review M11, M12, M13): print-size Fig 2 and Fig 4, abbreviations defined -------------------------------

def test_fig2_render_paper_layout_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    """Review M13 (2026-12-09): the 3D render printed text at about 4 pt; the print layout keeps >= 7 pt."""
    import extension_render_budget3d_v7 as r3

    figs = _capture(monkeypatch, r3)
    ss, h, w = 2, 72, 100
    ids = np.full((h * ss, w * ss), -1)
    for k in range(len(r3.IDS)):  # one block per structure, so every label has an anchor
        ids[10 * ss:20 * ss, (5 + 12 * k) * ss:(15 + 12 * k) * ss] = k
    imgs = [np.ones((h, w, 3)) for _ in r3.SOURCES]
    path = tmp_path / "fig_budget_3d_paper.png"
    r3.draw_paper(imgs, ids, [0.21, 0.76, 0.15], ss, path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], r3.PAPER_W, r3.PAPER_H)
    for kept in ("skull cap: 0.21%", "H Hippocampus", "Spread of the whole-structure volume"):
        assert kept in text, kept


def test_fig2_render_imports_without_simpleitk(monkeypatch):
    """2026-12-17: the Fig 2 layout test failed at random because the render imported mrart_bone_smoke, whose
    top-level SimpleITK import is blocked by Windows Application Control on some runs. The render needs only
    shell_mask, so it must import with SimpleITK unavailable."""
    for name in ("SimpleITK", "mrart_bone_smoke", "extension_render_budget3d_v7"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "SimpleITK", None)  # makes "import SimpleITK" raise ImportError
    import extension_render_budget3d_v7 as r3
    import mrart_bone_smoke as bs

    assert r3.shell_mask is bs.shell_mask
    with pytest.raises(ImportError):
        bs.to_sitk(np.zeros((2, 2, 2)))


def test_fig2_render_layout_has_no_default():
    import extension_render_budget3d_v7 as r3

    with pytest.raises(SystemExit):
        r3.main("m", "b", "s", "o", "wide")


def _mrart_table(n=40):
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"sid": [f"sub-{i // 2:03d}_acq-headmotion{1 + i % 2}" for i in range(n)],
                      "radiologist_score": rng.integers(1, 4, n),
                      "visibly_broken": [i < 3 for i in range(n)]})
    import mrart_bone_summary as mbs

    for col in mbs.MEASURES:
        d[col] = rng.normal(0, 0.3 if col.startswith("skull") else 4, n)
    return d


def test_fig4_mrart_paper_layout_size_fonts_and_no_clipping(monkeypatch, tmp_path):
    """Review M13 (2026-12-09): the MR-ART figure printed text at about 4 to 5 pt; the print layout keeps >= 7 pt."""
    import mrart_bone_summary as mbs

    d = _mrart_table()
    tsv = tmp_path / "bone_vs_brain_all.tsv"
    d.to_csv(tsv, sep="\t", index=False)
    figs = _capture(monkeypatch, mbs)
    png = mbs.paper_figure(tsv, tmp_path / "out")
    assert png.exists() and png.with_suffix(".pdf").exists()
    text = _check_print_size(figs[-1], mbs.PAPER_W, mbs.PAPER_H)
    assert f"{np.median(d.cortex_pct.abs()):.2f}%" in text  # the medians stay above the boxes
    assert "95th pct" not in text


def test_fig4_mrart_paper_figure_needs_new_folder(tmp_path):
    import mrart_bone_summary as mbs

    tsv = tmp_path / "t.tsv"
    _mrart_table().to_csv(tsv, sep="\t", index=False)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        mbs.paper_figure(tsv, tmp_path / "out")


def _caption(tex, label):
    end = tex.index(r"\label{" + label + "}")
    return tex[tex.rindex(r"\caption{", 0, end):end]


def _fig1_caption_and_details(tex):
    """v0.22 (Kate, 14 pages): the Fig 1 caption keeps how to read it; its row notes moved to the 'Caption details'
    paragraph of Appendix app:fig1. Checks of those notes read both. v0.23: red \\pending{...} placeholders are
    stripped here; tests/test_pending_markers.py lists them and fails on them with MIDL_FINAL=1."""
    import re

    # v0.33 (Kate R1): Appendix app:fig1 is split into \paragraph{} items; read it from its label.
    start = tex.index(r"\label{app:fig1}")
    # v0.27: Appendix app:fig1 was condensed into one run of row notes; read it up to the next section.
    text = _caption(tex, "fig:budget") + tex[start:tex.index("\\section{", start)]
    return re.sub(r"\\pending\{[^{}]*\}", "", text)


def test_fig6_abbreviations_in_figure_are_defined_in_caption():
    """Review M11 (2026-12-09): Fig 6c printed "ON-H", never defined."""
    src = (Path(__file__).resolve().parents[1] / "analysis" / "budget_fig3_v2.py").read_text(encoding="utf-8")
    cap = _caption(_paper_tex(), "fig:correlation")
    for short, full in (("ON-H", "ON-Harmony"), ("Hip", "hippocampus"), ("Amy", "amygdala"), ("Tha", "thalamus"),
                        ("Ctx", "cortex"), ("WM", "white matter"), ("Vent", "lateral ventricles")):
        if short in src:
            assert f"{short}, {full}" in cap, short


def test_fig1_abbreviations_and_dkt_are_defined():
    """Review M12 (2026-12-09): DKT was only ever printed short (short form only) and the panel A labels were undefined."""
    import re

    import budget_brain_panel as bp

    tex = _paper_tex()
    cap = _caption(tex, "fig:budget")
    for short in bp.DEEP_SHORT.values():
        assert re.search(rf"\b{short}, [a-z]", cap), short
    body = tex[tex.index(r"\acresetall"):]
    first = re.search(r"\\ac[a-z]*\{DKT\}", body).group(0)
    assert first in (r"\ac{DKT}", r"\acl{DKT}", r"\acf{DKT}"), first  # first use spells it out
    assert r"\acl{DKT} (\acs{DKT})" in cap or r"\acf{DKT}" in cap  # floats move: the caption spells it out too


def test_tex_review_v07_must_rows():
    """Review v0.7 must rows applied in v0.9 (2026-12-09)."""
    tex = _paper_tex()
    assert r"\section{Results (exploratory)}" not in tex and r"\section{Results}" in tex  # M2
    assert tex.index("Between the already-seen datasets") < tex.index(r"On the held-out \ac{THP}, the pre-specified".replace("THP}", "THP} ($N=5$)"))  # M1
    assert "a failure is strong" not in tex  # M9
    assert r"scanner 3.10\%, residual 0.92\%" in tex  # M10
    assert r"\citep{Tustison2021ANTsX}" in tex  # M4
    assert "different structures are not independent" not in tex  # M6: the wrong explanation is gone
    assert "barely moves" not in _caption(tex, "fig:budget") and "barely moves" not in tex[tex.index(r"\section{Discussion}"):]  # M7
    assert "Maclaren" in _fig1_caption_and_details(tex)  # M3 rejected: empty rows stay as pending
    bib = (Path(__file__).resolve().parents[1] / "midl2027" / "extension.bib").read_text(encoding="utf-8")
    assert "{for the CIMA-Q group and the CCNA group}" in bib


# ---- v0.10 (2026-12-09): Fig 2 leader lines, Fig 4 symlog ticks --------------------------------------------------

# Label anchors of the real render (ON-Harmony sub-03286, OXF3TRI001), as fractions of the panel (x right, y down).
_REAL_ANCHORS = {"Skull cap": (0.635, 0.107), "Cortex": (0.234, 0.485), "Lateral ventricles": (0.407, 0.559),
                 "Thalamus": (0.567, 0.589), "Hippocampus": (0.577, 0.749), "Amygdala": (0.494, 0.748)}


def _render_leaders_cross_labels(monkeypatch, png, labels):
    import extension_render_budget3d_v7 as r3

    monkeypatch.setattr(r3, "PAPER_LABELS", labels)
    figs = _capture(monkeypatch, r3)
    ss, h, w = 2, 216, 300
    ids = np.full((h * ss, w * ss), -1)
    for name, (fx, fy) in _REAL_ANCHORS.items():  # small block per structure, centred on the real anchor
        cy, cx = int(fy * h * ss), int(fx * w * ss)
        ids[cy - 4:cy + 5, cx - 4:cx + 5] = r3.IDS.index(name)
    r3.draw_paper([np.ones((h, w, 3)) for _ in r3.SOURCES], ids, [0.21, 0.76, 0.15], ss, png)
    fig = figs[-1]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    anns = [t for t in fig.axes[0].texts if hasattr(t, "arrow_patch") and t.arrow_patch is not None]
    assert len(anns) == len(labels)
    crossings = []
    for a in anns:
        verts = a.arrow_patch.get_path().vertices  # display coordinates after a draw
        pts = np.concatenate([np.linspace(verts[i], verts[i + 1], 50) for i in range(len(verts) - 1)])
        for b in anns:
            bb = Text.get_window_extent(b, rend).padded(-1.0)  # text only (an Annotation's extent adds its arrow)
            if bb.count_contains(pts):
                crossings.append((a.get_text(), b.get_text()))
    markers = [t for t in fig.axes[0].texts if t not in anns and len(t.get_text()) == 1]  # circled letter codes
    assert len(markers) == len(labels)
    for b in anns:
        bb = Text.get_window_extent(b, rend)
        for m in markers:
            if bb.overlaps(m.get_bbox_patch().get_window_extent(rend)):
                crossings.append((m.get_text(), b.get_text()))
    return crossings


def test_fig2_render_leader_lines_cross_no_label(monkeypatch, tmp_path):
    """v0.10 (2026-12-09): in v0.9 the "V Lateral ventricles" label sat under the S marker and next to its own leader
    line, which read as a line crossing the label. No leader line may run through a label, no marker may touch one."""
    import extension_render_budget3d_v7 as r3

    assert _render_leaders_cross_labels(monkeypatch, tmp_path / "new.png", dict(r3.PAPER_LABELS)) == []
    old = dict(r3.PAPER_LABELS, **{"Lateral ventricles": ((0.99, 0.84), "right")})  # the v0.9 position
    assert _render_leaders_cross_labels(monkeypatch, tmp_path / "old.png", old) != []


def test_fig4_symlog_ticks_are_thinned(monkeypatch, tmp_path):
    """v0.10 (2026-12-09): ticks 5/10/20/50 sat less than a text line apart at print size."""
    import mrart_bone_summary as mbs

    tsv = tmp_path / "t.tsv"
    _mrart_table().to_csv(tsv, sep="\t", index=False)
    figs = _capture(monkeypatch, mbs)
    mbs.paper_figure(tsv, tmp_path / "out")
    fig = figs[-1]
    fig.canvas.draw()
    ax2 = fig.axes[1]
    assert 10 not in ax2.get_yticks() and -10 not in ax2.get_yticks()
    rend = fig.canvas.get_renderer()
    boxes = sorted((t.get_window_extent(rend) for t in ax2.get_yticklabels() if t.get_text()), key=lambda b: b.y0)
    gaps = [b.y0 - a.y1 for a, b in zip(boxes, boxes[1:])]
    assert min(gaps) > 0, gaps  # no two tick labels touch


def test_tex_keeps_only_rq_content_and_rq5_per_structure_wording():
    """Kate (2026-12-09): the paper keeps only RQ1-5 content (time-of-day and negative-control exposures removed);
    v0.14: RQ5 is read per structure, with no global "refuted" or "not confirmed" in the abstract and RQ5 results;
    the GE MR750 explanation is a hypothesis in the Discussion only."""
    tex = _paper_tex()
    low = tex.lower()
    for gone in ("lunar", "geomagnetic", "matzka2021", "nakamura2015", "time of day", "negative control"):
        assert gone not in low, gone
    assert "not confirmed" not in low
    assert "held without" not in low
    abstract = tex[tex.index(r"\begin{abstract}"):tex.index(r"\end{abstract}")]
    c9 = tex[tex.index(r"\subsection{Additivity of the Components (RQ5)}"):tex.index(r"\section{Discussion}")]
    # Kate 2026-12-10 (decision 1, W1): RQ5 results lead with the pre-specified refutation for the hippocampus
    # and name the 3 of 6 structures outside the interval; this supersedes v0.14.
    # v0.24 P0 (Kate, 2026-12-10): no "error budget"; the abstract keeps only one sentence on the held-out test.
    assert "refuted additivity for the hippocampus" in c9 and "3.23" in c9 and "1.89" in c9
    assert "Three of six structures" in c9
    assert "cortex" in c9 and "white matter" in c9 and "uninformative interval" in c9
    # Petros row (2026-12-11): "did not add up" -> "were not additive"
    assert "not additive for the hippocampus" in abstract and "3.23" not in abstract
    assert "budget" not in abstract.lower() and "primary outcome" not in abstract
    for part in (abstract, c9):
        assert "MR750" not in part and "1.34" not in part and "0 of 12" not in part
    assert "over-predicted" in c9
    disc = tex[tex.index(r"\section{Discussion}"):tex.index(r"\section{Limitations}")]
    # v0.23: the MR750 hypothesis was tested post hoc (RQ2, Appendix app:details); the Discussion cites that test
    assert "1.34" in disc and "post hoc" in disc and "not tested separately" not in disc
    bib = (Path(__file__).resolve().parents[1] / "midl2027" / "extension.bib").read_text(encoding="utf-8")
    assert "Matzka2021" not in bib and "Nakamura2015" not in bib


def test_tex_results_have_no_claim_numbers():
    """Kate (2026-12-09, v0.12): findings sit under one heading per RQ, without C1-C9 labels or bold run-ins."""
    import re

    tex = _paper_tex()
    assert not re.search(r"\bC[1-9]\b", tex)
    results = tex[tex.index(r"\section{Results}"):tex.index(r"\section*{Acknowledgments}")]  # v0.20: Ethics in appendix
    results = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", results, flags=re.S)  # v0.14: bold table cells
    assert r"\textbf{" not in results
    for rq in range(1, 6):
        assert re.search(r"\\subsection\{[^}]*\(RQ%d\)\}" % rq, results), rq


def test_tex_coauthor_top15_v013():
    """Kate approved the co-author top 15 (2026-12-09, v0.13): model written once, one term for the scanner
    variance, Fig 6a cited in the text, RQ5 in the Discussion, Maclaren kept as pending with its reason."""
    tex = _paper_tex()
    low = tex.lower()
    # v0.21: Kate's review comment blocks and TODO comments are removed (content kept)
    comments = [ln for ln in tex.splitlines() if ln.lstrip().startswith("%")]
    assert not any("KATE REVIEW" in ln or "TODO" in ln for ln in comments)
    assert r"y_{pst}=\mu+a_p+b_s+c_{ps}+e_{pst}" in tex  # the model of budget_covariance.fit_vc
    import re

    assert not re.search(r"(?<!by-)scanner term", low) and "site component" not in low
    assert r"Figure~\ref{fig:correlation}a" in tex
    assert "9 sets" not in tex and "below 0.01" not in tex
    assert "Methods that correct these errors are the subject of a separate study." not in tex
    assert "As an additional reference inside the body" not in tex
    cap1 = _fig1_caption_and_details(tex)
    assert "Maclaren" in cap1 and "pending" not in cap1.replace("ds004332 is pending", "")  # v0.14; v0.18 ds004332
    disc = tex[tex.index(r"\section{Discussion}"):tex.index(r"\section{Limitations}")]
    # 3.23 left the Discussion with the approved cut set of 7f1810c; it stays in RQ5 (checked in c9)
    assert "depends on the structure" in disc and "refuted" not in disc
    assert "held without" not in low and "KATE REVIEW (discussion RQ5)" not in tex
    abstract = tex[tex.index(r"\begin{abstract}"):tex.index(r"\end{abstract}")]
    assert "1.2\\%" in abstract and "traveling-subject" not in abstract and "ON-Harmony" not in abstract


def test_tex_v014_layout_and_wording_fixes():
    """v0.14: no sentence duplicated from the Fig 3 caption in the RQ4 text, no sentence-initial CT acronym,
    appendix floats held in their sections, Maclaren in the dataset table."""
    tex = _paper_tex().replace("\r\n", "\n")
    rq4 = tex[tex.index(r"\subsection{Image or Segmentation Tool (RQ4)}"):tex.index(r"\subsection{Additivity of the Components")]
    # v0.24 P0 (Kate, 2026-12-10): the segmenter figure moved to the appendix; RQ4 states the aging confound
    assert r"\label{fig:segmenters}" not in rq4 and r"Appendix Figure~\ref{fig:segmenters}" in rq4
    assert tex.index(r"\label{fig:segmenters}") > tex.index(r"\appendix")
    assert "\n" + r"\ac{CT}" not in tex
    assert tex[tex.index(r"\appendix"):].count(r"\FloatBarrier") >= 4
    t1 = tex[:tex.index(r"\label{tab:datasets}")]
    assert "Maclaren " + chr(92) + "citep{Maclaren2014} & 3 people, 40 scans each" in t1


def test_tex_v015_skull_cells_motion_figure_in_main_and_one_appendix_figure_section():
    """v0.15: SRPBS and M4Raw skull cells in Figure 1 with their caption notes (post hoc reference change, YC1
    sensitivity, side walls only, 2 reruns without the rigid step); no text says the skull was not measured on
    SRPBS; the MR-ART skull figure sits in the RQ3 subsection; appendix figures are grouped in one section."""
    tex = _paper_tex().replace("\r\n", "\n")
    cap = _fig1_caption_and_details(tex)  # v0.22: the skull notes moved to Appendix app:fig1
    for kept in ("2.64", "2.67", "post hoc", "side walls of the upper skull", "rigid alignment step", "0.13"):
        assert kept in cap, kept
    low = tex.lower()
    assert "not measured on srpbs" not in low and "not computed on srpbs" not in low
    assert "P28" not in tex and "if the M4Raw skull column enters" not in tex
    rq3 = tex[tex.index(r"\subsection{Head Motion (RQ3)}"):tex.index(r"\subsection{Image or Segmentation Tool (RQ4)}")]
    assert r"\label{fig:bone}" in rq3 and r"Appendix Figure~\ref{fig:bone}" not in tex
    app = tex[tex.index(r"\appendix"):]
    sections = app.split(r"\section{")[1:]
    with_figs = [s.split("}")[0] for s in sections if r"\begin{figure}" in s]
    # v0.25: the motion profile and the scanner by segmenter matrix each sit in their own section with their text
    # v0.28 (K225): the matrix comes before the SIMON session-to-session figure, both in one section
    # 2026-12-11 (Kate, small appendix trim): the motion profile appendix was removed
    # 2026-12-12 (K280): App E heading says "Tools", not "Segmenters"
    assert with_figs == ["Additional Figures", "Tools Across Scanners"], with_figs
    seg = app[app.index(r"\section{Tools Across Scanners}"):]
    # 2026-12-12 (Kate): the scanner by tool matrix figure was removed; the SIMON session-to-session figure stays
    assert r"\label{fig:matrix}" not in tex
    # 2026-12-12 (Kate, orch 31 R4 "Yes, both"): the tool-correlation heatmap was removed too
    assert "fig:toolcorr" not in tex and r"\label{fig:segmenters}" in seg
    # v0.28 (K224): ON-Harmony segmentations and contrast are one figure
    k = tex.index(r"\label{fig:segmentations}")
    assert tex[k:k + 60].startswith(r"\label{fig:segmentations}\label{fig:contrast}")
    # jmlr.cls ends the document with \FloatBarrier + \null, which adds a blank page when the last item is a
    # float page; so a text section must follow the figure section.
    tail = app[app.rindex(r"\end{figure}"):]
    assert r"\section{" in tail, "the appendix must end with text, not with a float"


def test_fig2_render_srpbs_skull_drops_the_on_harmony_label(monkeypatch, tmp_path):
    import extension_render_budget3d_v7 as r3

    figs = _capture(monkeypatch, r3)
    ss, h, w = 2, 72, 100
    ids = np.full((h * ss, w * ss), -1)
    for k in range(len(r3.IDS)):
        ids[10 * ss:20 * ss, (5 + 12 * k) * ss:(15 + 12 * k) * ss] = k
    imgs = [np.ones((h, w, 3)) for _ in r3.SOURCES]
    r3.draw_paper(imgs, ids, [0.21, 2.64, 0.15], ss, tmp_path / "f.png", scanner_from_onh=False)
    text = " ".join(t.get_text() for t in figs[-1].findobj(Text))
    assert "skull cap: 2.64%" in text and "ON-Harmony, not SRPBS" not in text
    src = tmp_path / "s.tsv"
    pd.DataFrame([("SRPBS", "skull", "scanner", 2.6355), ("SRPBS", "skull", "scanner_sensitivity", 2.67)],
                 columns=["dataset", "structure", "source", "sd_pct"]).to_csv(src, sep="\t", index=False)
    assert r3.srpbs_skull(src) == pytest.approx(2.6355)


def test_tex_v016_style_pass_headings_captions_acronyms():
    """v0.16 style pass (Kate, 2026-12-09): Title Case noun-phrase headings with RQ labels, no caption labels such as
    "Take-home message", RQ through the acronym package, acronyms reset after the abstract, every acrodef used."""
    import re

    tex = _paper_tex()
    # v0.24 P0 (Kate, 2026-12-10): one take-home line per Results subsection, never in a caption
    caps = re.findall(r"\\caption\{.*?\\label", tex, flags=re.S)
    assert caps and not any("take-home" in c.lower() for c in caps)
    results = tex[tex.index(r"\section{Results}"):tex.index(r"\section{Discussion}")]
    assert results.count(r"\emph{Take-home:}") == 5
    heads =re.findall(r"\\(?:sub)?section\*?\{([^}]*)\}", tex)
    assert len(heads) > 15
    for h in heads:
        assert "?" not in h, h  # noun phrases, not questions
        words = [w for w in re.sub(r"\\[a-z]+~?\\ref\{[^}]*\}|\([^)]*\)", "", h).split() if len(w) >= 4]
        assert all(w[0].isupper() for w in words), h
    assert r"\acresetall" in tex[tex.index(r"\end{abstract}"):tex.index(r"\section{Introduction}")]
    assert "research questions (RQ)" not in tex
    body = "\n".join(ln for ln in tex.splitlines() if not ln.lstrip().startswith("%"))
    for short in re.findall(r"\\acrodef\{([A-Za-z]+)\}", tex):
        assert re.search(r"\\ac[a-z]*\*?\{%s\}" % short, body), short


def test_tex_v017_provider_citations_and_acknowledgments():
    """v0.17 citation check (Kate, 2026-12-09): each dataset provider's requested citation and acknowledgment sentence
    is present, every cited key is defined in the bib and every bib entry is cited, Maclaren is in the ethics list."""
    import re

    tex = _paper_tex()
    bib = (Path(__file__).resolve().parents[1] / "midl2027" / "extension.bib").read_text(encoding="utf-8")
    body = "\n".join(ln for ln in tex.splitlines() if not ln.lstrip().startswith("%"))
    for sentence in ("obtained from the OpenNeuro database (ds000031)",
                     "This data was obtained from the OpenfMRI database. Its accession number is ds000239.",
                     "obtained from the DecNef Project Brain Data Repository"):
        assert sentence in body, sentence
    assert "Eichhorn2022PMC" in body and "Plis2024brainchop" in body and "Henschel2022VINN" in body
    ethics = body[body.index(r"\paragraph{Ethics and Consent per Dataset.}"):]
    assert "Maclaren: written informed consent" in ethics and "Stanford University" in ethics
    assert "Maclaren ethics and consent sentence" not in tex
    cited = {k.strip() for g in re.findall(r"\\cite[pt]?(?:\[[^\]]*\])*\{([^}]*)\}", body) for k in g.split(",")}
    defined = set(re.findall(r"^@\w+\{([^,]+),", bib, re.M))
    assert cited == defined, (cited - defined, defined - cited)


def test_tex_ethics_and_data_in_appendix_v020():
    """W2 (v0.20): Ethics and Data statements sit in the appendix (MIDL counts only references,
    acknowledgements and appendices outside the 14 pages), with a pointer from the main text."""
    tex = _paper_tex()
    app = tex.index(r"\appendix")
    assert tex.index(r"\section{Ethics Statement}") > app
    assert tex.index(r"\section{Data and Code Availability}") > app
    assert r"\section*{Ethics Statement}" not in tex
    assert r"Appendix~\ref{app:ethics}" in tex[:app]


def test_tex_v033_kate_r1_r3_appendix_cleanup():
    """Kate, 2026-12-12 (orch 30 chat): R1 App F split into paragraphs; R2 Table budgetci fits the margins;
    R3 App H (skull-reference registration failures) and its table removed with every reference to them."""
    tex = _paper_tex()
    assert "app:skullreg" not in tex and "tab:skullreg" not in tex and "Registration Failures" not in tex
    fig1 = tex[tex.index(r"\label{app:fig1}"):tex.index("\\section{", tex.index(r"\label{app:fig1}"))]
    assert r"\emph{Caption details.}" not in fig1 and fig1.count(r"\paragraph{") >= 10
    table = tex[tex.rindex(r"\begin{table}", 0, tex.index(r"\label{tab:budgetci}")):tex.index(r"\label{tab:budgetci}")]
    assert r"\resizebox{\textwidth}{!}{\begin{tabular}" in table


def test_tex_v033_rotation_floor_ranges_say_what_they_pool():
    """Kate, 2026-12-12 (orch 31): 0.26-0.78 is per tool over 9 scans, 0.34-0.90 per scan over 7 tools
    (fig2_v3c_tta tables); c15f54e had dropped the labels, so the two ranges looked contradictory."""
    tex = _paper_tex()
    assert r"0.26\% to 0.78\% (per tool, pooled over the 9 scans)" in tex
    assert r"0.34\% to 0.90\% per scan, pooled over the 7 tools" in tex
    assert r"0.26\% to 0.78\% per tool)" in tex
