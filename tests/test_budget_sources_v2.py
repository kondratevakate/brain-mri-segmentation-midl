"""Synthetic checks of the rounding (voxel discretization) computation in analysis/budget_sources_v2.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import budget_sources_v2 as bs  # noqa: E402

VOXEL_MM3 = 0.5  # not 1.0, so a missing multiplication by the voxel volume shows
NVOX = 2000      # label-count volume per row = 1000 mm3
NAMES = [f"{side}-{s}" for side in ("Left", "Right") for s in ("Hippocampus", "Amygdala", "Thalamus")]
NAMES += [f"ctx-{h}-r{i:02d}" for h in ("lh", "rh") for i in range(31)]


def _write_stats(case_dir: Path, ratio: float, names=NAMES) -> Path:
    """aseg+DKT.stats in which every Volume_mm3 is `ratio` times NVoxels x voxel volume."""
    f = case_dir / "stats" / "aseg+DKT.stats"
    f.parent.mkdir(parents=True)
    rows = [f"{i} {i} {NVOX} {NVOX * VOXEL_MM3 * ratio:.4f} {n} 0 0 0 0 0" for i, n in enumerate(names, 1)]
    f.write_text("\n".join([f"# VoxelVolume_mm3 {VOXEL_MM3}", "# ColHeaders Index SegId NVoxels Volume_mm3 StructName",
                            *rows]) + "\n")
    return f


def _tree(tmp_path: Path, ratio: float = 1.1):
    onh, myc = tmp_path / "onh", tmp_path / "myc"
    for i in range(165):
        _write_stats(onh / f"sub-{i % 20:02d}_ses-OXF1PRI{i:03d}", ratio)
    sessions = [f"ses-{i:03d}" for i in range(2, 22)]
    for s in sessions:
        _write_stats(myc / f"sub-01_{s}", ratio)
    # bilateral hippocampus label count in ml, as in scans.tsv
    scans = pd.DataFrame({"dataset": "MyConnectome", "scanner": "Skyra", "session": sessions,
                          "hippocampus": 2 * NVOX * VOXEL_MM3 / 1000.0})
    return onh, myc, scans


def test_read_stats_label_count_uses_voxel_volume(tmp_path):
    d = bs.read_stats(_write_stats(tmp_path / "case", 1.1))
    assert len(d) == len(NAMES)
    assert d["lab"].tolist() == [1000.0] * len(NAMES)
    assert np.allclose(d["pv"], 1100.0)


def test_read_stats_without_voxel_volume_raises(tmp_path):
    f = tmp_path / "aseg+DKT.stats"
    f.write_text("1 1 10 10.0 Left-Hippocampus\n")
    with pytest.raises(SystemExit):
        bs.read_stats(f)


def test_rounding_sign_is_stats_volume_over_label_count(tmp_path):
    r = bs.rounding_table(*_tree(tmp_path, ratio=1.1))
    assert np.allclose(r["d_pct"], 100.0 * np.log(1.1))  # positive: Volume_mm3 larger than the label count
    assert r.groupby(["dataset", "structure"]).size().loc["ON-Harmony", "cortex"] == 165
    cortex = r[r["structure"] == "cortex"].iloc[0]
    assert cortex["label_mm3"] == pytest.approx(62 * 1000.0)  # the 62 ctx- rows are summed
    assert set(r.loc[r["dataset"] == "ON-Harmony", "scanner"]) == {"OXF1PRI"}


def test_rounding_anchor_rejects_other_label_counts(tmp_path):
    onh, myc, scans = _tree(tmp_path)
    scans["hippocampus"] += 0.01  # ml
    with pytest.raises(SystemExit, match="anchor"):
        bs.rounding_table(onh, myc, scans)


def test_rounding_rejects_a_missing_structure_row(tmp_path):
    onh, myc, scans = _tree(tmp_path)
    f = onh / "sub-00_ses-OXF1PRI000" / "stats" / "aseg+DKT.stats"
    f.write_text("".join(x for x in f.read_text().splitlines(True) if "Left-Amygdala" not in x))
    with pytest.raises(SystemExit, match="amygdala"):
        bs.rounding_table(onh, myc, scans)


def test_m4raw_repeat_pools_three_repetitions_and_sums_hemispheres(tmp_path):
    cols = [f"{side} {s}" for side in ("left", "right") for s in ("hippocampus", "amygdala", "thalamus",
                                                                  "cerebral cortex")]
    for person in ("m4raw01", "m4raw02"):
        for rep_, factor in (("rep1", 1.00), ("rep2", 1.01), ("rep3", 1.02)):
            pd.DataFrame([{c: 100.0 * factor for c in cols}]).to_csv(tmp_path / f"{person}_{rep_}_vol.csv",
                                                                     index=False)
    sd, n = bs.m4raw_repeat(tmp_path)["cortex"]
    assert n == 2
    assert sd == pytest.approx(np.std(100.0 * np.log([1.00, 1.01, 1.02]), ddof=1))
    (tmp_path / "m4raw02_rep3_vol.csv").unlink()
    with pytest.raises(SystemExit, match="3 single"):
        bs.m4raw_repeat(tmp_path)


def test_myc_skull_sd_counts_the_reference_and_needs_all_fits(tmp_path):
    f = tmp_path / "bone_vs_brain.tsv"
    pd.DataFrame({"key": ["a", "b"], "skull_cap_scale": [1.001, 0.999]}).to_csv(f, sep="\t", index=False)
    assert bs.myc_skull_sd(f, n_sessions=3) == pytest.approx(
        np.std([0.0, 300 * np.log(1.001), 300 * np.log(0.999)], ddof=1))
    with pytest.raises(SystemExit, match="expected 19"):
        bs.myc_skull_sd(f)


def _myc_position_inputs(tmp_path, drop_position=None, ref_as_row=False):
    """20 sessions, reference ses-ref = 0; skull value = -1% per 10 mm of cz plus a known residual."""
    rng = np.random.default_rng(3)
    keys = [f"sub-01_ses-{i:03d}" for i in range(19)] + ["sub-01_ses-ref"]
    cz = np.linspace(-5.0, 45.0, 20)
    y = -0.1 * cz + rng.normal(0, 0.9, 20)
    y -= y[-1]  # the reference session is exactly 0
    bone = pd.DataFrame({"key": keys[:19], "reference": "sub-01_ses-ref",
                         "skull_cap_scale": np.exp(y[:19] / 300.0)})
    if ref_as_row:  # a run that wrote the reference as a fitted row and dropped another session
        bone.loc[0, "key"] = "sub-01_ses-ref"
    pos = pd.DataFrame({"key": keys, "cz": cz})
    if drop_position:
        pos = pos[pos["key"] != drop_position]
    fb, fp = tmp_path / "bone.tsv", tmp_path / "pos.tsv"
    bone.to_csv(fb, sep="\t", index=False)
    pos.to_csv(fp, sep="\t", index=False)
    return fb, fp, cz, y


def test_myc_position_split_matches_a_direct_fit_with_the_reference_at_zero(tmp_path):
    fb, fp, cz, y = _myc_position_inputs(tmp_path)
    ps = bs.myc_skull_position_split(fb, fp)
    fit = np.polyval(np.polyfit(cz, y, 1), cz)
    assert ps["n"] == 20 and ps["reference"] == "sub-01_ses-ref"
    assert ps["raw"] == pytest.approx(np.std(y, ddof=1))
    assert ps["adjusted"] == pytest.approx(np.sqrt(((y - fit) ** 2).sum() / 18))
    assert ps["geometry"] ** 2 + ps["adjusted"] ** 2 == pytest.approx(ps["raw"] ** 2)
    assert ps["geometry_direct"] == pytest.approx(abs(ps["r"]) * ps["raw"])
    assert ps["slope_pct_per_10mm"] == pytest.approx(10 * np.polyfit(cz, y, 1)[0])
    ys = 100 * (np.exp(y / 100) - 1)  # simple percent of the same volume factors (anchor variant)
    assert ps["adjusted_simple_pct"] == pytest.approx(
        np.sqrt(((ys - np.polyval(np.polyfit(cz, ys, 1), cz)) ** 2).sum() / 18))
    # dropping the reference (19 points) or pairing it with another session's cz gives a different floor
    fit19 = np.polyval(np.polyfit(cz[:19], y[:19], 1), cz[:19])
    assert ps["adjusted"] != pytest.approx(np.sqrt(((y[:19] - fit19) ** 2).sum() / 17), abs=1e-3)
    cz_bad = np.r_[cz[-1], cz[1:-1], cz[0]]
    fit_bad = np.polyval(np.polyfit(cz_bad, y, 1), cz_bad)
    assert ps["adjusted"] != pytest.approx(np.sqrt(((y - fit_bad) ** 2).sum() / 18), abs=1e-3)


def test_myc_position_split_rejects_a_missing_session_or_a_reference_row(tmp_path):
    fb, fp, _, _ = _myc_position_inputs(tmp_path, drop_position="sub-01_ses-ref")
    with pytest.raises(SystemExit, match="missing"):
        bs.myc_skull_position_split(fb, fp)  # reference session has no position row
    fb, fp, _, _ = _myc_position_inputs(tmp_path, drop_position="sub-01_ses-007")
    with pytest.raises(SystemExit, match="ses-007"):
        bs.myc_skull_position_split(fb, fp)
    fb, fp, _, _ = _myc_position_inputs(tmp_path, ref_as_row=True)
    with pytest.raises(SystemExit, match="reference"):
        bs.myc_skull_position_split(fb, fp)
    fb, fp, _, _ = _myc_position_inputs(tmp_path)
    with pytest.raises(SystemExit, match="expected 20"):
        bs.myc_skull_position_split(fb, fp, n_sessions=21)  # one session short of the expected count


def test_protocol_split_adds_up_and_isolates_a_step_between_spacings():
    y, g = [0.0, 0.2, 5.0, 5.2, 7.0], [0.9, 0.9, 0.8, 0.8, 1.0]
    within, between = bs.protocol_split(y, g)
    assert within ** 2 + between ** 2 == pytest.approx(np.var(y, ddof=1))
    assert within == pytest.approx(np.sqrt(4 * 0.1 ** 2 / 4))  # the singleton group adds nothing within
    assert bs.protocol_split([1.0, 2.0, 3.0], [0.8] * 3)[1] == pytest.approx(0.0)


def _rotation_frame(pcts):
    """floor_per_scan.tsv layout: one row per (session, structure); r0 = volume, r1/r3/r5 = % change from r0."""
    rows = []
    for sess, (r1, r3, r5) in enumerate(pcts):
        for name, r0 in (("Left-Hippocampus", 4000.0), ("Right-Hippocampus", 4500.0), ("Left-Amygdala", 1500.0)):
            rows.append(dict(session=f"ses-{sess}", structure=name, r0=r0, r1=r1, r3=r3, r5=r5))
    return pd.DataFrame(rows)


def test_rotation_sd_is_sd_of_four_copies_around_their_mean_pooled_over_sessions():
    pcts = [(0.5, -0.5, 1.0), (0.2, 0.4, -0.6)]
    sd, n = bs.rotation_sd(_rotation_frame(pcts), "hippocampus")
    assert n == 2
    per_session = [np.var(100.0 * np.log(8500.0 * np.array([1.0, 1 + a / 100, 1 + b / 100, 1 + c / 100])), ddof=1)
                   for a, b, c in pcts]
    assert sd == pytest.approx(np.sqrt(np.mean(per_session)))
    # the unrotated copy is one of the four: an SD of the 3 rotated copies alone would be different
    only_rotated = np.sqrt(np.mean([np.var(100.0 * np.log([1 + a / 100, 1 + b / 100, 1 + c / 100]), ddof=1)
                                    for a, b, c in pcts]))
    assert abs(sd - only_rotated) > 0.01


def test_rotation_sd_sums_the_hemispheres_and_ignores_other_structures():
    # +1% on the left only and -1% on the right only: the bilateral sum moves less than either hemisphere
    fl = _rotation_frame([(0.0, 0.0, 0.0)])
    fl.loc[(fl["structure"] == "Left-Hippocampus"), "r1"] = 1.0
    fl.loc[(fl["structure"] == "Right-Hippocampus"), "r1"] = -1.0
    sd, _ = bs.rotation_sd(fl, "hippocampus")
    vol = np.array([8500.0, 4000 * 1.01 + 4500 * 0.99, 8500.0, 8500.0])
    assert sd == pytest.approx(np.std(100.0 * np.log(vol), ddof=1))
    with pytest.raises(SystemExit, match="cortex"):
        bs.rotation_sd(fl, "cortex")  # no ctx- rows in this frame


def test_main_figure_columns_fit_labels_and_ticks():
    """Every label ends inside its column, no tick sits within 1% of the column edge (no "40" or "100" where two
    columns meet), and the column range covers the longest bar. Regression for the v2 layout fixes of 2026-12-08."""
    import matplotlib.pyplot as plt
    import budget_main_figure_v2 as mf

    parts = {("simon", c): {"repeat": 1.4, "scanner": 3.0} for c in mf.COLS}
    parts[("mrart", "amygdala")] = {"motion": 10.3}  # long single-part bar: label inside
    parts[("srpbs", "thalamus")] = {"scanner": 4.85}  # the case that ran past the last tick before
    sub = {("simon", c): ("rotation", 0.3) for c in mf.COLS}
    sub[("onh", "cortex")] = ("rounding", 0.25)
    parts[("onh", "cortex")] = {"repeat": 0.64, "scanner": 1.58}
    xlim = mf.fit_xlim(parts, sub)
    fig = plt.figure(figsize=(24, 14), dpi=150)
    _, _, axes = mf._top_axes(fig, xlim)
    fits = {c: mf.draw_column(axes[c], c, parts, sub, xlim[c]) for c in mf.COLS}
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for c in mf.COLS:
        inv = axes[c].transData.inverted()
        right = max(inv.transform((t.get_window_extent(rend).x1, 0))[0] for t in fits[c])
        assert right <= xlim[c] - mf.COL_GAP + 0.05, c
        assert max(axes[c].get_xticks()) <= xlim[c] - 1.0 + 1e-9, c
    assert xlim["amygdala"] > 10.3 and max(axes["thalamus"].get_xticks()) >= 6
    plt.close(fig)


def _figure_sources(simon_hip_repeat_skull_ok: float) -> pd.DataFrame:
    """Minimal sources_long.tsv frame with every row budget_main_figure_v2.values() reads."""
    import budget_main_figure_v2 as mf

    rows = []
    for st, i in mf.STRUCT_I.items():
        rows += [("SIMON", st, "rotation", 0.3), ("SIMON", st, "repeat_skull_ok", 9.0),
                 ("MyConnectome", st, "repeat_within_protocol", mf.T_MYC_REP[i]), ("MyConnectome", st, "protocol", 0.0),
                 ("ON-Harmony", st, "rounding_same_scanner", 0.2), ("MyConnectome", st, "rounding_within_protocol", 0.2),
                 ("MR-ART score 3", st, "motion", 4.0), ("M4Raw", st, "repeat", 1.0)]
    rows = [r for r in rows if not (r[1] == "hippocampus" and r[2] == "repeat_skull_ok")]
    rows.append(("SIMON", "hippocampus", "repeat_skull_ok", simon_hip_repeat_skull_ok))
    rows += [("ON-Harmony", "skull", "repeat", 0.1), ("ON-Harmony", "skull", "scanner", 0.5),
             ("SIMON", "skull", "repeat", 0.05), ("SIMON", "skull", "scanner", 0.94),
             ("MR-ART score 3", "skull", "motion", 0.25)]
    return pd.DataFrame(rows, columns=["dataset", "structure", "source", "sd_pct"])


def test_main_figure_simon_repeat_comes_from_the_sources_table_and_only_for_hippocampus():
    """Regression: the SIMON hippocampus repeat was a hardcoded 1.40; it is now the skull-ok value of the sources
    table (Kate's decision 2026-12-08), and the other structures still draw no SIMON repeat."""
    import budget_main_figure_v2 as mf

    parts, _, _ = mf.values(_figure_sources(1.4548), "protocol_split")
    assert parts[("simon", "hippocampus")]["repeat"] == pytest.approx(1.4548)
    for st in ("amygdala", "thalamus", "cortex"):
        assert "repeat" not in parts[("simon", st)]


def test_bootstrap_resample_turns_a_twice_drawn_person_into_two_people():
    import budget_bootstrap_ci as bb

    d = pd.DataFrame({"person": ["a", "a", "a", "b", "b", "b"], "y": [0.0, 1.0, 2.0, 5.0, 5.0, 5.0]})
    assert bb.m4raw_total(d) == pytest.approx(np.sqrt(2.0 / 4))  # pooled within-person SD, df = 6 - 2
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = bb.resample(d, rng)
        assert r["person"].nunique() == 2 and len(r) == 6
        assert bb.m4raw_total(r) == pytest.approx(np.sqrt(r.groupby("person")["y"].var(ddof=1).sum() / 2))


def test_bootstrap_onharmony_total_splits_repeat_and_scanner():
    import budget_bootstrap_ci as bb

    rows = []
    for p in ("p1", "p2", "p3"):
        for g, shift in (("A", 0.0), ("B", 0.02)):
            for k, noise in enumerate((-0.01, 0.01)):
                rows.append(dict(person=p, group=g, hippocampus=np.exp((100 * np.log(10.0) + 100 * shift
                                                                       + 100 * noise) / 100)))
    tot, rep, scan = bb.onh_total(pd.DataFrame(rows), "hippocampus")
    assert rep == pytest.approx(np.sqrt(6 * 2 * 1.0 ** 2 / 6))  # each cell: -1, +1 around its mean, df = 12 - 6
    assert scan == pytest.approx(np.std([-1.0, 1.0], ddof=1))  # scanner means -1 and +1 around the person mean
    one = pd.DataFrame(rows[:1] + rows[4:5])  # a scanner with one scan does not count (groups with >= 2 scans)
    assert np.isnan(bb.scanner_sd(one, "hippocampus"))
    assert tot == pytest.approx(np.hypot(rep, scan))


def _crossed(people=("a", "b", "c"), groups=("A", "B", "C"), scans=2):
    return pd.DataFrame([dict(person=p, group=g, k=k, hippocampus=10.0 + i + 0.1 * j + 0.01 * k)
                         for i, p in enumerate(people) for j, g in enumerate(groups) for k in range(scans)])


class _FixedRng:
    """Returns the given picks in order, so the two-level draw is deterministic in the test."""

    def __init__(self, *picks):
        self.picks = list(picks)

    def choice(self, a, size, replace):
        assert replace and size == len(a)
        return np.array(self.picks.pop(0), dtype=object)


def test_two_level_resample_turns_a_twice_drawn_scanner_into_two_scanners():
    import budget_bootstrap_ci as bb

    d = _crossed()
    r = bb.resample_people_scanners(d, _FixedRng(["a", "b", "c"], ["A", "A", "C"]))
    assert sorted(r["group"].unique()) == ["A#0", "A#1", "C#2"]
    assert len(r) == 3 * 3 * 2  # every (person, scanner) pair keeps both scans
    # the two copies of A carry identical volumes, so they enter as two scanners with the same mean
    a0 = r[r["group"] == "A#0"].sort_values(["person", "k"])["hippocampus"].to_numpy()
    a1 = r[r["group"] == "A#1"].sort_values(["person", "k"])["hippocampus"].to_numpy()
    assert np.array_equal(a0, a1)
    assert r.groupby("group").size().ge(2).sum() == 3  # three scanners count in scanner_sd


def test_two_level_resample_renames_people_per_draw():
    import budget_bootstrap_ci as bb

    d = _crossed()
    r = bb.resample_people_scanners(d, _FixedRng(["b", "b", "a"], ["A", "B", "C"]))
    assert sorted(r["person"].unique()) == ["a#2", "b#0", "b#1"]
    assert r.groupby("person").size().eq(3 * 2).all()
    # person-mean centering uses the renamed people, so the two copies of b give two equal person means
    assert np.isfinite(bb.scanner_sd(r, "hippocampus"))


def test_two_level_resample_with_one_distinct_scanner_has_no_scanner_sd_and_is_counted():
    import budget_bootstrap_ci as bb

    d = _crossed()
    r = bb.resample_people_scanners(d, _FixedRng(["a", "b", "c"], ["B", "B", "B"]))
    # three copies of B are three scanners with identical means: SD 0, finite (not a failure)
    assert bb.scanner_sd(r, "hippocampus") == pytest.approx(0.0)
    one = d[d["group"] == "A"]  # only one scanner: SD undefined
    assert np.isnan(bb.scanner_sd(one, "hippocampus"))

    class Rng:
        def choice(self, a, size, replace):
            return np.array([a[0]] * size, dtype=object)

    with pytest.raises(SystemExit):  # all replicates non-finite -> the run fails, never silently
        bb.boot(one.assign(group=["A"] * len(one)), lambda x: bb.scanner_sd(x, "hippocampus"), 20, Rng(),
                bb.resample_people_scanners)


def test_myc_position_footnote_is_quadrature_empirical_and_reports_the_brain(tmp_path):
    import budget_main_figure_v2 as mf

    f = tmp_path / "reg.tsv"
    rows = {"shell_vol": -0.79, "brain_labels_pct": -0.90, "cortex_pct": -0.37, "hippocampus_pct": -0.03}
    pd.DataFrame([dict(block="all 20 Skyra", measure=m, r=v) for m, v in rows.items()]
                 + [dict(block="0.8 mm block (14)", measure="shell_vol", r=0.5)]).to_csv(f, sep="	", index=False)
    text = " ".join(mf.myc_position_footnote(1.46, {"repeat": 0.93, "geometry": 1.13}, f))
    assert "sqrt(0.93² + 1.13²) = 1.46%" in text and "0.93% + " not in text
    for v in rows.values():
        assert f"r = {v:.2f}" in text
    assert "not established" in text and "gradient" not in text.lower() and "distortion" not in text.lower()
    with pytest.raises(SystemExit, match="position_regression"):
        mf.figure("mockup", tmp_path, tmp_path / "none.tsv", "position_adjusted")


# ---- v0.15: SRPBS and M4Raw skull cells of Figure 1; optional Maclaren and THP skull inputs ---------------------

def _skull_row(key, ref, scale, unstable=False, **extra):
    return dict(key=key, reference=ref, skull_cap_scale=scale, unstable=unstable,
                skull_cap_scale_volume_pct=100.0 * (scale ** 3 - 1.0), **extra)


def _srpbs_tree(tmp_path, offsets, brain_offsets):
    """9 people, site 'ATTd1' = reference; every person sees the same per-site skull and brain offsets (log %)."""
    for p in range(1, 10):
        rows = []
        for site, off in offsets.items():
            vol = {}
            for st in bs.STRUCT:
                pct = 100.0 * (np.exp(brain_offsets[site] / 100.0) - 1.0)
                vol[f"{st}_ml"], vol[f"{st}_pct"] = 10.0 * (1 + p / 10) * (1 + pct / 100.0), pct
            rows.append(_skull_row(f"sub-{p:02d}_ses-site{site}", f"sub-{p:02d}_ses-siteATTd1",
                                   float(np.exp(off / 300.0)), **vol))
        d = tmp_path / f"sub-{p:02d}"
        d.mkdir()
        pd.DataFrame(rows).to_csv(d / "bone_vs_brain.tsv", sep="\t", index=False)
    return tmp_path


def test_srpbs_skull_scanner_is_the_sd_of_person_centred_site_means(tmp_path, monkeypatch):
    offsets = {"COI": 6.0, "KUS": 5.0, "HKH": -2.0}  # log % against the reference site ATTd1 (= 0)
    brain = {"COI": 1.0, "KUS": -1.0, "HKH": 0.5}
    root = _srpbs_tree(tmp_path, offsets, brain)
    want_brain = float(np.std([0.0, *brain.values()], ddof=1))
    monkeypatch.setattr(bs, "SRPBS_SKULL_FITS", 27)
    monkeypatch.setattr(bs, "TABLE_SRPBS_SCANNER", {st: round(want_brain, 3) for st in bs.STRUCT})
    r = bs.srpbs_skull_scanner(root)
    assert r["sd"] == pytest.approx(np.std([0.0, *offsets.values()], ddof=1), abs=1e-6)
    assert r["n_sites"] == 4 and r["n_scans"] == 36 and r["reference"].endswith("ATTd1")


def test_srpbs_skull_stops_when_the_brain_anchor_does_not_reproduce_the_table(tmp_path, monkeypatch):
    root = _srpbs_tree(tmp_path, {"COI": 6.0, "KUS": 5.0}, {"COI": 1.0, "KUS": -1.0})
    monkeypatch.setattr(bs, "SRPBS_SKULL_FITS", 18)
    monkeypatch.setattr(bs, "TABLE_SRPBS_SCANNER", {st: 9.99 for st in bs.STRUCT})
    with pytest.raises(SystemExit, match="anchor"):
        bs.srpbs_skull_scanner(root)


def _m4raw_tree(tmp_path, a=0.3, fail=("m4raw30_rep2", "m4raw21_rep3")):
    """30 people; rep2 = +a, rep3 = -a (log %), so the pooled within-person SD is a. Two fits fail (-15 %) and
    have reruns without the rigid step with the right value; the rerun control m4raw25_rep3 carries a wrong value
    that must not be used."""
    full, rerun = tmp_path / "full", tmp_path / "rerun"
    for p in range(1, 31):
        for rep, y in (("rep2", a), ("rep3", -a)):
            key = f"m4raw{p:02d}_{rep}"
            bad = key in fail
            d = full / key
            d.mkdir(parents=True)
            pd.DataFrame([_skull_row(key, f"m4raw{p:02d}_rep1", float(np.exp((-15.0 if bad else y) / 300.0)), bad)]
                         ).to_csv(d / "skull_fit.tsv", sep="\t", index=False)
            if bad or key == "m4raw25_rep3":
                d = rerun / f"{key}_norigid"
                d.mkdir(parents=True)
                v = y if bad else 5.0
                pd.DataFrame([_skull_row(key, f"m4raw{p:02d}_rep1", float(np.exp(v / 300.0)))]).to_csv(
                    d / "skull_fit.tsv", sep="\t", index=False)
    return full, rerun


def test_m4raw_skull_repeat_uses_the_two_reruns_and_not_the_control(tmp_path):
    full, rerun = _m4raw_tree(tmp_path)
    r = bs.m4raw_skull_repeat(full, rerun)
    assert r["sd"] == pytest.approx(0.3, abs=1e-6)
    assert r["n_people"] == 30 and r["reruns"] == ["m4raw21_rep3", "m4raw30_rep2"]


def test_m4raw_skull_repeat_stops_without_reruns(tmp_path):
    full, _ = _m4raw_tree(tmp_path)
    empty = tmp_path / "none"
    (empty / "x_norigid").mkdir(parents=True)
    pd.DataFrame([_skull_row("m4raw01_rep2", "m4raw01_rep1", 1.0)]).to_csv(empty / "x_norigid" / "skull_fit.tsv",
                                                                         sep="\t", index=False)
    with pytest.raises(SystemExit):
        bs.m4raw_skull_repeat(full, empty)


def test_thp_and_maclaren_skull_readers(tmp_path):
    """v0.18: THP skull = ON-Harmony scanner formula (sites from the session label, IOWA1-3 pooled), the excluded
    keys leave the drawn value only; Maclaren = pooled within-person repeat."""
    thp = tmp_path / "thp"
    for p in ("THP0001", "THP0002"):
        rows = [_skull_row(f"sub-{p}_ses-{p}DART1_run-01", f"sub-{p}_ses-{p}CCF1_run-01", float(np.exp(3.0 / 300))),
                _skull_row(f"sub-{p}_ses-{p}DART2_run-01", f"sub-{p}_ses-{p}CCF1_run-01", float(np.exp(3.0 / 300)))]
        (thp / f"sub-{p}").mkdir(parents=True)
        pd.DataFrame(rows).to_csv(thp / f"sub-{p}" / "bone_vs_brain.tsv", sep="	", index=False)
    r = bs.thp_skull(thp, excluded=(), n_fits=4, n_people=2)
    assert r["sd"] == pytest.approx(np.std([1.5, -1.5], ddof=1), abs=1e-6) and r["n_sites"] == 2
    assert r["sd_all"] == pytest.approx(r["sd"]) and r["n_scans"] == r["n_scans_all"] == 6
    # an excluded key must exist, and it leaves the drawn value but not the all-scans value
    with pytest.raises(SystemExit, match="not found"):
        bs.thp_skull(thp, excluded=("sub-THP0001_ses-THP0001JHU1_run-01",), n_fits=4, n_people=2)
    r = bs.thp_skull(thp, excluded=("sub-THP0001_ses-THP0001DART2_run-01",), n_fits=4, n_people=2)
    assert r["n_scans"] == 5 and r["n_scans_all"] == 6
    mac = tmp_path / "mac" / "sub-01"
    mac.mkdir(parents=True)
    pd.DataFrame([_skull_row("sub-01_run-02", "sub-01_run-01", float(np.exp(0.2 / 300))),
                  _skull_row("sub-01_run-03", "sub-01_run-01", float(np.exp(-0.2 / 300)))]).to_csv(
        mac / "bone_vs_brain.tsv", sep="	", index=False)
    v, n = bs.maclaren_skull_repeat(tmp_path / "mac", n_fits=2)
    assert v == pytest.approx(0.2, abs=1e-6) and n == 1


def test_thp_key_regex_parses_real_keys_and_rejects_others():
    """v0.18: the THP scan-key pattern on the real key forms (site = letters before the trailing digit of the
    session label); a key that does not parse stops the run instead of dropping a scan."""
    keys = pd.Series(["sub-THP0001_ses-THP0001JHU1_run-01", "sub-THP0005_ses-THP0005IOWA3_run-02",
                      "sub-THP0002_ses-THP0002CCF1_run-01"])
    assert bs.thp_site(keys).tolist() == ["JHU", "IOWA", "CCF"]
    for bad in ("sub-THP0001_ses-THP0002JHU1_run-01", "sub-THP0001_ses-THP0001JHU_run-01", "sub-01_run-02"):
        with pytest.raises(SystemExit, match="unparsed THP key"):
            bs.thp_site(pd.Series([bad]))


# shared data root (C:/Projects/data, see the data registry); override with the THP_SKULL_RUN environment variable
THP_SKULL_RUN = Path(__import__("os").environ.get(
    "THP_SKULL_RUN", "C:/Projects/data/projects/brain-mri-segmentation-midl/skull_thp_v1_20261209"))


@pytest.mark.skipif(not THP_SKULL_RUN.is_dir(), reason="THP skull run not on this machine")
def test_thp_regex_matches_every_real_scan_and_excluded_keys_leave_the_fig1_value():
    """v0.18 on the real THP skull run: the regex matches all 53 scans (8 sites); the all-scans value is the
    summary's 2.779 %; the 2 THP0004 JHU1 fits that failed visual QC are absent from the drawn value."""
    keys = pd.concat([pd.read_csv(f, sep="	")[["key", "reference"]].stack()
                      for f in sorted(THP_SKULL_RUN.glob("sub-*/bone_vs_brain.tsv"))]).drop_duplicates()
    assert len(keys) == 53 and keys.str.match(bs.THP_KEY_RE).all()
    assert bs.thp_site(keys).nunique() == 8
    r = bs.thp_skull(THP_SKULL_RUN, excluded=bs.THP_SKULL_EXCLUDED_V1)
    assert r["sd_all"] == pytest.approx(2.7791, abs=1e-3) and r["n_scans_all"] == 53
    assert r["n_scans"] == 51 and r["sd"] == pytest.approx(1.0794, abs=1e-3) and r["n_unstable"] == 4
    assert set(bs.THP_SKULL_EXCLUDED_V1) == {"sub-THP0004_ses-THP0004JHU1_run-01", "sub-THP0004_ses-THP0004JHU1_run-02"}
    assert sorted(r["excluded"]) == sorted(bs.THP_SKULL_EXCLUDED_V1)
    # if the excluded keys came back, the drawn value would be the all-scans value
    assert abs(bs.thp_skull(THP_SKULL_RUN, excluded=())["sd"] - r["sd"]) > 1.0
    fig1 = THP_SKULL_RUN.parent / "budget_main_figure_v2_paper_v18_20261209" / "figure_values_paper.tsv"
    if fig1.is_file():  # the drawn Fig 1 THP skull cell is the value without the excluded keys
        t = pd.read_csv(fig1, sep="	").set_index(["dataset", "structure", "source"])["sd_pct"]
        assert t[("thp", "skull", "scanner")] == pytest.approx(r["sd"], abs=1e-3)


THP_SKULL_RUN_V2 = THP_SKULL_RUN.parent / "skull_thp_v2_20261210"


@pytest.mark.skipif(not THP_SKULL_RUN_V2.is_dir(), reason="THP skull v2 run not on this machine")
def test_thp_skull_v2_nothing_excluded_matches_its_summary():
    """v0.20: the repaired THP skull run (v2), nothing excluded, gives the run's own summary_stats.tsv value
    (ON-Harmony table formula, all 53 scans, 8 sites); the old v1 exclusion list is not a default any more."""
    s = pd.read_csv(THP_SKULL_RUN_V2 / "summary_stats.tsv", sep="	")
    want = s[s["statistic"].str.startswith("scanner (site) SD, ON-Harmony") & (s["scans"] == "all")]["sd_pct"]
    r = bs.thp_skull(THP_SKULL_RUN_V2, excluded=())
    assert len(want) == 1 and r["sd"] == pytest.approx(float(want.iloc[0]), abs=1e-3)
    assert r["n_scans"] == r["n_scans_all"] == 53 and r["n_sites"] == 8 and r["excluded"] == []
    with pytest.raises(TypeError):
        bs.thp_skull(THP_SKULL_RUN_V2)  # no silent default exclusion list


def test_main_figure_draws_new_skull_cells_only_when_their_rows_exist():
    import budget_main_figure_v2 as mf

    src = _figure_sources(1.45)
    parts, _, _ = mf.values(src, "protocol_split")
    for key in ("srpbs", "m4raw", "maclaren", "thp"):
        assert (key, "skull") not in parts
    extra = pd.DataFrame([("SRPBS", "skull", "scanner", 2.64), ("SRPBS", "skull", "scanner_sensitivity", 2.67),
                          ("M4Raw", "skull", "repeat", 0.13), ("Maclaren", "skull", "repeat", 0.2),
                          ("THP", "skull", "scanner", 0.5)], columns=src.columns)
    parts, _, _ = mf.values(pd.concat([src, extra], ignore_index=True), "protocol_split")
    assert parts[("srpbs", "skull")] == {"scanner": 2.64}  # the sensitivity row is not drawn
    assert parts[("m4raw", "skull")] == {"repeat": 0.13}
    assert parts[("maclaren", "skull")] == {"repeat": 0.2}
    assert parts[("thp", "skull")] == {"scanner": 0.5}
