"""Tests for analysis/v24_rq4_srpbs (synthetic data only)."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
D = REPO / "analysis" / "v24_rq4_srpbs"
sys.path.insert(0, str(D))
import make_cases as mc  # noqa: E402
import qc_overlays as qo  # noqa: E402
import rq4_srpbs as rs  # noqa: E402


def _tool_lines(path: Path) -> dict:
    """model -> command text of the case arm in cmd_for (continuation lines joined)."""
    text = path.read_text()
    body = text[text.index("cmd_for()"):text.index("esac")]
    out = {}
    for m in ("tigerbx", "brainchop_mindmap", "brainchop_mindsnap", "synthseg"):
        i = body.index(f"    {m})")
        j = body.index(";;", i)
        out[m] = re.sub(r"\\\n\s*", " ", body[i:j]).split()
    return out


def test_same_commands_and_flags_as_simon_run():
    simon = _tool_lines(REPO / "analysis" / "segextra" / "run_model.sh")
    srpbs = _tool_lines(D / "run_model_srpbs.sh")
    assert simon == srpbs


def test_case_selection_rule(tmp_path):
    paths = []
    for p in range(1, 10):
        for s in ["ATT", "ATV", "COI", "HKH", "HUH", "KPM", "KUS", "KUT", "SWA", "UTO", "YC1", "YC2"]:
            reps = ["d1", "d2"] if s == "ATT" else [""]
            for r in reps:
                paths.append(tmp_path / f"sub-0{p}" / f"ses-site{s}{r}" / "anat" / f"sub-0{p}_ses-site{s}{r}_T1w.nii.gz")
    rows = mc.select(paths)
    assert len(rows) == 86
    cells = {(p, s) for _, p, s, _ in rows}
    assert ("p02", "YC2") not in cells and ("p03", "UTO") not in cells
    assert not any(s in ("ATT", "KUS") for _, _, s, _ in rows)


def test_case_selection_rejects_two_images_per_cell(tmp_path):
    a = tmp_path / "sub-01" / "ses-siteCOI" / "anat" / "a_T1w.nii.gz"
    b = tmp_path / "sub-01" / "ses-siteCOI" / "anat" / "b_T1w.nii.gz"
    with pytest.raises(ValueError):
        mc.select([a, b])


def test_wsl_prefix_guards_git_bash_conversion(tmp_path):
    with pytest.raises(ValueError):
        mc.to_wsl(Path("C:/x/y.nii.gz"), "C:/Program Files/Git/mnt/c")
    assert mc.to_wsl(Path("C:/x/y.nii.gz"), "/mnt/c") == "/mnt/c/x/y.nii.gz"


def test_cases_file_has_lf_endings():
    src = (D / "make_cases.py").read_text()
    assert 'newline="\\n"' in src


def test_segextra_recipes():
    v = pd.Series({"left hippocampus": 4.0, "right hippocampus": 5.0, "left amygdala": 1.0, "right amygdala": 2.0,
                   "left thalamus": 7.0, "right thalamus": 8.0, "left lateral ventricle": 10.0,
                   "right lateral ventricle": 11.0, "left inferior lateral ventricle": 0.5,
                   "right inferior lateral ventricle": 0.25, "left cerebral cortex": 200.0,
                   "right cerebral cortex": 210.0})
    m = rs.segextra_measures("synthseg", v)
    assert m == {"cortex": 410.0, "hippocampus": 9.0, "amygdala": 3.0, "thalamus": 15.0, "lat_ventricles": 21.75}
    v = pd.Series({"77_Left-Hippocampus": 4.0, "78_Right-Hippocampus": 4.5, "1_ctx-lh-a": 3.0, "40_ctx-rh-b": 4.0,
                   "80_Left-Amygdala": 1.0, "81_Right-Amygdala": 1.5, "8_Left-Thalamus-Proper*": 7.0,
                   "9_Right-Thalamus-Proper*": 7.5, "3_Left-Lateral-Ventricle": 9.0, "4_Right-Lateral-Ventricle": 9.5,
                   "5_Left-Inf-Lat-Vent": 0.25, "6_Right-Inf-Lat-Vent": 0.25})
    m = rs.segextra_measures("brainchop_mindsnap", v)
    assert m["cortex"] == 7.0 and m["hippocampus"] == 8.5 and m["lat_ventricles"] == 19.0


def test_fs8_measures_and_empty(tmp_path):
    p = tmp_path / "aseg.stats"
    p.write_text("# Measure Cortex, CortexVol, Total cortical gray matter volume, 500000.0, mm^3\n"
                 + "".join(f"{i} {i} 0 {v} {n}\n" for i, (n, v) in enumerate(
                     [("Left-Hippocampus", 4000), ("Right-Hippocampus", 4100), ("Left-Amygdala", 1500),
                      ("Right-Amygdala", 1600), ("Left-Thalamus", 7000), ("Right-Thalamus", 7100),
                      ("Left-Lateral-Ventricle", 9000), ("Right-Lateral-Ventricle", 8000),
                      ("Left-Inf-Lat-Vent", 300), ("Right-Inf-Lat-Vent", 200)])))
    m = rs.fs8_measures(p)
    assert m["hippocampus"] == pytest.approx(8.1) and m["lat_ventricles"] == pytest.approx(17.5)
    assert m["cortex"] == pytest.approx(500.0)
    e = tmp_path / "empty.stats"
    e.write_text("")
    assert rs.fs8_measures(e) is None


def _synthetic(n_people=8, n_sites=10, tools=rs.ALL6, shared=3.0, inter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    site = rng.normal(0, shared, n_sites)
    rows = []
    for t in tools:
        ti = rng.normal(0, inter, n_sites)
        for p in range(n_people):
            for s in range(n_sites):
                for st in rs.STRUCTS:
                    rows.append({"tool": t, "person": f"p{p}", "scanner": f"S{s}", "structure": st,
                                 "ml": 10 * np.exp((site[s] + ti[s] + p) / 100)})
    return pd.DataFrame(rows)


def test_shared_fraction_one_without_interaction():
    d = _synthetic(inter=0.0)
    m = rs.site_matrix(rs.common_cells(d, rs.ALL6), rs.ALL6, "hippocampus")
    r = rs.shared_fraction(m.to_numpy(), np.random.default_rng(1), 50)
    assert r["shared_fraction"] == pytest.approx(1.0)


def test_shared_fraction_small_when_interaction_dominates():
    d = _synthetic(shared=0.1, inter=5.0, seed=3)
    m = rs.site_matrix(rs.common_cells(d, rs.ALL6), rs.ALL6, "hippocampus")
    r = rs.shared_fraction(m.to_numpy(), np.random.default_rng(1), 50)
    assert r["shared_fraction"] < 0.3


def test_common_cells_drops_cell_missing_in_one_tool():
    d = _synthetic(n_people=3, n_sites=3)
    d = d[~((d.tool == "fs8") & (d.person == "p0") & (d.scanner == "S0"))]
    c = rs.common_cells(d, rs.ALL6)
    assert c.groupby(["person", "scanner"]).ngroups == 8
    c5 = rs.common_cells(d, rs.SETS["no_fs8"])
    assert c5.groupby(["person", "scanner"]).ngroups == 9


def test_qc_picks_order():
    d = _synthetic(n_people=4, n_sites=3, inter=2.0, seed=5)
    pk = qo.picks(d, rs.NEW4)
    for t in rs.NEW4:
        q = pk[pk.tool == t].set_index("kind").dev_logpct.abs()
        assert q["best"] <= q["typical"] <= q["worst"]


def test_win_path():
    assert qo.win_path("/mnt/c/Projects/x.nii.gz") == Path("C:/Projects/x.nii.gz")


def test_crop_keeps_head_values_and_world_coordinates(tmp_path):
    import nibabel as nib
    import crop_for_synthseg as cf
    rng = np.random.default_rng(0)
    data = rng.normal(5, 2, (120, 100, 90)).clip(0).astype(np.float32)        # noisy air
    zz, yy, xx = np.mgrid[:120, :100, :90]
    head = (zz - 60) ** 2 / 30 ** 2 + (yy - 50) ** 2 / 25 ** 2 + (xx - 45) ** 2 / 20 ** 2 < 1
    data[head] = 200
    aff = np.diag([1.0, 1.0, 1.2, 1.0])
    aff[:3, 3] = [-60, -50, -40]
    src, dst = tmp_path / "in.nii.gz", tmp_path / "out.nii.gz"
    nib.save(nib.Nifti1Image(data, aff), str(src))
    info = cf.crop(src, dst, 5.0)
    out = nib.load(str(dst))
    assert info["voxel_fraction_kept"] < 0.6
    assert np.isclose(np.asarray(out.dataobj)[np.asarray(out.dataobj) > 100].size, head.sum())   # head intact
    ijk = np.argwhere(np.asarray(out.dataobj) > 100)[0]
    world = out.affine @ np.r_[ijk, 1]
    src_ijk = np.linalg.solve(aff, world)[:3].round().astype(int)
    assert data[tuple(src_ijk)] == 200


def test_crop_refuses_negative_margin():
    import crop_for_synthseg as cf
    with pytest.raises(ValueError):
        cf.crop_box(np.ones((5, 5, 5)), (1, 1, 1), -1)


def test_option_c_sets_have_no_synthseg_and_pair_with_without_fs8():
    for name in ("c5", "c5_no_fs8", "new3"):
        assert "synthseg" not in rs.SETS[name]
    assert set(rs.SETS["c5"]) - set(rs.SETS["c5_no_fs8"]) == {"fs8"}


def test_shared_fraction_runs_on_option_c_set():
    d = _synthetic(tools=rs.C5, shared=3.0, inter=0.0, seed=2)
    m = rs.site_matrix(rs.common_cells(d, rs.C5), rs.C5, "hippocampus")
    r = rs.shared_fraction(m.to_numpy(), np.random.default_rng(0), 50)
    assert r["shared_fraction"] > 0.95


def test_analyze_refuses_set_order_without_fs8_first(tmp_path):
    v = tmp_path / "v.tsv"
    _synthetic(tools=rs.C5).to_csv(v, sep="	", index=False)
    with pytest.raises(SystemExit):
        rs.main(["analyze", "--volumes", str(v), "--simon-tsv", str(v), "--out", str(tmp_path / "o"),
                 "--sets", "c5_no_fs8,c5", "--seed", "1", "--n-boot", "10"])


def test_extract_refuses_unknown_model(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "simon_recipe_check", lambda *x: 0.0)
    with pytest.raises(SystemExit):
        rs.main(["extract", "--seg-root", str(tmp_path), "--fastsurfer-tsv", "x", "--fs8-dir", "x",
                 "--simon-v1-dir", "x", "--simon-segextra", "x", "--out", str(tmp_path / "v.tsv"),
                 "--models", "tigerbx,fastsurfer"])


def _samseg_stats(path: Path, scale: float = 1.0) -> None:
    """Tiny synthetic samseg.stats ('# Measure name, value, unit' lines, mm3)."""
    vals = {"Left-Hippocampus": 4000, "Right-Hippocampus": 4200, "Left-Amygdala": 1600, "Right-Amygdala": 1700,
            "Left-Thalamus": 7000, "Right-Thalamus": 7100, "Left-Lateral-Ventricle": 9000,
            "Right-Lateral-Ventricle": 8000, "Left-Inf-Lat-Vent": 500, "Right-Inf-Lat-Vent": 600,
            "Left-Cerebral-Cortex": 250000, "Right-Cerebral-Cortex": 248000, "Skull": 300000}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"# Measure {k}, {v * scale:.6f}, mm^3\n" for k, v in vals.items()))


def test_samseg_measures_matches_onh_recipe(tmp_path):
    import rq4_onh
    st = tmp_path / "samseg.stats"
    _samseg_stats(st)
    got = rs.samseg_measures(st)
    assert got == pytest.approx({"hippocampus": 8.2, "amygdala": 3.3, "thalamus": 14.1,
                                 "lat_ventricles": 18.1, "cortex": 498.0})
    assert got == rq4_onh.samseg_measures(st)


def test_extract_dispatch_knows_samseg(tmp_path, monkeypatch):
    assert "samseg" in rs.EXTRACT_MODELS
    monkeypatch.setattr(rs, "simon_recipe_check", lambda *x: 0.0)
    monkeypatch.setattr(rs, "samseg_recipe_check", lambda *x: 0.0)
    site_a, site_b = sorted(rs.rp.SRPBS_SITES)[:2]
    cases = [f"sub-01_ses-site{site_a}", f"sub-01_ses-site{site_b}"]
    (tmp_path / "cases.tsv").write_text("".join(f"{c}\tx\n" for c in cases))
    _samseg_stats(tmp_path / "samseg" / cases[0] / "samseg.stats")
    (tmp_path / "samseg" / cases[1]).mkdir()          # job without stats -> missing
    fs = pd.DataFrame({"person": ["p01", "p01"], "group": [site_a, site_b], "hippocampus_ml": [8.0, 8.1],
                       "amygdala_ml": [3.0, 3.1], "thalamus_ml": [14.0, 14.0], "lateral_ventricles_ml": [18.0, 18.0],
                       "cortex_ml": [500.0, 501.0]})
    fs.to_csv(tmp_path / "fs.tsv", sep="\t", index=False)
    (tmp_path / "fs8").mkdir()
    base = ["extract", "--seg-root", str(tmp_path), "--fastsurfer-tsv", str(tmp_path / "fs.tsv"),
            "--fs8-dir", str(tmp_path / "fs8"), "--simon-v1-dir", "x", "--simon-segextra", "x",
            "--models", "samseg"]
    with pytest.raises(SystemExit):   # samseg without its folders: refuse, no silent default
        rs.main(base + ["--out", str(tmp_path / "v0.tsv")])
    out = tmp_path / "v.tsv"
    rs.main(base + ["--out", str(out), "--samseg-dir", str(tmp_path / "samseg"), "--simon-segprod-out", "x"])
    d = pd.read_csv(out, sep="\t")
    s = d[d.tool == "samseg"].set_index("structure")
    assert len(s) == 5 and set(s.scanner) == {site_a}
    assert s.loc["hippocampus", "ml"] == pytest.approx(8.2) and s.loc["cortex", "ml"] == pytest.approx(498.0)
    import json
    info = json.loads((tmp_path / "v_summary.json").read_text())
    assert info["new_tool_cases_missing"] == {"samseg": 1}


# ------------------------------------------------------------------ 7-tool sets (SAMSEG + SynthSeg, 2026-12-12)
def test_c7_and_c6_sets():
    assert set(rs.SETS["c7"]) == {"fastsurfer", "fs8", "samseg", "synthseg", "tigerbx", "brainchop_mindmap",
                                  "brainchop_mindsnap"}
    assert set(rs.SETS["c6"]) == set(rs.C5) | {"samseg"} and "synthseg" not in rs.SETS["c6"]
    for main in ("c7", "c6"):
        assert set(rs.SETS[main]) - set(rs.SETS[f"{main}_no_fs8"]) == {"fs8"}
        assert main in rs.SET_LABEL and f"{main}_no_fs8" in rs.SET_LABEL


def _simon_tsv(path: Path, tools: list) -> None:
    rng = np.random.default_rng(4)
    rows = [{"structure": st, "method": t, "session": f"ses-{i:03d}", "ml": 10 + rng.normal(0, 0.1)}
            for st in rs.STRUCTS for t in tools for i in range(6)]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_analyze_exclude_sites_drops_site_from_every_set(tmp_path):
    import json
    sites = rs.rp.SRPBS_SITES[:5]
    d = _synthetic(n_people=3, n_sites=5, tools=rs.C7, shared=2.0, inter=1.0, seed=7)
    d["scanner"] = d.scanner.map({f"S{i}": s for i, s in enumerate(sites)})
    v = tmp_path / "v.tsv"
    d.to_csv(v, sep="\t", index=False)
    simon = tmp_path / "simon.tsv"
    _simon_tsv(simon, rs.C7)
    base = ["analyze", "--volumes", str(v), "--simon-tsv", str(simon), "--sets", "c7,c7_no_fs8,c6",
            "--seed", "1", "--n-boot", "20"]
    with pytest.raises(SystemExit):                       # unknown site: refuse
        rs.main(base + ["--out", str(tmp_path / "bad"), "--exclude-sites", "XXX"])
    rs.main(base + ["--out", str(tmp_path / "o"), "--exclude-sites", sites[0]])
    info = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert info["excluded_sites"] == [sites[0]]
    assert all(m["n_sites"] == 4 for m in info["sets"].values())
    res = pd.read_csv(tmp_path / "o" / "shared_fraction.tsv", sep="\t")
    assert (res[res.dataset == "srpbs"].n_units == 4).all()
    mi = tmp_path / f"matrix_input_c7_excl-{sites[0]}_common_cells.tsv"
    assert mi.exists() and sites[0] not in set(pd.read_csv(mi, sep="\t").scanner)


def test_extract_synthseg_csv_override(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "simon_recipe_check", lambda *x: 0.0)
    site = sorted(rs.rp.SRPBS_SITES)[0]
    case = f"sub-01_ses-site{site}"
    (tmp_path / "cases.tsv").write_text(f"{case}\tx\n")
    (tmp_path / "synthseg_volumes.csv").write_text("")          # empty v1 table must not be read
    names = ["cerebral cortex", "hippocampus", "amygdala", "thalamus", "lateral ventricle",
             "inferior lateral ventricle"]
    row = {"case": case, **{f"{s} {n}": 1.0 for s in ("left", "right") for n in names}, "run": "v2"}
    pd.DataFrame([row]).to_csv(tmp_path / "ss_v2.csv", index=False)
    pd.DataFrame({"person": ["p01"], "group": [site], "hippocampus_ml": [8.0], "amygdala_ml": [3.0],
                  "thalamus_ml": [14.0], "lateral_ventricles_ml": [18.0], "cortex_ml": [500.0]}).to_csv(
        tmp_path / "fs.tsv", sep="\t", index=False)
    (tmp_path / "fs8").mkdir()
    rs.main(["extract", "--seg-root", str(tmp_path), "--fastsurfer-tsv", str(tmp_path / "fs.tsv"),
             "--fs8-dir", str(tmp_path / "fs8"), "--simon-v1-dir", "x", "--simon-segextra", "x",
             "--models", "synthseg", "--synthseg-csv", str(tmp_path / "ss_v2.csv"), "--out", str(tmp_path / "v.tsv")])
    s = pd.read_csv(tmp_path / "v.tsv", sep="\t").query("tool == 'synthseg'").set_index("structure").ml
    assert s["hippocampus"] == pytest.approx(2.0) and s["lat_ventricles"] == pytest.approx(4.0)


def test_srpbs_matrix_figure_rows_follow_tool_set():
    sys.path.insert(0, str(REPO / "analysis" / "v27"))
    import matrix_srpbs_segmenter_site as msite
    assert msite.ROW_ORDER == msite.row_order("c5") and len(msite.ROW_ORDER) == 5
    assert set(msite.row_order("c7")) == set(rs.SETS["c7"])
