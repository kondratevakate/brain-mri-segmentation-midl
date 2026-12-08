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
