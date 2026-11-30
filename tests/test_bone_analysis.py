"""Unit tests for the skull cap vs segmentation analysis scripts (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import mrart_motion_volumes as mv  # noqa: E402
import mrart_qc_sheet as qc  # noqa: E402
import simon_bone_vs_brain as sb  # noqa: E402


def test_bh_is_monotone_and_bounded():
    p = np.array([0.001, 0.04, 0.03, 0.5])
    q = mv.bh(p)
    assert np.all(q >= p) and np.all(q <= 1)
    assert np.all(np.diff(q[np.argsort(p)]) >= 0)


def test_read_stats_sums_left_right_and_cortex(tmp_path):
    f = tmp_path / "aseg+DKT.VINN.stats"
    lines = ["# Measure Mask, MaskVol, Mask Volume, 1500000.0, mm^3",
             "# Measure BrainSegNotVent, BrainSegVolNotVent, x, 1100000.0, mm^3"]
    ids = sorted({i for v in mv.STRUCTS.values() for i in v} | {1002, 2002})
    lines += [f"{k} {i} 100 1000.0 name" for k, i in enumerate(ids)]
    f.write_text("\n".join(lines))
    rec = mv.read_stats(f)
    assert rec["Thalamus"] == pytest.approx(2.0)
    assert rec["Lateral ventricles"] == pytest.approx(4.0)
    assert rec[mv.CORTEX_NAME] == pytest.approx(2.0)
    assert rec["Brain mask"] == pytest.approx(1500.0)


def test_head_mask_keeps_only_the_largest_component():
    # regression: a skin fiducial marker next to the head entered the shell (SIMON ses-044, 2026-11-30)
    img = np.zeros((60, 60, 60), np.float32)
    img[15:45, 15:45, 15:45] = 100.0
    img[2:6, 2:6, 2:6] = 100.0  # marker
    m = sb.head_mask(img, [1.0, 1.0, 1.0])
    assert m[30, 30, 30] and not m[3, 3, 3]


def test_shell_is_outside_the_brain_above_its_centre_and_in_mm():
    img = np.zeros((80, 80, 80), np.float32)
    img[10:70, 10:70, 10:70] = 100.0
    brain = np.zeros(img.shape, bool)
    brain[25:55, 25:55, 25:55] = True
    for vox in ([1.0, 1.0, 1.0], [0.5, 0.5, 0.5]):
        shell = sb.shell_mask(img, brain, vox)
        assert shell.any() and not (shell & brain).any()
        assert not shell[:, 40:, :].any()          # nothing below the brain centre (axis 1 runs superior to inferior)
        assert not shell[40, 24, 40]               # 1 voxel from the brain: inside the 3 mm margin at both voxel sizes
    assert sb.shell_mask(img, brain, [1.0] * 3)[40, 20, 40]       # 5 mm out at 1 mm voxels
    assert not sb.shell_mask(img, brain, [0.5] * 3)[40, 20, 40]   # the same voxel is 2.5 mm out at 0.5 mm voxels


def test_volumes_scale_with_voxel_size():
    lab = np.zeros((10, 10, 10), np.int32)
    lab[:2] = 10
    lab[2:4] = 1002
    v1, v2 = sb.volumes(lab, [1.0, 1.0, 1.0]), sb.volumes(lab, [2.0, 2.0, 2.0])
    assert v1["thalamus"] == pytest.approx(0.2) and v1["cortex"] == pytest.approx(0.2)
    assert v2["brain_labels"] == pytest.approx(8 * v1["brain_labels"])


def test_find_handles_flat_names_and_subject_folders(tmp_path):
    for name in ("ses-020_orig.mgz", "ses-030_run-1_T1w_orig.mgz", "ses-030_acq-32channel_run-2_T1w_orig.mgz"):
        (tmp_path / name).write_bytes(b"x")
    assert sb.find(tmp_path, "ses-020", "orig").name == "ses-020_orig.mgz"
    assert sb.find(tmp_path, "ses-030_run-1", "orig").name == "ses-030_run-1_T1w_orig.mgz"
    with pytest.raises(FileNotFoundError):
        sb.find(tmp_path, "ses-030", "orig")       # a prefix of several scans must not match any of them
    mri = tmp_path / "sub-01_ses-024" / "mri"
    mri.mkdir(parents=True)
    (mri / "orig.mgz").write_bytes(b"x")
    assert sb.find(tmp_path, "sub-01_ses-024", "orig") == mri / "orig.mgz"
    with pytest.raises(FileNotFoundError):
        sb.find(tmp_path, "sub-01_ses-024", "aparcDKT+aseg")


def test_qc_classes_map_labels_to_four_tissue_groups():
    lab = np.array([0, 2, 41, 1002, 2035, 17, 4, 99])
    assert qc.classes(lab).tolist() == [0, 1, 1, 2, 2, 3, 4, 0]
