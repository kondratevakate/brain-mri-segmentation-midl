"""simon_geometry.source_raw maps every SIMON key form to its raw BIDS run (explore 8: voxel_vol_mm3 was NaN for all SIMON)."""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis/explore_unified"))
sg = pytest.importorskip("simon_geometry")


def _nii(p: Path, zoom):
    p.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.diag([*zoom, 1.0])), str(p))


def test_source_raw_rules(tmp_path):
    a = tmp_path / "sub-1/ses-001/anat"
    _nii(a / "sub-1_ses-001_run-1_T1w.nii.gz", (1, 1, 1))
    _nii(a / "sub-1_ses-001_acq-08iso_run-2_T1w.nii.gz", (0.83, 0.83, 0.83))
    b = tmp_path / "sub-1/ses-002/anat"
    _nii(b / "sub-1_ses-002_run-1_T1w.nii.gz", (1, 1, 1))
    _nii(b / "sub-1_ses-002_run-2_T1w.nii.gz", (0.5, 1, 1))
    floor = {"ses-001_r3.nii.gz": "sub-1_ses-001_run-1_T1w.nii.gz"}
    bare = {}
    assert sg.source_raw("ses-001_acq-08iso_run-2", floor, bare, tmp_path)[0].name.startswith("sub-1_ses-001_acq-08iso")
    assert sg.source_raw("ses-001_r3", floor, bare, tmp_path)[0].name == "sub-1_ses-001_run-1_T1w.nii.gz"
    assert sg.source_raw("ses-001_r3_r3", floor, bare, tmp_path)[0].name == "sub-1_ses-001_run-1_T1w.nii.gz"
    assert sg.source_raw("ses-002_orig", floor, bare, tmp_path)[0].name == "sub-1_ses-002_run-1_T1w.nii.gz"
    # bare key, runs differ in geometry and no source named -> missing, never guessed
    p, how = sg.source_raw("ses-002", floor, bare, tmp_path)
    assert p is None and "differ" in how
    assert sg.source_raw("ses-001_r9", floor, bare, tmp_path)[0] is None
