# Skull cap baseline vs segmentation volumes

Analysis code for the MIDL 2027 extension of the benchmark: for pairs of scans of one person, the size change
of a shell around the brain (skull and scalp) is compared with the change in FastSurfer volumes.

All scripts take their inputs as required arguments (no defaults). Run a script without arguments to print its usage.

| Script | Data | What it does |
|---|---|---|
| `mrart_motion_volumes.py` | MR-ART (OpenNeuro ds004173) | volume change of each motion scan against the still scan of the same person; tables and figures by condition and by radiologist score |
| `mrart_qc_sheet.py` | MR-ART | still scan next to motion scan with segmentation contours, for visual checks |
| `mrart_bone_smoke.py` | MR-ART | skull cap shell scale by masked registration for a list of motion scans; optional alignment overlays |
| `mrart_bone_summary.py` | MR-ART | merges the parts of a full run; summary table and the shell vs segmentation figure |
| `mrart_bone_calibration.py` | MR-ART | known-scale check: a still scan resized by a known factor |
| `mrart_bone_injection.py` | MR-ART | sensitivity check: a known factor applied to real motion scans |
| `simon_bone_vs_brain.py` | SIMON, MyConnectome | the same shell measure in millimetres for scans of different voxel size; median of three fits and their range; volumes from label counts |

Inputs are FastSurfer outputs (`orig.mgz`, `mask.mgz`, `aparc.DKTatlas+aseg.deep.mgz`, `stats/aseg+DKT.VINN.stats`).
The registration functions `register` and `cranium_scale` are imported from `ageing_delta.py` of the
`mri-face-avatar-benchmark` project; its `src` folder is passed as an argument.

Requirements: Python 3.11, numpy, scipy, pandas, matplotlib, nibabel, SimpleITK.

Tests (synthetic data only): `python -m pytest tests/test_bone_analysis.py`.

Known limits of the measure: the shell contains scalp as well as bone; the estimator can fail without warning on
pairs from different scanners, which is why `simon_bone_vs_brain.py` reports the range of three fits and the
registration metric; pairs with a range above 0.002 or a metric above -0.1 should not be used.
