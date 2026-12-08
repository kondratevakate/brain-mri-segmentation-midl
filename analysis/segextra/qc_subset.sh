#!/usr/bin/env bash
# QC-gate subset: 8 cases evenly spaced over the 60-case list (np.linspace(0, 59, 8)), plus the smoke case ses-005,
# for every model, one model at a time. Outputs go to the production folder and are reused by the full run.
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=${OUT:-/mnt/c/Projects/data/projects/brain-mri-segmentation-midl/segextra-simon-v1-20261204}
QC="ses-001_r0 ses-016_r0 ses-035_r1 ses-050_r1 ses-065_r3 ses-009 ses-043 ses-073"
for m in ${MODELS:-brainchop_mindmap brainchop_mindsnap totalseg antspynet_atropos antspynet_dkt hdbet synthseg tigerbx}; do
  bash "$HERE/run_model.sh" "$m" $QC; echo "qc-subset $m rc=$?"
done
