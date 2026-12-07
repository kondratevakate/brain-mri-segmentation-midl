#!/usr/bin/env bash
# Smoke run of the given models on the two smoke cases (ses-001_r0, ses-005: 0.5 mm slices). Usage: bash smoke.sh <model> ...
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=${OUT:-/mnt/c/Projects/data/projects/brain-mri-segmentation-midl/segextra-simon-v1-20261204}
for m in "$@"; do bash "$HERE/run_model.sh" "$m" ses-001_r0 ses-005; echo "smoke $m rc=$?"; done
