#!/usr/bin/env bash
# Print "<case_id> <input path>" for the 60 SIMON T1w inputs of the MIDL extension (WSL paths).
# 40 floor copies (10 sessions x r0/r1/r3/r5) + 20 longitudinal sessions.
D=/mnt/c/Projects/data
for f in "$D"/projects/brain-mri-segmentation-midl/floor-fastsurfer-simon-20261130/inputs/ses-*_r[0135].nii.gz; do
  b=$(basename "$f" .nii.gz); echo "$b $f"
done
for s in 001 005 009 012 016 020 024 028 031 035 039 043 046 050 054 058 062 065 069 073; do
  echo "ses-$s $D/brain_images/t1_only/simon/images/sub-032633_ses-${s}_run-1_T1w.nii.gz"
done
