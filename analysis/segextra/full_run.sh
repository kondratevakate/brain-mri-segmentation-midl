#!/usr/bin/env bash
# Full run after Kate's QC verdict (2026-12-06: "yes, all of them, skip DKT ses-005"): all 60 cases per model, one model at a
# time; cases already DONE (smoke, QC subset) are skipped. ANTsPyNet DKT skips ses-005 (OOM at the 16 GB WSL cap).
# Ends with the volume CSVs. Progress: <OUT>/full_run_progress.log; per case: <OUT>/<model>/runlog.tsv.
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=${OUT:-/mnt/c/Projects/data/projects/brain-mri-segmentation-midl/segextra-simon-v1-20261204}
ALL=$(bash "$HERE/cases.sh" | awk '{print $1}')
NO005=$(echo "$ALL" | grep -vx 'ses-005')
for m in brainchop_mindmap brainchop_mindsnap totalseg antspynet_atropos tigerbx hdbet synthseg antspynet_dkt; do
  if [ "$m" = antspynet_dkt ]; then bash "$HERE/run_model.sh" "$m" $NO005; else bash "$HERE/run_model.sh" "$m"; fi
  echo "full-run $m rc=$? $(date -u +%FT%TZ)"
done
"$HOME/segextra/envs/tigerbx/bin/python" -I "$HERE/volumes.py" "$OUT" tigerbx brainchop_mindmap brainchop_mindsnap \
  synthseg antspynet_atropos antspynet_dkt totalseg hdbet
echo "full-run volumes rc=$? ALL_DONE $(date -u +%FT%TZ)"
