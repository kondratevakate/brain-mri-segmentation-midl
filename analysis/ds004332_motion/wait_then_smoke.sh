#!/usr/bin/env bash
# ds004332 (deliberate head motion, PMC on/off) FastSurfer v2.5.3 seg-only smoke test on CPU in WSL.
# Runs only after the ON-Harmony clip-at-0 smoke run has finished (both share the 16 GB WSL memory cap),
# then reuses analysis/onharmony_clip0/run_fs.sh, whose flags match the MR-ART GPU run
# (--seg_only --no_cereb --no_hypothal); only device and threads differ.
# Usage (inside WSL; all required):
#   FS_THREADS=<n> wait_then_smoke.sh <onharmony_smoke_progress.log> <list.tsv> <run_dir>
set -u
PREV=${1:?ON-Harmony smoke progress log}; LIST=${2:?list}; RUN=${3:?run_dir}
: "${FS_THREADS:?set FS_THREADS explicitly}"
until grep -q RUN_FINISHED "$PREV"; do echo "waiting for ON-Harmony RUN_FINISHED $(date -u +%FT%TZ)"; sleep 300; done
echo "ON-Harmony finished, starting ds004332 smoke $(date -u +%FT%TZ)"
exec bash "$(dirname "$0")/../onharmony_clip0/run_fs.sh" "$LIST" "$RUN"
