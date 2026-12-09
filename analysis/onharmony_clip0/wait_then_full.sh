#!/usr/bin/env bash
# Full ON-Harmony Siemens clip-at-0 run (75 scans with negative voxels), CPU in WSL, one worker.
# Kate approved 2026-12-08 after the 2-run smoke. Starts when the ds004332 smoke log has a line beginning
# "RUN_FINISHED " (shared 16 GB WSL cap), then runs run_fs.sh (DONE lines are skipped).
# Usage (inside WSL; all required): FS_THREADS=<n> wait_then_full.sh <ds004332_smoke_progress.log> <list.tsv> <run_dir>
set -u
PREV=${1:?previous progress log}; LIST=${2:?list}; RUN=${3:?run_dir}
: "${FS_THREADS:?set FS_THREADS explicitly}"
until grep -q "^RUN_FINISHED " "$PREV"; do echo "waiting for the ds004332 smoke to finish $(date -u +%FT%TZ)"; sleep 300; done
echo "starting full clip0 run $(date -u +%FT%TZ)"
exec bash "$(dirname "$0")/run_fs.sh" "$LIST" "$RUN"
