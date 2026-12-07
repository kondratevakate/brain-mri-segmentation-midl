#!/usr/bin/env bash
# Wait until the segextra full run has written ALL_DONE (it shares the 16 GB WSL memory cap), then run run_fs.sh.
# Usage (inside WSL; all required): FS_THREADS=<n> wait_then_run.sh <segextra_progress_log> <list.tsv> <run_dir>
set -u
PROG=${1:?progress log}; LIST=${2:?list}; RUN=${3:?run_dir}
until grep -q ALL_DONE "$PROG"; do echo "waiting for segextra ALL_DONE $(date -u +%FT%TZ)"; sleep 300; done
echo "segextra done, starting $(date -u +%FT%TZ)"
exec bash "$(dirname "$0")/run_fs.sh" "$LIST" "$RUN"
