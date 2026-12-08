#!/usr/bin/env bash
# THP ds000206 (RQ5 held-out set) FastSurfer v2.5.3 seg-only smoke test on CPU in WSL.
# Refuses to start unless tag prereg-v0.14 resolves to the frozen preregistration commit 46a4c79 (public freeze,
# Kate 2026-12-07, instead of a Zenodo DOI). Runs only after the ds004332 smoke has finished (shared 16 GB WSL cap),
# then reuses analysis/onharmony_clip0/run_fs.sh (--seg_only --no_cereb --no_hypothal; device cpu).
# Usage (inside WSL; all required):
#   FS_THREADS=<n> wait_then_smoke.sh <ds004332_smoke_progress.log> <list.tsv> <run_dir>
set -u
PREV=${1:?ds004332 smoke progress log}; LIST=${2:?list}; RUN=${3:?run_dir}
: "${FS_THREADS:?set FS_THREADS explicitly}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
FROZEN=46a4c79eed10d4a053bba75f8e44343b615320ff
got=$(git -C "$REPO" rev-parse --verify 'refs/tags/prereg-v0.14^{commit}' 2>/dev/null)
[ "$got" = "$FROZEN" ] || { echo "REFUSED: prereg-v0.14 -> '$got', expected $FROZEN"; exit 2; }
until grep -q "^RUN_FINISHED " "$PREV"; do echo "waiting for the ds004332 smoke to finish $(date -u +%FT%TZ)"; sleep 300; done
echo "ds004332 finished, starting THP smoke (freeze $FROZEN verified) $(date -u +%FT%TZ)"
exec bash "$(dirname "$0")/../onharmony_clip0/run_fs.sh" "$LIST" "$RUN"
