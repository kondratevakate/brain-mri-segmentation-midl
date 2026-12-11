#!/usr/bin/env bash
# Full local SRPBS RQ4 run (WSL), one model after the other, detached-safe. Nothing is uploaded.
# One lane only: SynthSeg 2.0 --parc peaks above 15 GB on the 240-slice SRPBS images (16 GB WSL cap; bad_alloc in
# the smoke test 2026-12-10), so no second tool can run beside it.
# Usage: OUT=<WSL folder with cases.tsv> NTHREADS=<n> MODELS="<model> ..." bash run_all.sh
# Progress: <OUT>/progress.log (one line per case: model, counter, rc, wall, peak RSS, ETA of that model; no ids);
# per model <OUT>/<model>/runlog.tsv (partial results stay; finished cases are skipped on a restart).
# Ends with "ALL_DONE" and the real exit code of every model.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?set OUT}"; : "${NTHREADS:?set NTHREADS}"; : "${MODELS:?set MODELS}"
P="$OUT/progress.log"
echo "start $(date -u +%FT%TZ) cases=$(wc -l < "$OUT/cases.tsv") models=[$MODELS] threads=$NTHREADS" >> "$P"
for m in $MODELS; do
  NTHREADS=$NTHREADS OUT=$OUT bash "$HERE/run_model_srpbs.sh" "$m" >> "$P" 2>&1
  echo "model $m rc=$? $(date -u +%FT%TZ)" >> "$P"
done
"$HOME/segextra/envs/tigerbx/bin/python" -I "$HERE/../segextra/volumes.py" "$OUT" $MODELS 2>&1 \
  | sed -E 's/(missing [0-9]+):.*/\1 (ids not logged)/' >> "$P"
echo "volumes rc=${PIPESTATUS[0]} ALL_DONE models=[$MODELS] $(date -u +%FT%TZ)" >> "$P"
