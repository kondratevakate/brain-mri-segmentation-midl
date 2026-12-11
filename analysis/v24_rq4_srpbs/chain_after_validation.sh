#!/usr/bin/env bash
# Detached chain (WSL), local only: 1) wait for the SynthSeg crop validation to finish, 2) resume the paused
# TigerBX/brainchop run (SIGCONT to its loop) and wait for its ALL_DONE, 3) run SynthSeg 2.0 --parc (same flags)
# on the head-cropped inputs in <OUT>/synthseg_cropped_run, then its volume table. One heavy tool at a time
# (SynthSeg peaks near the 16 GB WSL cap). Usage: OUT=<WSL folder> LANE_B_PID=<pid> bash chain_after_validation.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?set OUT}"; : "${LANE_B_PID:?set LANE_B_PID}"
P="$OUT/progress.log"
until grep -q VALIDATE_DONE "$OUT/_validate_crop_simon/validate.log" 2>/dev/null; do sleep 20; done
echo "chain: validation done, resuming lane B $(date -u +%FT%TZ)" >> "$P"
kill -CONT "$LANE_B_PID" 2>/dev/null || echo "chain: lane B pid not found" >> "$P"
until grep -q "ALL_DONE" "$P" 2>/dev/null; do sleep 30; done
S="$OUT/synthseg_cropped_run"
echo "chain: SynthSeg on cropped inputs starts $(date -u +%FT%TZ)" >> "$P"
OUT=$S NTHREADS=8 MODELS=synthseg bash "$HERE/run_all.sh"
echo "chain: SynthSeg rc=$? CHAIN_DONE $(date -u +%FT%TZ)" >> "$P"
