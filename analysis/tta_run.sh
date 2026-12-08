#!/usr/bin/env bash
# Run the fast segmenters on TTA copies (from tta_augment.py), one copy at a time, in WSL, CPU.
# Usage: OUT=<run folder, WSL path> NTHREADS=<n> bash tta_run.sh <model> <copy.nii.gz> [...]
# Models: tigerbx, brainchop_mindmap, brainchop_mindsnap (same commands and envs as segextra/run_model.sh).
# Per copy: fresh process under /usr/bin/time (wall s, peak RSS); real exit code kept; DONE marker skips reruns.
# Progress line per copy with elapsed time and ETA; appends <OUT>/<model>/runlog.tsv.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${SEGEXTRA_HOME:-$HOME/segextra}
: "${OUT:?set OUT to the versioned output folder (WSL path)}"
: "${NTHREADS:?set NTHREADS explicitly}"
model=$1; shift
E="$ROOT/envs"
export OMP_NUM_THREADS=$NTHREADS ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$NTHREADS

cmd_for() {  # $1 case dir, $2 input
  local d=$1 in=$2
  case $model in
    tigerbx)            "$E/tigerbx/bin/python" -I "$HERE/segextra/tigerbx_one.py" "$in" "$d" ;;
    brainchop_mindmap)  "$E/brainchop/bin/brainchop" "$in" -m mindmap  -o "$d/mindmap.nii.gz"  --backend cpu --threads "$NTHREADS" --no-turbo ;;
    brainchop_mindsnap) "$E/brainchop/bin/brainchop" "$in" -m mindsnap -o "$d/mindsnap.nii.gz" --backend cpu --threads "$NTHREADS" --no-turbo ;;
    *) echo "unknown model $model" >&2; return 2 ;;
  esac
}

n=$#; [ "$n" -gt 0 ] || { echo "no copies given" >&2; exit 2; }
M="$OUT/$model"; mkdir -p "$M"
LOG="$M/runlog.tsv"; [ -f "$LOG" ] || printf "case\trc\twall_s\tmaxrss_mb\tfinished_utc\n" > "$LOG"
t_start=$(date +%s); k=0; nfail=0
for in in "$@"; do
  cid=$(basename "$in" .nii.gz); k=$((k+1))
  d="$M/$cid"; mkdir -p "$d"
  if [ -f "$d/DONE" ]; then echo "[$k/$n] $cid already done"; continue; fi
  tf=$(mktemp)
  /usr/bin/time -f "%e %M" -o "$tf" bash -c "$(declare -f cmd_for); model=$model E=$E HERE=$HERE NTHREADS=$NTHREADS cmd_for '$d' '$in'" \
     > "$d/stdout.log" 2> "$d/stderr.log"
  rc=$?
  read -r wall rss < <(tail -n 1 "$tf"); rm -f "$tf"
  printf "%s\t%s\t%s\t%s\t%s\n" "$cid" "$rc" "$wall" "$((rss/1024))" "$(date -u +%FT%TZ)" >> "$LOG"
  if [ "$rc" -eq 0 ]; then touch "$d/DONE"; else nfail=$((nfail+1)); fi
  el=$(( $(date +%s) - t_start )); eta=$(( el * (n - k) / k ))
  echo "[$k/$n] $model $cid rc=$rc wall=${wall}s peak=$((rss/1024))MB fails=$nfail elapsed=${el}s eta=${eta}s"
done
echo "finished $model: $n copies, $nfail failed"
[ "$nfail" -eq 0 ]
