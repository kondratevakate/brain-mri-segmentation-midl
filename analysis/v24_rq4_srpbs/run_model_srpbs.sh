#!/usr/bin/env bash
# Run one RQ4 segmenter over SRPBS cases in WSL, one case at a time, LOCALLY (nothing is uploaded).
# Same tool commands, versions and flags as the SIMON RQ4 run (analysis/segextra/run_model.sh; the test
# tests/test_v24_rq4_srpbs.py checks that the four command lines are identical). Only the case source differs:
# cases come from <OUT>/cases.tsv (make_cases.py) instead of segextra/cases.sh.
# Usage: OUT=<versioned WSL folder> NTHREADS=<n> bash run_model_srpbs.sh <model> [case_id ...]
# Per case: fresh process under /usr/bin/time (wall s, peak RSS); the real exit code of the tool is kept.
# Writes <OUT>/<model>/<case>/..., appends <OUT>/<model>/runlog.tsv; skips cases whose DONE marker exists.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SEGX="$HERE/../segextra"
ROOT=${SEGEXTRA_HOME:-$HOME/segextra}
: "${OUT:?set OUT to the versioned output folder (WSL path)}"
: "${NTHREADS:?set NTHREADS}"
CASES="$OUT/cases.tsv"
[ -f "$CASES" ] || { echo "no $CASES" >&2; exit 2; }
model=$1; shift
E="$ROOT/envs"
HERE_SEGX="$SEGX"
export OMP_NUM_THREADS=$NTHREADS ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$NTHREADS TF_NUM_INTRAOP_THREADS=$NTHREADS

cmd_for() {  # $1 case dir, $2 input -> prints nothing, runs the tool
  local d=$1 in=$2
  local HERE=$HERE_SEGX
  case $model in
    tigerbx)   "$E/tigerbx/bin/python" -I "$HERE/tigerbx_one.py" "$in" "$d" ;;
    brainchop_mindmap)  "$E/brainchop/bin/brainchop" "$in" -m mindmap  -o "$d/mindmap.nii.gz"  --backend cpu --threads "$NTHREADS" --no-turbo ;;
    brainchop_mindsnap) "$E/brainchop/bin/brainchop" "$in" -m mindsnap -o "$d/mindsnap.nii.gz" --backend cpu --threads "$NTHREADS" --no-turbo ;;
    synthseg)  "$E/synthseg/bin/python" "$ROOT/src/SynthSeg/scripts/commands/SynthSeg_predict.py" \
                 --i "$in" --o "$d/synthseg.nii.gz" --vol "$d/synthseg_vol.csv" --qc "$d/synthseg_qc.csv" \
                 --parc --cpu --threads "$NTHREADS" ;;
    *) echo "unknown model $model" >&2; return 2 ;;
  esac
}

if [ $# -gt 0 ]; then
  mapfile -t LINES < <(awk -v want=" $* " 'index(want, " "$1" ")' "$CASES")
else
  mapfile -t LINES < "$CASES"
fi
n=${#LINES[@]}; [ "$n" -gt 0 ] || { echo "no cases selected" >&2; exit 2; }
M="$OUT/$model"; mkdir -p "$M"
LOG="$M/runlog.tsv"; [ -f "$LOG" ] || printf "case\trc\twall_s\tmaxrss_mb\tfinished_utc\n" > "$LOG"
t_start=$(date +%s); k=0; nfail=0; nrun=0
for line in "${LINES[@]}"; do
  cid=${line%% *}; in=${line#* }; k=$((k+1))
  d="$M/$cid"; mkdir -p "$d"
  if [ -f "$d/DONE" ]; then echo "[$model $k/$n] case already done"; continue; fi
  tf=$(mktemp)
  /usr/bin/time -f "%e %M" -o "$tf" bash -c "$(declare -f cmd_for); model=$model E=$E HERE_SEGX=$HERE_SEGX ROOT=$ROOT NTHREADS=$NTHREADS cmd_for '$d' '$in'" \
     > "$d/stdout.log" 2> "$d/stderr.log"
  rc=$?
  read -r wall rss < <(tail -n 1 "$tf"); rm -f "$tf"
  printf "%s\t%s\t%s\t%s\t%s\n" "$cid" "$rc" "$wall" "$((rss/1024))" "$(date -u +%FT%TZ)" >> "$LOG"
  if [ "$rc" -eq 0 ]; then touch "$d/DONE"; else nfail=$((nfail+1)); fi
  nrun=$((nrun+1))
  el=$(( $(date +%s) - t_start )); eta=$(( el * (n - k) / nrun ))
  # no case id on the console: the progress log is copied into notes
  echo "[$model $k/$n] rc=$rc wall=${wall}s peak=$((rss/1024))MB fails=$nfail elapsed=${el}s eta=${eta}s $(date -u +%FT%TZ)"
done
echo "finished $model: $n cases, $nfail failed"
[ "$nfail" -eq 0 ]
