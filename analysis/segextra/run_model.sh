#!/usr/bin/env bash
# Run one extra segmenter over a list of SIMON cases, one case at a time, in WSL.
# Usage: bash run_model.sh <model> [case_id ...]   (no case ids = all 60 from cases.sh)
# Per case: fresh process under /usr/bin/time (wall s, peak RSS); the real exit code of the tool is kept.
# Writes <OUT>/<model>/<case>/..., appends <OUT>/<model>/runlog.tsv; skips cases whose DONE marker exists.
# OUT is required (no default) so a smoke run and a production run cannot write to the same folder by accident.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${SEGEXTRA_HOME:-$HOME/segextra}
: "${OUT:?set OUT to the versioned output folder (WSL path)}"
NTHREADS=${NTHREADS:-8}
model=$1; shift
E="$ROOT/envs"
export OMP_NUM_THREADS=$NTHREADS ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$NTHREADS TF_NUM_INTRAOP_THREADS=$NTHREADS

cmd_for() {  # $1 case dir, $2 input -> prints nothing, runs the tool
  local d=$1 in=$2
  case $model in
    tigerbx)   "$E/tigerbx/bin/python" -I "$HERE/tigerbx_one.py" "$in" "$d" ;;
    brainchop_mindmap)  "$E/brainchop/bin/brainchop" "$in" -m mindmap  -o "$d/mindmap.nii.gz"  --backend cpu --threads "$NTHREADS" --no-turbo ;;
    brainchop_mindsnap) "$E/brainchop/bin/brainchop" "$in" -m mindsnap -o "$d/mindsnap.nii.gz" --backend cpu --threads "$NTHREADS" --no-turbo ;;
    synthseg)  "$E/synthseg/bin/python" "$ROOT/src/SynthSeg/scripts/commands/SynthSeg_predict.py" \
                 --i "$in" --o "$d/synthseg.nii.gz" --vol "$d/synthseg_vol.csv" --qc "$d/synthseg_qc.csv" \
                 --parc --cpu --threads "$NTHREADS" ;;
    antspynet_atropos) "$E/antspynet/bin/python" -I "$HERE/antspynet_one.py" atropos "$in" "$d" ;;
    antspynet_dkt)     "$E/antspynet/bin/python" -I "$HERE/antspynet_one.py" dkt "$in" "$d" ;;
    totalseg)  "$E/totalseg/bin/TotalSegmentator" -i "$in" -o "$d/total_mr.nii.gz" -ta total_mr --ml \
                 --device cpu --nr_thr_saving 1 ;;
    hdbet)     "$E/hdbet/bin/hd-bet" -i "$in" -o "$d/hdbet.nii.gz" -device cpu --disable_tta --save_bet_mask ;;
    *) echo "unknown model $model" >&2; return 2 ;;
  esac
}

if [ $# -gt 0 ]; then
  mapfile -t LINES < <(bash "$HERE/cases.sh" | awk -v want=" $* " 'index(want, " "$1" ")')
else
  mapfile -t LINES < <(bash "$HERE/cases.sh")
fi
n=${#LINES[@]}; [ "$n" -gt 0 ] || { echo "no cases selected" >&2; exit 2; }
M="$OUT/$model"; mkdir -p "$M"
LOG="$M/runlog.tsv"; [ -f "$LOG" ] || printf "case\trc\twall_s\tmaxrss_mb\tfinished_utc\n" > "$LOG"
t_start=$(date +%s); k=0; nfail=0
for line in "${LINES[@]}"; do
  cid=${line%% *}; in=${line#* }; k=$((k+1))
  d="$M/$cid"; mkdir -p "$d"
  if [ -f "$d/DONE" ]; then echo "[$k/$n] $cid already done"; continue; fi
  tf=$(mktemp)
  /usr/bin/time -f "%e %M" -o "$tf" bash -c "$(declare -f cmd_for); model=$model E=$E HERE=$HERE ROOT=$ROOT NTHREADS=$NTHREADS cmd_for '$d' '$in'" \
     > "$d/stdout.log" 2> "$d/stderr.log"
  rc=$?
  read -r wall rss < <(tail -n 1 "$tf"); rm -f "$tf"
  printf "%s\t%s\t%s\t%s\t%s\n" "$cid" "$rc" "$wall" "$((rss/1024))" "$(date -u +%FT%TZ)" >> "$LOG"
  if [ "$rc" -eq 0 ]; then touch "$d/DONE"; else nfail=$((nfail+1)); fi
  el=$(( $(date +%s) - t_start )); eta=$(( el * (n - k) / k ))
  echo "[$k/$n] $cid rc=$rc wall=${wall}s peak=$((rss/1024))MB fails=$nfail elapsed=${el}s eta=${eta}s"
done
echo "finished $model: $n cases, $nfail failed"
[ "$nfail" -eq 0 ]
