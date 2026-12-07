#!/usr/bin/env bash
# FastSurfer v2.5.3 seg-only on CPU in WSL for the ON-Harmony clip-at-0 check.
# Flags match the GCP ON-Harmony run (--seg_only --no_cereb --no_hypothal); only device and threads differ.
# Usage (inside WSL; all required): FS_THREADS=<n> run_fs.sh <list.tsv> <run_dir>
#   list.tsv lines: <sid> <TAB> <input .nii.gz, Linux path> <TAB> <tag: clip0 | raw_cpu>
# Output: <run_dir>/out/<tag>/<sid>/{mri/aparc.DKTatlas+aseg.deep.mgz, mri/orig.mgz, stats/, fastsurfer.log}
# Every line ends as DONE or FAILED in <run_dir>/status.tsv; DONE lines are skipped on rerun.
set -u
LIST=${1:?list}; RUN=${2:?run_dir}; THREADS=${FS_THREADS:?set FS_THREADS explicitly}
FS_HOME=$HOME/fastsurfer-local/FastSurfer; WORK=$HOME/fastsurfer-local/work-onh-clip0
export FASTSURFER_HOME=$FS_HOME PATH="$FS_HOME/.venv/bin:$PATH"
mkdir -p "$WORK" "$RUN/out"; touch "$RUN/status.tsv"
n=$(grep -c . "$LIST"); i=0
while IFS=$'\t' read -r sid input tag <&3; do
  [ -z "$sid" ] && continue; i=$((i+1)); key="$tag/$sid"
  if grep -q "^$key	DONE	" "$RUN/status.tsv"; then echo "[$i/$n] $key already done"; continue; fi
  rm -rf "${WORK:?}/$sid"; s0=$(date +%s); log="$RUN/out/$tag/${sid}.log"; mkdir -p "$RUN/out/$tag"
  /usr/bin/time -v -o "$log.time" "$FS_HOME/run_fastsurfer.sh" --t1 "$input" --sid "$sid" --sd "$WORK" --seg_only \
    --no_cereb --no_hypothal --device cpu --viewagg_device cpu --threads "$THREADS" < /dev/null > "$log" 2>&1
  rc=$?; secs=$(( $(date +%s) - s0 )); lab="$WORK/$sid/mri/aparc.DKTatlas+aseg.deep.mgz"
  [ $rc -eq 0 ] && [ ! -s "$lab" ] && rc=97          # exit 0 without a label is a failure
  [ $rc -eq 0 ] && grep -q -E 'Traceback|AssertionError|RuntimeError' "$log" && rc=99
  peak=$(awk -F: '/Maximum resident/ {print int($2/1024)}' "$log.time" 2>/dev/null)
  if [ $rc -eq 0 ]; then
    mkdir -p "$RUN/out/$tag/$sid/mri" && cp "$lab" "$WORK/$sid/mri/orig.mgz" "$RUN/out/$tag/$sid/mri/" \
      && cp -r "$WORK/$sid/stats" "$RUN/out/$tag/$sid/" 2>/dev/null; mv "$log" "$RUN/out/$tag/$sid/fastsurfer.log"
    printf '%s\tDONE\t%ss\tpeak=%sMB\t%s\n' "$key" "$secs" "$peak" "$(date -u +%FT%TZ)" >> "$RUN/status.tsv"
  else
    printf '%s\tFAILED\trc=%s\t%s\t%s\n' "$key" "$rc" "$log" "$(date -u +%FT%TZ)" >> "$RUN/status.tsv"
  fi
  rm -rf "${WORK:?}/$sid"
  echo "[$i/$n] $key rc=$rc ${secs}s peak=${peak}MB $(date -u +%FT%TZ)"
done 3< "$LIST"
echo "RUN_FINISHED $(grep -c '	DONE	' "$RUN/status.tsv") done, $(grep -c '	FAILED	' "$RUN/status.tsv") failed $(date -u +%FT%TZ)"
