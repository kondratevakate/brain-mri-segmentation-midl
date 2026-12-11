#!/usr/bin/env bash
# Run one segmenter on one ON-Harmony T1w. usage: job.sh <tool> <case_id>
# Same tool versions and flags as the SIMON runs: SAMSEG = run_samseg of freesurfer/freesurfer:8.0.0 with default
# options (as segprod-simon-v1-20261203); SynthSeg 2.0 --parc, no --robust; TigerBX 0.5.1 seg (CPU); brainchop 1.1.7
# mindmap / mindsnap --backend cpu --no-turbo (as analysis/segextra/run_model.sh). Threads: $NTHREADS (default 4).
# Writes $R/out/<tool>/<case>/..., appends $R/out/<tool>/runlog.tsv (case, rc, wall_s, maxrss_mb, finished_utc),
# touches DONE only on rc 0. A case with DONE is skipped. The tool's own exit code is kept.
set -uo pipefail
R=/opt/rq4; NTHREADS=${NTHREADS:-4}
tool=$1; cid=$2
in=$R/in/$cid.nii.gz; d=$R/out/$tool/$cid
mkdir -p "$d"
[ -f "$d/DONE" ] && exit 0
export OMP_NUM_THREADS=$NTHREADS ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$NTHREADS TF_NUM_INTRAOP_THREADS=$NTHREADS
E=$R/envs
case $tool in
  samseg)
    rm -rf "$d/samseg_work"
    cmd=(docker run --rm -v "$R/in:/in:ro" -v "$d:/o" -v "$R/license.txt:/lic.txt:ro" -e FS_LICENSE=/lic.txt
         freesurfer/freesurfer:8.0.0 run_samseg -i "/in/$cid.nii.gz" -o /o/samseg_work --threads "$NTHREADS") ;;
  synthseg)
    cmd=("$E/synthseg/bin/python" "$R/src/SynthSeg/scripts/commands/SynthSeg_predict.py" --i "$in" --o "$d/synthseg.nii.gz"
         --vol "$d/synthseg_vol.csv" --qc "$d/synthseg_qc.csv" --parc --cpu --threads "$NTHREADS") ;;
  tigerbx)
    cmd=("$E/tigerbx/bin/python" -I "$R/code/tigerbx_one.py" "$in" "$d") ;;
  brainchop_mindmap)
    cmd=("$E/brainchop/bin/brainchop" "$in" -m mindmap -o "$d/mindmap.nii.gz" --backend cpu --threads "$NTHREADS" --no-turbo) ;;
  brainchop_mindsnap)
    cmd=("$E/brainchop/bin/brainchop" "$in" -m mindsnap -o "$d/mindsnap.nii.gz" --backend cpu --threads "$NTHREADS" --no-turbo) ;;
  *) echo "unknown tool $tool" >&2; exit 2 ;;
esac
tf=$(mktemp)
/usr/bin/time -f "%e %M" -o "$tf" "${cmd[@]}" > "$d/stdout.log" 2> "$d/stderr.log"
rc=$?
if [ "$tool" = samseg ] && [ "$rc" -eq 0 ]; then
  # keep what the SIMON run kept (seg.mgz and the stats files), drop the large intermediate images
  for f in seg.mgz samseg.stats sbtiv.stats samseg.fs.stats; do
    if [ -f "$d/samseg_work/$f" ]; then mv "$d/samseg_work/$f" "$d/"; else echo "missing $f" >> "$d/stderr.log"; rc=3; fi
  done
  [ "$rc" -eq 0 ] && rm -rf "$d/samseg_work"
fi
read -r wall rss < <(tail -n 1 "$tf"); rm -f "$tf"
L=$R/out/$tool/runlog.tsv
( flock 9; [ -s "$L" ] || printf "case\trc\twall_s\tmaxrss_mb\tfinished_utc\n" > "$L"
  printf "%s\t%s\t%s\t%s\t%s\n" "$cid" "$rc" "${wall:-NA}" "$(( ${rss:-0} / 1024 ))" "$(date -u +%FT%TZ)" >> "$L" ) 9>"$L.lock"
[ "$rc" -eq 0 ] && touch "$d/DONE"
exit "$rc"
