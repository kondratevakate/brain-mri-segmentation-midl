#!/usr/bin/env bash
# Full queue on the VM: 165 cases x 5 tools, $WORKERS jobs at once (default 4 x 4 threads = 16 vCPU), ordered by case
# so a partial result holds all tools for the first cases. Resumable (DONE markers). Progress line per finished job in
# $R/out/progress.log: [k/N] tool case rc wall elapsed eta fails. A background loop syncs $R/out to the bucket every
# 10 min. At the end: final sync, ALL_FINISHED marker (local and in the bucket), then poweroff (VM stops, disk kept).
set -uo pipefail
R=/opt/rq4; WORKERS=${WORKERS:-4}
B=gs://cold-archives-20261113-eg454009/projects/brain-mri-segmentation-midl/rq4_onharmony_segmenters_v1_20261210
P=$R/out/progress.log
TOOLS="samseg synthseg tigerbx brainchop_mindmap brainchop_mindsnap"
J=$R/state/jobs.txt
: > "$J"
while read -r cid _ _; do for t in $TOOLS; do echo "$t $cid" >> "$J"; done; done < "$R/code/cases.tsv"
N=$(wc -l < "$J")
echo "QUEUE_START $(date -u +%FT%TZ) jobs=$N workers=$WORKERS" >> "$P"
echo "QUEUE_START $(date -u +%FT%TZ) jobs=$N workers=$WORKERS" | gcloud storage cp - "$B/status/QUEUE_START" >> "$R/state/sync.log" 2>&1
sync_out() { gcloud storage rsync -r -q "$R/out" "$B/out" >> "$R/state/sync.log" 2>&1; echo "sync rc=$? $(date -u +%FT%TZ)" >> "$R/state/sync.log"; }
( while true; do sync_out; sleep 600; done ) &   # first sync at once, then every 10 min
SYNCPID=$!
T0=$(date +%s); export T0 N P R
one() {
  t=$1; c=$2
  if [ -f "$R/out/$t/$c/DONE" ]; then rc=skip; w=0; else
    s=$(date +%s); bash "$R/code/job.sh" "$t" "$c"; rc=$?; w=$(( $(date +%s) - s )); fi
  ( flock 9
    k=$(( $(cat "$R/state/k" 2>/dev/null || echo 0) + 1 )); echo "$k" > "$R/state/k"
    [ "$rc" = 0 ] || [ "$rc" = skip ] || echo "$t $c" >> "$R/state/failed.txt"
    f=$(cat "$R/state/failed.txt" 2>/dev/null | wc -l)
    el=$(( $(date +%s) - T0 )); eta=$(( el * (N - k) / k ))
    echo "[$k/$N] $t $c rc=$rc wall=${w}s elapsed=${el}s eta=${eta}s fails=$f $(date -u +%FT%TZ)" >> "$P" ) 9>"$R/state/k.lock"
}
export -f one
rm -f "$R/state/k" "$R/state/failed.txt"
xargs -P "$WORKERS" -L 1 bash -c 'one "$0" "$1"' < "$J"
nf=$(cat "$R/state/failed.txt" 2>/dev/null | wc -l)
echo "QUEUE_END $(date -u +%FT%TZ) failed=$nf" >> "$P"
kill "$SYNCPID" 2>/dev/null
# tigerbx onnx models were downloaded on first use: record them with the versions
find /root/.cache/tigerbx -type f -name '*.onnx' 2>/dev/null | sort | xargs -r sha256sum >> "$R/out/versions/weights_sha256.txt"
echo "ALL_FINISHED $(date -u +%FT%TZ) failed=$nf" >> "$P"
sync_out
echo "ALL_FINISHED $(date -u +%FT%TZ) failed=$nf" | gcloud storage cp - "$B/status/ALL_FINISHED" >> "$R/state/sync.log" 2>&1
touch "$R/state/QUEUE_DONE"
sleep 60
poweroff
