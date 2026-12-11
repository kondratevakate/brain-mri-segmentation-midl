#!/usr/bin/env bash
# Local puller for the RQ4 full-set VMs (orch 18, 2026-12-11).
# Why: the VM default compute SA has no storage.objects.get on the buckets (403 on `gcloud storage rsync`, the same
# on orch 15's rq4-onh-seg, whose outputs reach the bucket only through a local puller). No IAM change is made.
# Every 20 min, per RUNNING VM: tar the files of /opt/rq4/sync newer than the last successful pull (stats, scripts,
# aseg/aparc+aseg, SAMSEG seg+stats, progress/run logs), copy to the laptop, unpack, and rsync the local folder to the
# bucket prefix the VM was meant to write. The VM-side marker advances only after a successful copy.
# Stops when every VM is TERMINATED/absent. A powered-off VM is NOT restarted here: see final_pull in the status note.
# usage: pull_v25.sh <vm>:<zone>:<role> ...   stdout: one PULL/FAIL/STATE line per VM per round.
set -u
PROJ=emerald-griffin-454009-v3
L0=C:/Projects/data/projects/brain-mri-segmentation-midl
BK=gs://cold-archives-20261113-eg454009/projects/brain-mri-segmentation-midl
dest() { case $1 in srpbs) echo rq4_srpbs_fullset_v1_20261211 ;; *) echo "rq4_onharmony_fullset_v1_20261211/$1" ;; esac; }
pull_one() {  # vm zone role
  local vm=$1 z=$2 role=$3 L="$L0/$(dest "$3")" B="$BK/$(dest "$3")" tmp
  local S="--zone=$z --project=$PROJ --strict-host-key-checking=no"
  mkdir -p "$L/out"; tmp="$L/.pull_$vm.tgz"
  gcloud compute ssh "$vm" $S --command="sudo bash -c 'cd /opt/rq4 && touch /tmp/rq4_next && if [ -f /tmp/rq4_last ]; then find sync -type f -newer /tmp/rq4_last; else find sync -type f; fi > /tmp/rq4_list && tar czf /tmp/rq4_pull.tgz -T /tmp/rq4_list && chmod 644 /tmp/rq4_pull.tgz && wc -l < /tmp/rq4_list'" >"$L/.ssh_$vm.log" 2>&1 \
    || { echo "FAIL $vm ssh $(date -u +%FT%TZ)"; return; }
  gcloud compute scp $S "$vm:/tmp/rq4_pull.tgz" "$tmp" >/dev/null 2>&1 || { echo "FAIL $vm scp $(date -u +%FT%TZ)"; return; }
  (cd "$L/out" && tar --force-local -xzf "$tmp") || { echo "FAIL $vm untar $(date -u +%FT%TZ)"; return; }
  rm -f "$tmp"
  gcloud compute ssh "$vm" $S --command="sudo mv -f /tmp/rq4_next /tmp/rq4_last" >/dev/null 2>&1
  gcloud storage rsync -r -q "$L/out/sync" "$B/out" >/dev/null 2>&1; local rc=$?
  echo "PULL $vm files=$(grep -E '^[0-9]+$' "$L/.ssh_$vm.log" | tail -1) bucket_rc=$rc $(tail -1 "$L/out/sync/progress.log" 2>/dev/null | cut -c1-120)"
}
while true; do
  alive=0
  for spec in "$@"; do
    IFS=: read -r vm z role <<<"$spec"
    st=$(gcloud compute instances describe "$vm" --zone="$z" --project=$PROJ --format="value(status)" 2>/dev/null)
    if [ "$st" = RUNNING ]; then alive=1; pull_one "$vm" "$z" "$role"; else echo "STATE $vm ${st:-absent} $(date -u +%FT%TZ)"; fi
  done
  [ "$alive" -eq 0 ] && { echo "ALL_STOPPED $(date -u +%FT%TZ)"; exit 0; }
  sleep 1200
done
