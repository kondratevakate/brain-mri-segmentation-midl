#!/usr/bin/env bash
# Archive the full per-subject output dirs of one RQ4 VM to the cold bucket (orch 20, 2026-12-11).
# Kate approved route (a) on 2026-12-11: a temporary roles/storage.objectCreator grant for the VM's compute SA,
# limited by an IAM condition to the project prefix and a short time window, revoked right after the copy.
# The VM streams one tar.gz per subject dir straight to the bucket (vm/archive_remote.sh): no extra disk, few
# objects (ARCHIVE class charges per operation). The SA can create but not read or list, so the check runs here
# with Kate's credentials: object count and bytes in the bucket against the VM-side manifest.
# usage: archive_vm.sh <vm> <zone> <dest-folder> [only]   exit 0 only if the check passes
# [only] = comma-separated <tool>/<subject> dirs (smoke test). Give every VM its own dest folder: the check counts
# everything under <dest>/full.
set -euo pipefail
VM=$1; Z=$2; DEST=$3; ONLY=${4:-}
PROJ=emerald-griffin-454009-v3; S="--zone=$Z --project=$PROJ --strict-host-key-checking=no"
BK=gs://cold-archives-20261113-eg454009/projects/brain-mri-segmentation-midl/$DEST/full
L=C:/Projects/data/projects/brain-mri-segmentation-midl/rq4_archive_v1_20261211; mkdir -p "$L"
HERE=$(cd "$(dirname "$0")" && pwd)
gcloud compute scp $S "$HERE/vm/archive_remote.sh" "$VM:/tmp/archive_remote.sh" >/dev/null
gcloud compute ssh "$VM" $S --command="sudo bash /tmp/archive_remote.sh $BK $ONLY; sudo cat /tmp/arch_err.log | tail -5"
gcloud compute scp $S "$VM:/tmp/arch_manifest.tsv" "$L/manifest_$VM.tsv" >/dev/null
n_local=$(wc -l < "$L/manifest_$VM.tsv")
n_bk=$(gcloud storage ls "$BK/**" 2>/dev/null | grep -c '\.tar\.gz$' || true)
b_local=$(awk -F'\t' '{s+=$2} END{printf "%d", s}' "$L/manifest_$VM.tsv")
b_bk=$(gcloud storage du -s "$BK" 2>/dev/null | awk '{print $1}')
echo "CHECK $VM dest=$DEST manifest=$n_local bucket=$n_bk bytes_manifest=$b_local bytes_bucket=$b_bk $(date -u +%FT%TZ)" | tee -a "$L/archive.log"
[ "$n_local" -eq "$n_bk" ] && [ "$b_local" = "$b_bk" ]
