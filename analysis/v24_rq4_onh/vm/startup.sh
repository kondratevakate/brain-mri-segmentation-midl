#!/usr/bin/env bash
# GCE startup script (runs as root at every boot, including a restart after a spot preemption).
# 1) unpack the code tarball from instance metadata attribute rq4-code (base64 tar.gz) into /opt/rq4/code;
# 2) setup.sh (idempotent);
# 3) if /opt/rq4/state/GO exists (written after the smoke QC): run queue.sh, which powers the VM off at the end;
#    else run smoke.sh once, then wait up to 60 min for GO and power off if it never comes (no idle paid VM).
set -uo pipefail
R=/opt/rq4; mkdir -p "$R/code" "$R/state" "$R/out"
LOG=$R/out/startup.log
exec >> "$LOG" 2>&1
echo "BOOT $(date -u +%FT%TZ)"
B=gs://cold-archives-20261113-eg454009/projects/brain-mri-segmentation-midl/rq4_onharmony_segmenters_v1_20261210
# every terminal state is published to the bucket so the local watcher polls the bucket, not ssh (attempt 1 lost
# SMOKE_END to a broken ssh watcher and the VM powered off waiting for GO)
status() { echo "$1 $(date -u +%FT%TZ)" | gcloud storage cp - "$B/status/$1" >/dev/null 2>&1; gcloud storage cp -q "$LOG" "$B/status/startup.log" >/dev/null 2>&1; }
status BOOT
[ -f "$R/state/QUEUE_DONE" ] && { echo "queue already done, powering off"; poweroff; exit 0; }
M=http://metadata.google.internal/computeMetadata/v1/instance/attributes
curl -sf -H "Metadata-Flavor: Google" "$M/rq4-code" | base64 -d | tar xz -C "$R/code" || { echo "no code in metadata"; exit 1; }
curl -sf -H "Metadata-Flavor: Google" "$M/rq4-lic" | base64 -d > "$R/license.txt"; chmod 600 "$R/license.txt"
if ! bash "$R/code/setup.sh"; then echo "SETUP_FAILED $(date -u +%FT%TZ)"; status SETUP_FAILED; sleep 3600; poweroff; exit 1; fi
if [ -f "$R/state/GO" ]; then
  echo "GO present: starting queue $(date -u +%FT%TZ)"
  systemd-run --unit=rq4-queue --collect bash -c "bash $R/code/queue.sh >> $R/out/queue.log 2>&1"
  exit 0
fi
[ -f "$R/state/SMOKE_DONE" ] || { bash "$R/code/smoke.sh"; touch "$R/state/SMOKE_DONE"; }
status SMOKE_END
systemd-run --unit=rq4-gowait --collect bash -c "for i in \$(seq 1 60); do sleep 60; [ -f $R/state/GO ] && exit 0; done; echo no GO after 60 min, powering off >> $LOG; echo NO_GO_POWEROFF | gcloud storage cp - $B/status/NO_GO_POWEROFF; poweroff"
