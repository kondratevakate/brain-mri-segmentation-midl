#!/usr/bin/env bash
# GCE startup script for the RQ4 full-set run (runs as root at every boot, also after a spot preemption + restart).
# Metadata: rq4-code (base64 tar.gz of vm/ + this VM's cases.tsv/jobs.tsv), rq4-lic (FreeSurfer licence, base64),
# rq4-role (onh-a|onh-b|onh-c|srpbs), rq4-bucket (gs:// output prefix), rq4-price (USD/h), rq4-budget-h.
# Bucket access uses the VM's default compute service account. On 2026-12-11 that account had NO storage role in the
# project, so bucket writes fail (logged, not fatal) until Kate grants one; the run does not depend on the bucket.
# Status therefore also goes to guest attributes (rq4/*, `gcloud compute instances get-guest-attributes`) and the
# serial console (logger -t rq4), which need no storage permission. Full outputs stay on the VM disk.
# 1) unpack code; 2) setup.sh (idempotent); 3) start sched.py under systemd (it resumes: finished jobs are skipped).
# No GO gate: the FreeSurfer jobs take 4-7 h, so the smoke is the first wave of the production queue, checked from
# the bucket (live step timings and memory) by the launching session.
set -uo pipefail
R=/opt/rq4; mkdir -p "$R/code" "$R/state" "$R/out" "$R/sync"
LOG=$R/sync/startup.log
exec >> "$LOG" 2>&1
echo "BOOT $(date -u +%FT%TZ)"
M=http://metadata.google.internal/computeMetadata/v1/instance/attributes
md() { curl -sf -H "Metadata-Flavor: Google" "$M/$1"; }
B=$(md rq4-bucket); ROLE=$(md rq4-role)
ga() { curl -sf -X PUT --data "$2" -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/rq4/$1" >/dev/null; }
status() { logger -t rq4 "STATUS $1"; ga status "$1 $(date -u +%FT%TZ)"
  echo "$1 $(date -u +%FT%TZ)" | gcloud storage cp - "$B/status/$1" >/dev/null 2>&1; gcloud storage cp -q "$LOG" "$B/status/startup.log" >/dev/null 2>&1; }
status BOOT
[ -f "$R/state/QUEUE_DONE" ] && { echo "queue already done, powering off"; poweroff; exit 0; }
md rq4-code | base64 -d | tar xz -C "$R/code" || { echo "no code in metadata"; status NO_CODE; exit 1; }
md rq4-lic | base64 -d > "$R/license.txt"; chmod 600 "$R/license.txt"
if ! ROLE=$ROLE bash "$R/code/setup.sh"; then
  echo "SETUP_FAILED $(date -u +%FT%TZ)"; logger -t rq4 "$(tail -n 5 $R/sync/setup.log | grep -v '^Get:')"; status SETUP_FAILED
  gcloud storage cp -q "$R/sync/setup.log" "$B/status/setup.log" >/dev/null 2>&1
  sleep 1800; poweroff; exit 1
fi
status SETUP_OK
systemd-run --unit=rq4-sched --collect --setenv=ROLE="$ROLE" --setenv=B="$B" \
  --setenv=PRICE="$(md rq4-price)" --setenv=BUDGET_H="$(md rq4-budget-h)" \
\
  bash -c "python3 -u $R/code/sched.py >> $R/sync/sched.log 2>&1"
echo "sched started $(date -u +%FT%TZ)"
