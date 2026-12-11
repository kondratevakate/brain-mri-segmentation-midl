#!/usr/bin/env bash
# Replace the code tar and startup script in a VM's metadata (takes effect at the next boot; finished jobs are kept).
# usage: update_code.sh <name> <zone> <role>
set -uo pipefail
HERE=$(cygpath -m "$(cd "$(dirname "$0")" && pwd)")
PLAN="C:/Projects/data/projects/brain-mri-segmentation-midl/rq4_fullset_gcp_plan_v1_20261211"
name=$1 zone=$2 role=$3
T=$(cygpath -m "$(mktemp -d -p /c/Users/kondr/AppData/Local/Temp/claude/s/636398998539/scratchpad)"); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/c"; cp "$HERE"/vm/*.sh "$HERE"/vm/sched.py "$PLAN/$role/cases.tsv" "$PLAN/$role/jobs.tsv" "$T/c/" || exit 1
tar --force-local -czf "$T/code.tgz" -C "$T/c" . && base64 -w0 "$T/code.tgz" > "$T/code.b64" || exit 1
gcloud compute instances add-metadata "$name" --zone="$zone" --project=emerald-griffin-454009-v3 \
  --metadata-from-file=rq4-code="$T/code.b64",startup-script="$HERE/vm/startup.sh" --metadata=enable-guest-attributes=TRUE \
  2>&1 | grep -v -i "futurewarning\|warnings.warn"
echo "code updated on $name $(date -u +%FT%TZ)"
