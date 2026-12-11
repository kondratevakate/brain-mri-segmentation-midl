#!/usr/bin/env bash
# Create one spot VM of the RQ4 full-set run, zones in the given order (cheapest region first); spot only, no
# on-demand fallback. usage: launch.sh <name> <role> <machine> <disk_gb> <task> <budget_h> <price_usd_h> <max_run> <zone>...
# Code tar = vm/*.sh + vm/sched.py + the role's cases.tsv/jobs.tsv (restricted plan folder); the licence file is
# passed as base64 metadata and never printed. Runs under Git Bash with the Windows gcloud (paths via cygpath -m).
set -uo pipefail
HERE=$(cygpath -m "$(cd "$(dirname "$0")" && pwd)")
PLAN="C:/Projects/data/projects/brain-mri-segmentation-midl/rq4_fullset_gcp_plan_v1_20261211"
LIC="C:/Projects/cache/external/freesurfer/license.txt"
PROJ=emerald-griffin-454009-v3
BK=gs://cold-archives-20261113-eg454009/projects/brain-mri-segmentation-midl
name=$1 role=$2 mt=$3 disk=$4 task=$5 budget=$6 price=$7 maxrun=$8; shift 8
case $role in srpbs) B=$BK/rq4_srpbs_fullset_v1_20261211 ;; *) B=$BK/rq4_onharmony_fullset_v1_20261211/$role ;; esac
T=$(cygpath -m "$(mktemp -d -p /c/Users/kondr/AppData/Local/Temp/claude/s/636398998539/scratchpad)")
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/c"
cp "$HERE"/vm/*.sh "$HERE"/vm/sched.py "$PLAN/$role/cases.tsv" "$PLAN/$role/jobs.tsv" "$T/c/" || exit 1
tar --force-local -czf "$T/code.tgz" -C "$T/c" . || { echo "tar failed"; exit 1; }
base64 -w0 "$T/code.tgz" > "$T/code.b64"; base64 -w0 "$LIC" > "$T/lic.b64"
echo "code tar: $(tar --force-local -tzf "$T/code.tgz" | tr '\n' ' ')"
for z in "$@"; do
  echo "== $name try $z $(date -u +%FT%TZ)"
  if gcloud compute instances create "$name" --project=$PROJ --zone="$z" --machine-type="$mt" \
      --provisioning-model=SPOT --instance-termination-action=STOP --max-run-duration="$maxrun" \
      --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size="${disk}GB" --boot-disk-type=pd-balanced \
      --labels=paper=midl2027,owner=orch17,task="$task" --scopes=https://www.googleapis.com/auth/devstorage.read_write \
      --metadata-from-file=startup-script="$HERE/vm/startup.sh",rq4-code="$T/code.b64",rq4-lic="$T/lic.b64" \
      --metadata=enable-guest-attributes=TRUE,rq4-role="$role",rq4-bucket="$B",rq4-price="$price",rq4-budget-h="$budget" --format="value(name,zone)" 2>"$T/err"; then
    gcloud compute disks add-labels "$name" --zone="$z" --project=$PROJ --labels=paper=midl2027,owner=orch17,task="$task" >/dev/null 2>&1 \
      && echo "disk labelled"
    echo "CREATED $name $z"; exit 0
  fi
  grep -v -i "futurewarning\|warnings.warn" "$T/err" | tail -3
done
echo "FAILED $name: not created in $* (see errors above)"; exit 1
