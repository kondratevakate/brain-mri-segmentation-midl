#!/usr/bin/env bash
# One-time VM setup for the RQ4 full-set run (idempotent, markers in $R/state). Runs as root from startup.sh.
# - docker + the two FreeSurfer images of the SIMON segprod run (freesurfer/freesurfer:7.4.1 and :8.0.0); the
#   build-stamp inside each image must equal the SIMON recon-all logs, otherwise setup fails.
# - inputs: ON-Harmony from public OpenNeuro S3 (ds004712), SRPBS by streaming Kate's own archive
#   gs://datasets_originals/SRPBS_TS.tar.gz and extracting only the listed T1w members; every file is checked against
#   the sha256 of the local manifest (cases.tsv column 4). No image content is printed; logs carry counts only.
# Log: $R/sync/setup.log
set -euo pipefail
R=/opt/rq4; S=$R/state; mkdir -p "$S" "$R/in" "$R/out" "$R/sync/versions"
: "${ROLE:?ROLE unset}"
FS74_STAMP=freesurfer-linux-centos8_x86_64-7.4.1-20230613-7eb8460      # SIMON segprod fs74 recon-all.log
FS8_STAMP=freesurfer-linux-rocky8_x86_64-8.0.0-20250203-0f2bd3a        # SIMON segprod fs8 recon-all.log
step() { [ -f "$S/$1.ok" ] && { echo "skip $1"; return 0; }; echo "== $1 $(date -u +%FT%TZ)"; logger -t rq4 "setup step $1"; "$@" && touch "$S/$1.ok"; }

docker_install() { apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker.io time >/dev/null; }
images() {
  # a pull interrupted by a full disk leaves a corrupt blob in containerd's ingest store ("unexpected commit digest");
  # clear it and retry once
  local t
  for t in 7.4.1 8.0.0; do
    docker pull -q "freesurfer/freesurfer:$t" && continue
    echo "pull $t failed; clearing containerd ingest and retrying"
    systemctl stop docker containerd; rm -rf /var/lib/containerd/io.containerd.content.v1.content/ingest/*
    systemctl start containerd docker; sleep 5
    docker pull -q "freesurfer/freesurfer:$t" || return 1
  done
  a=$(docker run --rm freesurfer/freesurfer:7.4.1 bash -c 'cat $FREESURFER_HOME/build-stamp.txt')
  b=$(docker run --rm freesurfer/freesurfer:8.0.0 bash -c 'cat $FREESURFER_HOME/build-stamp.txt')
  echo "build-stamp 7.4.1 image: $a"; echo "build-stamp 8.0.0 image: $b"; logger -t rq4 "build-stamps: $a | $b"
  [ "$a" = "$FS74_STAMP" ] && [ "$b" = "$FS8_STAMP" ] || { echo "build-stamp differs from SIMON"; return 1; }
}
inputs_onh() {
  local n=0 bad=0
  while IFS=$'\t' read -r cid _person rel sha; do
    f="$R/in/$cid.nii.gz"
    [ -f "$f" ] || { curl -sSfL --retry 5 -o "$f.part" "https://s3.amazonaws.com/openneuro.org/ds004712/$rel" && mv "$f.part" "$f"; }
    [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ] || { echo "sha256 mismatch (case $((n+1)))"; rm -f "$f"; bad=$((bad+1)); }
    n=$((n+1))
  done < "$R/code/cases.tsv"
  echo "inputs: $n listed, $bad sha256 mismatches"; logger -t rq4 "inputs: $n listed, $bad sha256 mismatches"; [ "$bad" -eq 0 ]
}
inputs_srpbs() {
  local n=0 bad=0 raw=$R/raw
  mkdir -p "$raw"; cut -f3 "$R/code/cases.tsv" > "$S/members.txt"
  # The VM service account has no storage.objects.get on gs://datasets_originals (403, 2026-12-11), so the laptop
  # pushes the listed T1w files (same sha256 manifest) into $R/in by scp and then touches $S/inputs_pushed.
  # Wait for that marker for up to 120 min; the sha256 check below is unchanged.
  local w=0
  until [ -f "$S/inputs_pushed" ]; do
    [ "$w" -ge 120 ] && { echo "no inputs_pushed marker after 120 min"; break; }
    [ $((w % 10)) -eq 0 ] && echo "waiting for laptop push of SRPBS inputs (${w} min)"
    sleep 60; w=$((w+1))
  done
  while IFS=$'\t' read -r cid _person member sha; do
    f="$R/in/$cid.nii.gz"
    [ -f "$f" ] || { [ -f "$raw/$member" ] && mv "$raw/$member" "$f"; }
    if [ ! -f "$f" ]; then echo "missing (case $((n+1)))"; bad=$((bad+1));
    elif [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$sha" ]; then echo "sha256 mismatch (case $((n+1)))"; rm -f "$f"; bad=$((bad+1)); fi
    n=$((n+1))
  done < "$R/code/cases.tsv"
  rm -rf "$raw"
  echo "inputs: $n listed, $bad missing or sha256 mismatches"; logger -t rq4 "inputs: $n listed, $bad missing or sha256 mismatches"; [ "$bad" -eq 0 ]
}
versions() {
  V=$R/sync/versions
  for t in 7.4.1 8.0.0; do
    docker image inspect "freesurfer/freesurfer:$t" --format '{{index .RepoDigests 0}}' > "$V/freesurfer_${t}_image.txt"
    docker run --rm "freesurfer/freesurfer:$t" bash -c 'cat $FREESURFER_HOME/build-stamp.txt' > "$V/freesurfer_${t}_build_stamp.txt"
  done
  { uname -a; nproc; free -g | head -2; lscpu | grep 'Model name'; docker --version;
    curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/machine-type; echo; } > "$V/host.txt"
  cp "$R/code/jobs.tsv" "$R/code/cases.tsv" "$V/"
  cp "$R/code/job.sh" "$R/code/sched.py" "$R/code/setup.sh" "$V/"
}
{
  step docker_install; step images
  if [ "$ROLE" = srpbs ]; then step inputs_srpbs; else step inputs_onh; fi
  versions
  echo "SETUP_OK $(date -u +%FT%TZ)"
} 2>&1 | tee -a "$R/sync/setup.log"
exit "${PIPESTATUS[0]}"
