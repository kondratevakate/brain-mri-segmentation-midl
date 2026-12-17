#!/usr/bin/env bash
# FastSurfer 2.5.3 seg-only on a GCP T4 VM for the error-budget extension (RQ3 motion, OpenNeuro ds004332 1.3.0, CC0).
# Same image and flags as the MR-ART and ON-Harmony GPU runs (provenance/mrart_vm.sh):
#   --seg_only --no_cereb --no_hypothal --device cuda --viewagg_device cuda
# Subcommands (all required arguments explicit; logs under $BASE/logs):
#   setup                 check GPU driver, docker + NVIDIA container runtime, pull the pinned image
#   fetch SHA_LIST URL    download every "<sha256> *<relpath>" file of SHA_LIST from URL/<relpath>
#                         (public OpenNeuro S3), then verify all against SHA_LIST (rc != 0 on any mismatch)
#   run SHA_LIST P THR    segment every input of SHA_LIST (already under $BASE/raw) with P parallel
#                         containers, THR CPU threads each; resumable (DONE skipped), a STOP file stops new starts
#   progress              one line: done / failed / total, elapsed, ETA, running containers
#   finish GRACE_MIN      write ALL_FINISHED and power the VM off after GRACE_MIN minutes (pull window);
#                         chain as `fs_vm.sh run ...; fs_vm.sh finish 60` so it fires even if the run fails
# BASE must be set explicitly (one BASE per dataset).
set -u
: "${BASE:?set BASE explicitly}"
IMG="deepmi/fastsurfer@sha256:8aa18bae0a287a8925cb26c8903e77043880f21911f2e08821253e41a54f8e7f"
IN=$BASE/raw; OUT=$BASE/out; LOGS=$BASE/logs; STATUS=$BASE/status.tsv
mkdir -p "$IN" "$OUT" "$LOGS"

sid_of() { local f=${1##*/}; f=${f%.gz}; f=${f%.nii}; echo "${f%_T1w}"; }

seg_one() {  # $1 = relpath under $IN, $2 = threads
  local rel=$1 thr=$2 sid log rc s0 secs t0 t1 attempt
  sid=$(sid_of "$rel")
  grep -q -P "^${sid}\tDONE\t" "$STATUS" 2>/dev/null && return 0
  [ -e "$BASE/STOP" ] && return 0
  for attempt in 1 2; do   # one retry, then FAILED
    rm -rf "${OUT:?}/$sid"
    log="$LOGS/${sid}_${attempt}.log"
    t0=$(date -u +%FT%TZ); s0=$(date +%s)
    sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$IN:/in:ro" -v "$OUT:/out" "$IMG" \
      --t1 "/in/$rel" --sid "$sid" --sd /out --seg_only --no_cereb --no_hypothal \
      --device cuda --viewagg_device cuda --threads "$thr" < /dev/null > "$log" 2>&1
    rc=$?; t1=$(date -u +%FT%TZ); secs=$(( $(date +%s) - s0 ))
    # exit 0 is not enough (FastSurfer can exit 0 after a traceback): need labels, mask, stats and a clean log
    [ $rc -eq 0 ] && [ ! -s "$OUT/$sid/mri/aparc.DKTatlas+aseg.deep.mgz" ] && rc=97
    [ $rc -eq 0 ] && [ ! -s "$OUT/$sid/mri/mask.mgz" ] && rc=98
    [ $rc -eq 0 ] && [ ! -s "$OUT/$sid/stats/aseg+DKT.stats" ] && rc=96
    [ $rc -eq 0 ] && grep -q -E 'Traceback|AssertionError|RuntimeError' "$log" && rc=99
    echo -e "$t0\t$t1\t$sid\tattempt$attempt\trc=$rc\t${secs}s\tthreads=$thr" >> "$BASE/usage.log"
    [ $rc -eq 0 ] && break
  done
  if [ $rc -eq 0 ]; then echo -e "$sid\tDONE\t$secs\t$t1" >> "$STATUS"
  else echo -e "$sid\tFAILED\trc=$rc\t$t1" >> "$STATUS"; fi
}
export -f seg_one sid_of
export BASE IMG IN OUT LOGS STATUS

relpaths() { awk '{p=$2; sub(/^\*/, "", p); print p}' "$1" | grep .; }

case "${1:-}" in
setup)
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$LOGS/gpu.txt" || { echo "NO GPU DRIVER"; exit 3; }
  if ! command -v docker >/dev/null; then
    sudo apt-get update -q && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker.io
  fi
  if ! sudo docker info 2>/dev/null | grep -qi nvidia; then
    if ! command -v nvidia-ctk >/dev/null; then
      curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
      curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
      sudo apt-get update -q && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q nvidia-container-toolkit
    fi
    sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
  fi
  sudo docker pull "$IMG" > "$LOGS/pull.log" 2>&1 || { echo "PULL FAILED"; tail -5 "$LOGS/pull.log"; exit 4; }
  sudo docker run --rm --gpus all --entrypoint nvidia-smi "$IMG" -L || { echo "GPU NOT VISIBLE IN CONTAINER"; exit 5; }
  echo SETUP_DONE
  ;;
fetch)
  LIST=${2:?sha list}; URL=${3:?base url}
  relpaths "$LIST" | while read -r rel; do
    mkdir -p "$IN/$(dirname "$rel")"
    [ -s "$IN/$rel" ] || curl -fsS --retry 5 -o "$IN/$rel" "$URL/$rel" || echo "DOWNLOAD FAILED $rel"
  done
  (cd "$IN" && sha256sum -c --quiet "$LIST") > "$LOGS/fetch_verify.log" 2>&1
  rc=$?
  echo "files: $(relpaths "$LIST" | wc -l) listed, sha256 check rc=$rc"
  exit $rc
  ;;
run)
  LIST=${2:?sha list}; P=${3:?parallel}; THR=${4:?threads}
  (cd "$IN" && sha256sum -c --quiet "$LIST") || { echo "INPUT CHECKSUM MISMATCH"; exit 6; }
  touch "$STATUS"; date -u +%s > "$BASE/run_start"; relpaths "$LIST" | wc -l > "$BASE/run_total"
  relpaths "$LIST" | xargs -P "$P" -I{} bash -c 'seg_one "$1" "$2"' _ {} "$THR"
  echo "RUN_FINISHED $(date -u +%FT%TZ): $(grep -c -P '\tDONE\t' "$STATUS") done, $(grep -c -P '\tFAILED\t' "$STATUS") failed" | tee -a "$BASE/usage.log"
  ;;
finish)
  # Run after `run` with `;` (not `&&`), so the VM powers off whether the run succeeded or not. GRACE_MIN is the
  # pull window in minutes; a laptop watcher that sleeps can no longer keep an idle GPU VM billed until max-run.
  GRACE=${2:?grace minutes}
  case "$GRACE" in ''|*[!0-9]*) echo "GRACE_MIN must be a whole number of minutes"; exit 2 ;; esac
  echo "ALL_FINISHED $(date -u +%FT%TZ), poweroff in ${GRACE} min" | tee -a "$BASE/usage.log"
  sudo shutdown -h "+$GRACE"
  ;;
progress)
  d=$(grep -c -P '\tDONE\t' "$STATUS" 2>/dev/null); fl=$(grep -c -P '\tFAILED\t' "$STATUS" 2>/dev/null)
  tot=$(cat "$BASE/run_total" 2>/dev/null || echo 0); st=$(cat "$BASE/run_start" 2>/dev/null || date -u +%s)
  el=$(( $(date -u +%s) - st )); left=$(( tot - ${d:-0} - ${fl:-0} ))
  if [ "${d:-0}" -gt 0 ]; then eta=$(( el * left / (d + fl) )); else eta=-1; fi
  echo "$(date -u +%FT%TZ) done ${d:-0} failed ${fl:-0} total $tot elapsed ${el}s eta ${eta}s running $(sudo docker ps -q | wc -l)"
  ;;
*) echo "usage: BASE=<dir> $0 setup | fetch SHA_LIST URL | run SHA_LIST P THREADS | finish GRACE_MIN | progress"; exit 2 ;;
esac
