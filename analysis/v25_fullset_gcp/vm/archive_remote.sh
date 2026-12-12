#!/usr/bin/env bash
# Runs ON the VM as root: stream one tar.gz per subject dir (and one per tool for loose files) of /opt/rq4/out
# to the bucket prefix given as $1; writes /tmp/arch_manifest.tsv (object, bytes, sha256 of the stream).
# Optional $2: comma-separated <tool>/<subject> dirs to archive only those (smoke test, orch 21).
set -u
BK=$1; ONLY=${2:-}; cd /opt/rq4/out; : > /tmp/arch_manifest.tsv; : > /tmp/arch_err.log; fails=0
up() { # object-name, then paths
  local name=$1; shift
  tar czf - "$@" | tee >(sha256sum | cut -d' ' -f1 > /tmp/arch_sha) >(wc -c > /tmp/arch_bytes) \
    | gcloud storage cp -q - "$BK/$name" 2>>/tmp/arch_err.log
  local rc=${PIPESTATUS[0]}${PIPESTATUS[2]}
  wait; sleep 1
  if [ "$rc" = 00 ]; then printf '%s\t%s\t%s\n' "$name" "$(cat /tmp/arch_bytes)" "$(cat /tmp/arch_sha)" >> /tmp/arch_manifest.tsv
  else echo "FAIL $name rc=$rc" >> /tmp/arch_err.log; fails=$((fails+1)); fi
}
if [ -n "$ONLY" ]; then
  IFS=, read -ra sel <<< "$ONLY"
  for s in "${sel[@]}"; do [ -d "$s" ] && up "$s.tar.gz" "$s" || { echo "MISSING $s" >> /tmp/arch_err.log; fails=$((fails+1)); }; done
  echo "OBJECTS $(wc -l < /tmp/arch_manifest.tsv) FAILS $fails"; exit 0
fi
for t in */; do t=${t%/}
  mapfile -t loose < <(find "$t" -maxdepth 1 -type f | sort)
  [ ${#loose[@]} -gt 0 ] && up "$t/_tool_files.tar.gz" "${loose[@]}"
  for s in "$t"/*/; do s=${s%/}; [ -d "$s" ] && up "$t/$(basename "$s").tar.gz" "$s"; done
done
echo "OBJECTS $(wc -l < /tmp/arch_manifest.tsv) FAILS $fails"
