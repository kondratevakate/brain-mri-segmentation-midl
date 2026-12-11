#!/usr/bin/env bash
# One-time VM setup for the RQ4 ON-Harmony segmenter run (idempotent, markers in $R/state).
# Installs docker + uv, builds one venv per tool from the pip freeze of the SIMON segextra run (same versions),
# clones SynthSeg at the SIMON commit and fetches its 2.0 weights (sha256-checked), pulls the FreeSurfer 8.0.0 image
# used for SAMSEG on SIMON (segprod), and downloads the 165 ON-Harmony T1w from public OpenNeuro S3 (sha256-checked).
# Runs as root from the startup script. Log: $R/out/setup.log
set -euo pipefail
R=/opt/rq4
S=$R/state; mkdir -p "$S" "$R/in" "$R/out" "$R/envs" "$R/src"
export HOME=/root PATH=/root/.local/bin:$PATH
step() { [ -f "$S/$1.ok" ] && { echo "skip $1"; return 0; }; echo "== $1 $(date -u +%FT%TZ)"; "$@" && touch "$S/$1.ok"; }

docker_install() { apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker.io time git curl >/dev/null; }
uv_install() { curl -LsSf https://astral.sh/uv/install.sh | sh; }
env_synthseg() {
  rm -rf "$R/envs/synthseg"; uv venv -q --python 3.8 "$R/envs/synthseg" && VIRTUAL_ENV="$R/envs/synthseg" uv pip install -q -r "$R/code/req_synthseg.txt"
  [ -d "$R/src/SynthSeg" ] || git clone -q https://github.com/BBillot/SynthSeg.git "$R/src/SynthSeg"
  git -C "$R/src/SynthSeg" checkout -q 2a2aa3bbfccb83f8253a51ca8b329b9938a2646d
  SEGEXTRA_HOME=$R bash "$R/code/get_synthseg_weights.sh"
}
env_tigerbx() { rm -rf "$R/envs/tigerbx"; uv venv -q --python 3.11 "$R/envs/tigerbx" && VIRTUAL_ENV="$R/envs/tigerbx" uv pip install -q -r "$R/code/req_tigerbx.txt"; }
env_brainchop() { rm -rf "$R/envs/brainchop"; uv venv -q --python 3.11 "$R/envs/brainchop" && VIRTUAL_ENV="$R/envs/brainchop" uv pip install -q -r "$R/code/req_brainchop.txt"; }
fs_image() { docker pull -q freesurfer/freesurfer:8.0.0; }
inputs() {
  local n=0 bad=0
  while read -r cid rel sha; do
    f="$R/in/$cid.nii.gz"
    if [ ! -f "$f" ]; then curl -sSfL --retry 5 -o "$f.part" "https://s3.amazonaws.com/openneuro.org/ds004712/$rel" && mv "$f.part" "$f"; fi
    got=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$got" != "$sha" ]; then echo "sha256 mismatch $cid"; rm -f "$f"; bad=$((bad+1)); fi
    n=$((n+1))
  done < "$R/code/cases.tsv"
  echo "inputs: $n listed, $bad sha256 mismatches"; [ "$bad" -eq 0 ]
}
versions() {
  V=$R/out/versions; mkdir -p "$V"
  for e in synthseg tigerbx brainchop; do VIRTUAL_ENV="$R/envs/$e" uv pip freeze > "$V/pip_freeze_$e.txt"; "$R/envs/$e/bin/python" -V > "$V/python_$e.txt" 2>&1; done
  git -C "$R/src/SynthSeg" rev-parse HEAD > "$V/synthseg_commit.txt"
  docker image inspect freesurfer/freesurfer:8.0.0 --format '{{index .RepoDigests 0}}' > "$V/freesurfer_image.txt"
  find "$R/src/SynthSeg/models" -name '*.h5' | sort | xargs sha256sum > "$V/weights_sha256.txt"
  { uname -a; nproc; free -g | head -2; lscpu | grep 'Model name'; } > "$V/host.txt"
}
{
  step docker_install; step uv_install; step fs_image; step env_synthseg; step env_tigerbx; step env_brainchop
  step inputs; versions
  # tigerbx downloads its onnx models on first use; record their sha256 after the smoke run (smoke.sh)
  echo "SETUP_OK $(date -u +%FT%TZ)"
} 2>&1 | tee -a "$R/out/setup.log"
exit "${PIPESTATUS[0]}"
