#!/usr/bin/env bash
# Record the software and weights used by the extra segmenters: pip freeze per env, SynthSeg commit, and sha256
# of every downloaded weight file. Usage: OUT=<versioned folder> bash versions.sh
set -uo pipefail
ROOT=${SEGEXTRA_HOME:-$HOME/segextra}
: "${OUT:?set OUT}"
V="$OUT/versions"; mkdir -p "$V"
for e in "$ROOT"/envs/*; do
  n=$(basename "$e"); VIRTUAL_ENV="$e" "${UV:-$HOME/.local/bin/uv}" pip freeze > "$V/pip_freeze_$n.txt"
  "$e/bin/python" -V > "$V/python_$n.txt" 2>&1
done
git -C "$ROOT/src/SynthSeg" rev-parse HEAD > "$V/synthseg_commit.txt"
{
  find "$ROOT/src/SynthSeg/models" -name '*.h5'
  find "$HOME/.cache/tigerbx" -type f 2>/dev/null
  find "$HOME/.keras" -type f \( -name '*.h5' -o -name '*.keras' -o -name '*.nii.gz' \) 2>/dev/null
  find "$HOME/.totalsegmentator" -type f -name '*.pth' 2>/dev/null
  find "$HOME/hd-bet_params" -type f 2>/dev/null
} | sort | xargs -r sha256sum | sed "s#$HOME#~#" > "$V/weights_sha256.txt"
uname -a > "$V/host.txt"; nproc >> "$V/host.txt"; free -g | head -2 >> "$V/host.txt"
wc -l "$V"/*.txt
