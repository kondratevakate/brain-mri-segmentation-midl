#!/usr/bin/env bash
# Create one isolated uv venv per extra segmenter in WSL (machine-local, not synced).
# Versions are pinned here and recorded by versions.sh. Usage: bash setup_envs.sh [model ...]
set -euo pipefail
ROOT=${SEGEXTRA_HOME:-$HOME/segextra}
mkdir -p "$ROOT/envs" "$ROOT/src" "$ROOT/logs"
TORCH_CPU="--index-url https://download.pytorch.org/whl/cpu"
# torch and torchvision both from the CPU index: a PyPI torchvision next to a CPU torch failed with
# "operator torchvision::nms does not exist" (2026-12-05).

mk() { uv venv -q --python "$2" "$ROOT/envs/$1"; }
pipi() { local e=$1; shift; VIRTUAL_ENV="$ROOT/envs/$e" uv pip install -q "$@"; }

setup_tigerbx() {
  mk tigerbx 3.11
  pipi tigerbx "tigerbx[cpu] @ https://github.com/htylab/tigerbx/archive/refs/tags/v0.5.1.tar.gz" nibabel matplotlib
}
setup_brainchop() {
  mk brainchop 3.11
  pipi brainchop "brainchop==1.1.7" numpy nibabel
}
setup_synthseg() {
  # README (master 2a2aa3b): Python 3.8, tensorflow 2.2.0, keras 2.3.1, protobuf 3.20.3, nibabel 5.0.1; CPU build of TF.
  mk synthseg 3.8
  [ -d "$ROOT/src/SynthSeg" ] || git clone -q https://github.com/BBillot/SynthSeg.git "$ROOT/src/SynthSeg"
  git -C "$ROOT/src/SynthSeg" checkout -q 2a2aa3bbfccb83f8253a51ca8b329b9938a2646d
  pipi synthseg tensorflow-cpu==2.2.0 keras==2.3.1 protobuf==3.20.3 numpy==1.23.5 nibabel==5.0.1 scipy
}
setup_antspynet() {
  mk antspynet 3.11
  pipi antspynet antspynet==0.3.2 antspyx==0.6.3
}
setup_totalseg() {
  mk totalseg 3.11
  pipi totalseg torch torchvision $TORCH_CPU
  pipi totalseg TotalSegmentator==2.18.0
}
setup_hdbet() {
  mk hdbet 3.11
  pipi hdbet torch torchvision $TORCH_CPU
  pipi hdbet hd-bet==2.0.1
}

models=${*:-tigerbx brainchop synthseg antspynet totalseg hdbet}
for m in $models; do
  t0=$(date +%s)
  if "setup_$m" > "$ROOT/logs/setup_$m.log" 2>&1; then echo "setup $m ok $(( $(date +%s)-t0 ))s"
  else echo "setup $m FAILED rc=$? (see $ROOT/logs/setup_$m.log)"; fi
done
