#!/usr/bin/env bash
# SynthSeg 2.0 weights: the UCL SharePoint link in the SynthSeg README returned 404 on 2026-12-05. The same files are
# the git-annex objects of FreeSurfer (github freesurfer/freesurfer, branch dev, mri_synthseg/*.h5), served from the
# FreeSurfer annex remote named in the FS BuildGuide. The annex key holds the SHA256, which is checked after download.
set -euo pipefail
ROOT=${SEGEXTRA_HOME:-$HOME/segextra}
B=https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/repo/annex.git/annex/objects
cd "$ROOT/src/SynthSeg/models"
while read -r name key; do
  h=$(echo -n "$key" | md5sum | cut -c1-6)
  curl -sSfL -o "$name.part" "$B/${h:0:3}/${h:3:3}/$key/$key"
  want=${key#*--}; want=${want%%.*}
  got=$(sha256sum "$name.part" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "sha256 mismatch for $name" >&2; rm -f "$name.part"; exit 1; }
  mv "$name.part" "$name"; echo "$name $got ok"
done <<KEYS
synthseg_2.0.h5 SHA256E-s53079152--f190bfd742f450ef3ca2c9df9ed4d2e0232b3a74471da5e51b7770bacdf80c3e.0.h5
synthseg_parc_2.0.h5 SHA256E-s53090840--83bb1de76fb6f173c6dacacd433f81209fc6abb1dbc179a930ec06ecabbeb684.0.h5
synthseg_qc_2.0.h5 SHA256E-s49878004--fb92e37daa0842bdd8a03bc06a3b36b0d38810e31c714659cedd09119c0abfb7.0.h5
KEYS
