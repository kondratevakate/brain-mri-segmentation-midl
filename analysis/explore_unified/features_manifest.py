"""Manifest of native image + FastSurfer label map for every non-SRPBS FastSurfer 2.5.3 scan in the unified table.

Native image: mri/orig/001.mgz when kept, else the raw BIDS NIfTI (same rule as build_unified.native_image).
SRPBS is left out: only the conformed uint8 orig.mgz exists here, and noise / spectra on it are not physical.
Optional --shards N writes manifest_0..N-1.tsv (round robin) for parallel idle-priority workers.

usage: python -I features_manifest.py --table <unified folder> --out <folder> [--shards 2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    df = pd.read_parquet(a.table / "unified_volumes_long.parquet",
                         columns=["dataset", "scan_key", "segmenter", "label_file", "sidecar", "geometry_source"])
    s = df[(df.segmenter == "fastsurfer") & (df.dataset != "SRPBS")].drop_duplicates(["dataset", "scan_key"])
    rows, missing = [], 0
    for r in s.itertuples():
        sd = Path(r.label_file).parent.parent
        lab = sd / "mri/aparc.DKTatlas+aseg.deep.mgz"
        nat = sd / "mri/orig/001.mgz"
        if not nat.exists() and isinstance(r.sidecar, str) and r.sidecar:
            sc = Path(r.sidecar)
            nat = next((sc.with_name(sc.name.replace(".json", e)) for e in (".nii.gz", ".nii")
                        if sc.with_name(sc.name.replace(".json", e)).exists()), nat)
        if not (nat.exists() and lab.exists()):
            missing += 1
            continue
        rows.append({"dataset": r.dataset, "scan_key": r.scan_key, "native": str(nat), "labels": str(lab)})
    m = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    m.to_csv(a.out / "manifest.tsv", sep="\t", index=False)
    for k in range(a.shards if a.shards > 1 else 0):
        m.iloc[k::a.shards].to_csv(a.out / f"manifest_{k}.tsv", sep="\t", index=False)
    print(m.groupby("dataset").size().to_dict(), f"; {missing} scans without native image or labels")


if __name__ == "__main__":
    main()
