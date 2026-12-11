"""Explore 8. Native acquisition geometry for every SIMON scan of the unified table, read from the raw BIDS NIfTI header.

scan_features_table_v3 left voxel_vol_mm3 empty for all SIMON rows because native_image() skips SIMON (the FastSurfer
inputs there are interpolated copies). The acquisition voxel is a property of the raw run the copy was made from:
- keys "ses-NNN[_acq-X]_run-K" -> that raw BIDS run;
- bare "ses-NNN" -> the input file named in segextra-simon-v1 cases.tsv (run-1);
- augmented copies ("_rN", "_orig", doubled suffixes) -> the source in the floor inputs manifest; an "_orig" copy
  not listed there -> run-1, as fig2_segmenters run_config states ("FS7.4 on original run-1").
geometry_source records which rule applied for each key.

Usage (all arguments required): python -I simon_geometry.py <unified_dir> <out_tsv>
Prints aggregates only. The output TSV holds scan keys of SIMON (public single-subject dataset), kept in the data folder.
"""
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_unified import PRJ, RAW, geometry  # noqa: E402

FLOOR_MANIFEST = PRJ / "floor-fastsurfer-simon-20261130/inputs/manifest.json"
SEGEXTRA_CASES = PRJ / "segextra-simon-v1-20261204/cases.tsv"


def _one(raw_root: Path, ses: str, name: str, how: str) -> tuple[Path | None, str]:
    hits = sorted(raw_root.glob(f"sub-*/{ses}/anat/{name}"))
    if len(hits) > 1:
        raise RuntimeError(f"{len(hits)} raw files match one key ({how})")
    return (hits[0], how) if hits else (None, f"not found ({how})")


def source_raw(key: str, floor_src: dict[str, str], bare_src: dict[str, str], raw_root: Path) -> tuple[Path | None, str]:
    ses = re.match(r"(ses-\d+)", key)
    if not ses:
        return None, "key not parsed"
    ses = ses.group(1)
    if re.fullmatch(r"ses-\d+(_acq-\w+?)?_run-\d+", key):  # a BIDS entity string: the raw run itself
        return _one(raw_root, ses, f"sub-*_{key}_T1w.nii*", "raw NIfTI of this run")
    if key == ses:  # bare session key: segextra cases.tsv names the input file
        if key in bare_src:
            return _one(raw_root, ses, bare_src[key], "raw run named in segextra cases.tsv")
        runs = sorted(raw_root.glob(f"sub-*/{ses}/anat/sub-*_{ses}_*T1w.nii*"))
        zooms = {tuple(round(float(z), 3) for z in nib.load(str(r)).header.get_zooms()[:3]) for r in runs}
        if runs and len(zooms) == 1:  # run unknown, but every T1w run of the session has the same geometry
            return runs[0], f"run unknown; all {len(runs)} T1w runs of the session share this geometry"
        return None, "bare key, run unknown and session runs differ in geometry"
    m = re.match(r"(ses-\d+)_(orig|r\d)", key)
    if not m:
        return None, "key not parsed"
    src = floor_src.get(f"{m.group(1)}_{m.group(2)}.nii.gz")
    if src is not None:
        return _one(raw_root, ses, src, "raw NIfTI the floor copy was made from (floor manifest)")
    if m.group(2) == "orig":  # fig2_segmenters run_config: "FS7.4 on original run-1"
        return _one(raw_root, ses, f"sub-*_{ses}_run-1_T1w.nii*", "run-1 per fig2_segmenters run_config")
    return None, "copy not in floor manifest"


def main(unified: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    t = pd.read_csv(unified / "scan_features_table_v3/scan_features_table.tsv", sep="\t", low_memory=False,
                    usecols=["dataset", "scan_key"])
    keys = sorted(t.loc[t.dataset == "SIMON", "scan_key"].unique())
    floor_src = {a: b for a, b, *_ in json.loads(FLOOR_MANIFEST.read_text())}
    cases = pd.read_csv(SEGEXTRA_CASES, sep=r"\s+", header=None, names=["case", "path"])
    bare_src = {c: Path(p).name for c, p in zip(cases.case, cases.path) if re.fullmatch(r"ses-\d+", c)}
    rows = []
    for k in keys:
        p, how = source_raw(k, floor_src, bare_src, RAW["SIMON"])
        g = geometry(p) if p is not None else {}
        rows.append({"scan_key": k, "geometry_source": how, "raw_file": p.name if p else "", **g})
    f = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(out, sep="\t", index=False, float_format="%.4f")
    print(f"SIMON keys {len(f)}; geometry filled {f.voxel_vol_mm3.notna().sum() if 'voxel_vol_mm3' in f else 0}")
    print(f.geometry_source.value_counts().to_string())
    if "voxel_vol_mm3" in f:
        vs = f.dropna(subset=["vox_x_mm"]).apply(
            lambda r: "x".join(f"{v:.2f}" for v in sorted((r.vox_x_mm, r.vox_y_mm, r.vox_z_mm))), axis=1)
        print("voxel sizes (sorted mm):"); print(vs.value_counts().to_string())
        print(f"anisotropy range {f.anisotropy.min():.2f}-{f.anisotropy.max():.2f}; "
              f"voxel_vol_mm3 range {f.voxel_vol_mm3.min():.3f}-{f.voxel_vol_mm3.max():.3f}")
        # Left missing on purpose (never imputed); reported so the count is visible.
        print(f"keys without geometry: {f.voxel_vol_mm3.isna().sum()}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
