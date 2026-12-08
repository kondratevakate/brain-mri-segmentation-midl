"""Volume table (ml) per extra segmenter over the SIMON cases in segextra-simon-v1-20261204.

usage: python -I volumes.py <segextra root> <model> [<model> ...]
Writes <root>/<model>_volumes.csv, one row per case with a DONE marker; cases without one are listed in a
`missing` line on stdout and get no row (missing is never zero).
Volumes are voxel counts x voxel volume in the segmentation's own grid. Columns:
  case, set (floor|long), session, rotation (r0/r1/r3/r5 for floor copies, empty for longitudinal sessions),
  one column per label "<id>_<name>" (names from the tool's own documentation or label file),
  total_labelled_ml (all labels > 0), and the whole-brain / TIV quantity each tool defines itself:
  tigerbx tiv_ml = all TSEG labels (tigerbx doc/seglabel.md); SynthSeg columns as written by SynthSeg --vol
  (its "total intracranial"); TotalSegmentator brain_ml = class 50 "brain" (README class map total_mr);
  HD-BET brain_mask_ml = the mask. No other derived quantity is computed here.
"""
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

root = Path(sys.argv[1])
DEEP_ATROPOS = {1: "CSF", 2: "gray_matter", 3: "white_matter", 4: "deep_gray_matter", 5: "brain_stem", 6: "cerebellum"}
TIGER_TSEG = {2: "L_cerebral_WM", 3: "L_cerebral_cortex", 4: "L_lateral_ventricle", 5: "L_inf_lat_vent",
              7: "L_cerebellum_WM", 8: "L_cerebellum_cortex", 10: "L_thalamus", 11: "L_caudate", 12: "L_putamen",
              13: "L_pallidum", 17: "L_hippocampus", 18: "L_amygdala", 26: "L_accumbens", 28: "L_ventralDC",
              41: "R_cerebral_WM", 42: "R_cerebral_cortex", 43: "R_lateral_ventricle", 44: "R_inf_lat_vent",
              46: "R_cerebellum_WM", 47: "R_cerebellum_cortex", 49: "R_thalamus", 50: "R_caudate", 51: "R_putamen",
              52: "R_pallidum", 53: "R_hippocampus", 54: "R_amygdala", 58: "R_accumbens", 60: "R_ventralDC",
              14: "3rd_ventricle", 15: "4th_ventricle", 16: "brain_stem", 24: "CSF"}


def brainchop_names(m):
    labels = json.loads((root / "labels" / f"brainchop_{m}_colormap.json").read_text())["labels"]
    return {i: n for i, n in enumerate(labels) if i > 0}


MODELS = {  # model -> list of (seg file glob, label-name dict or None for ids only, column prefix)
    "tigerbx": [("*_tseg.nii.gz", TIGER_TSEG, "")],
    "brainchop_mindmap": [("mindmap.nii.gz", "brainchop:mindmap", "")],
    "brainchop_mindsnap": [("mindsnap.nii.gz", "brainchop:mindsnap", "")],
    "antspynet_atropos": [("deep_atropos.nii.gz", DEEP_ATROPOS, "")],
    "antspynet_dkt": [("dkt.nii.gz", None, "")],
    "totalseg": [("total_mr.nii.gz", {50: "brain"}, "")],
    "hdbet": [("hdbet_bet.nii.gz", {1: "brain_mask"}, "")],
    "synthseg": [],  # read from SynthSeg's own --vol csv
}


def case_meta(cid):
    s, _, r = cid.partition("_")
    return {"case": cid, "set": "floor" if r else "long", "session": s, "rotation": r}


def label_volumes(path, names, prefix, only_known):
    img = nib.load(path)
    lab = np.asarray(img.dataobj).astype(np.int32)
    vox_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    out = {}
    for i, c in zip(ids.tolist(), counts.tolist()):
        if names is not None and i not in names:
            if only_known:
                continue
            raise ValueError(f"{path}: label {i} not in the label table")
        out[f"{prefix}{i}_{names[i]}" if names else f"{prefix}{i}"] = c * vox_ml
    out[f"{prefix}total_labelled_ml"] = float(counts.sum()) * vox_ml
    return out


for model in sys.argv[2:]:
    mdir = root / model
    rows, missing = [], []
    for line in (root / "cases.tsv").read_text().splitlines():
        cid = line.split()[0]
        d = mdir / cid
        if not (d / "DONE").exists():
            missing.append(cid)
            continue
        row = case_meta(cid)
        if model == "synthseg":
            with open(d / "synthseg_vol.csv") as f:
                rec = list(csv.reader(f))
            row.update({k: float(v) / 1000 for k, v in zip(rec[0][1:], rec[1][1:])})  # SynthSeg writes mm3
        for pattern, names, prefix in MODELS[model]:
            if isinstance(names, str):
                names = brainchop_names(names.split(":")[1])
            hits = sorted(d.glob(pattern))
            if len(hits) != 1:
                raise FileNotFoundError(f"{d}: {len(hits)} files match {pattern}")
            row.update(label_volumes(hits[0], names, prefix, only_known=(model == "totalseg")))
        if model == "tigerbx":
            row["tiv_ml"] = row["total_labelled_ml"]
        if model == "totalseg":
            row["brain_ml"] = row.get("50_brain", float("nan"))
        if model == "hdbet":
            row["brain_mask_ml"] = row["1_brain_mask"]
        rows.append(row)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = root / f"{model}_volumes.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{model}: {len(rows)} rows -> {out}; missing {len(missing)}: {' '.join(missing)}")
