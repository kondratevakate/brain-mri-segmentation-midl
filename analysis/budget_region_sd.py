"""Per-region volume spread for the brain panel of the budget main figure (exploratory, no new segmentation).

For every scan already segmented by FastSurfer, the volume of each label in aparc.DKTatlas+aseg is counted
from the label map (voxel count x voxel volume). Per dataset and region the error is the pooled
within-person SD of 100 * ln(volume): sqrt(sum_i (n_i - 1) s_i^2 / sum_i (n_i - 1)) over people i. It
mixes every source the dataset contains (repeats and scanners), so it is a dataset total, not one source.
The brain panel shows the median over datasets; n datasets per region is written out.

Scan sets match Table tab:budget: ON-Harmony all 165 sessions; SRPBS without the duplicated site ATT;
SIMON all 85 scans in placebo_exposures scans.tsv; MyConnectome the 20 Skyra sessions with a non-empty
segmentation (ses-001 has hippocampus 0 and is dropped). MR-ART is not used (its measure is a change from
the still scan, not an SD). The Traveling Human Phantom is held out and never read.

Anchor check: the label-count hippocampus volumes must match the hippocampus column of the input tables
(max relative difference given by --anchor-tol); otherwise the script stops.

    python -I budget_region_sd.py --onharmony TSV --srpbs TSV --scans TSV --simon-files DIR
        --myc-out DIR --stats-names STATS_FILE --out DIR --workers INT --anchor-tol FLOAT
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

GE_MR750 = "NOT3GEM"
SRPBS_DUPLICATE_SITE = "ATT"
HELD_OUT = "traveling-human-phantom"
HIP = (17, 53)


def label_names(stats_file: Path) -> dict[int, str]:
    names = {}
    for line in stats_file.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        names[int(f[1])] = f[4]
    return names


def count(path: str) -> dict[int, float]:
    if HELD_OUT in path.lower():
        raise SystemExit(f"held-out dataset must not be read: {path}")
    img = nib.load(path)
    lab = np.asarray(img.dataobj).astype(np.int64).ravel()
    vox = float(np.prod(img.header.get_zooms()[:3])) / 1000.0  # ml
    ids, n = np.unique(lab, return_counts=True)
    return {int(i): float(c) * vox for i, c in zip(ids, n) if i != 0}


def simon_label_path(files: Path, key: str) -> Path:
    """SIMON label maps are named <key>_T1w_aparcDKT+aseg.mgz for keys with _run-N and
    <key>_aparcDKT+aseg.mgz for keys without (e.g. ses-022). Exactly one must exist."""
    hits = [p for p in (files / f"{key}_T1w_aparcDKT+aseg.mgz", files / f"{key}_aparcDKT+aseg.mgz") if p.exists()]
    if len(hits) != 1:
        raise SystemExit(f"SIMON {key}: {len(hits)} label maps found in {files}")
    return hits[0]


def scan_list(a) -> pd.DataFrame:
    rows = []
    oh = pd.read_csv(a.onharmony, sep="\t")
    for r in oh.itertuples():
        rows.append(("ON-Harmony", r.person, r.group, r.lab, r.hippocampus_ml))
    sr = pd.read_csv(a.srpbs, sep="\t")
    sr = sr[sr["group"] != SRPBS_DUPLICATE_SITE]
    for r in sr.itertuples():
        rows.append(("SRPBS", r.person, r.group, r.lab, r.hippocampus_ml))
    sc = pd.read_csv(a.scans, sep="\t")
    for r in sc[sc["dataset"] == "SIMON"].itertuples():
        rows.append(("SIMON", "simon", r.scanner, str(simon_label_path(a.simon_files, r.key)), r.hippocampus))
    myc = sc[(sc["dataset"] == "MyConnectome") & (sc["scanner"] == "Skyra") & (sc["hippocampus"] > 0)]
    for r in myc.itertuples():
        rows.append(("MyConnectome", "myc", "Skyra",
                     str(a.myc_out / f"sub-01_{r.session}" / "mri" / "aparc.DKTatlas+aseg.deep.mgz"), r.hippocampus))
    d = pd.DataFrame(rows, columns=["dataset", "person", "group", "lab", "hip_table"])
    n = d.groupby("dataset").size().to_dict()
    expect = {"ON-Harmony": 165, "SIMON": 85, "MyConnectome": 20}
    for k, v in expect.items():
        if n.get(k) != v:
            raise SystemExit(f"{k}: {n.get(k)} scans, expected {v}")
    return d


def pooled_sd(df: pd.DataFrame, col: str) -> float:
    y = 100.0 * np.log(df[col].to_numpy(float))
    num = den = 0.0
    for _, g in df.assign(_y=y).groupby("person"):
        if len(g) >= 2:
            num += (len(g) - 1) * g["_y"].var(ddof=1)
            den += len(g) - 1
    return float(np.sqrt(num / den)) if den else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("onharmony", "srpbs", "scans", "simon-files", "myc-out", "stats-names", "out"):
        p.add_argument(f"--{k}", required=True, type=Path)
    p.add_argument("--workers", required=True, type=int)
    p.add_argument("--anchor-tol", required=True, type=float)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    names = label_names(a.stats_names)
    d = scan_list(a)
    print(d.groupby("dataset").size().to_string(), flush=True)
    t0 = time.time()
    vols = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, v in enumerate(ex.map(count, d["lab"], chunksize=4)):
            vols.append(v)
            if (i + 1) % 25 == 0 or i + 1 == len(d):
                el = time.time() - t0
                print(f"{i + 1}/{len(d)} scans, {el:.0f}s, ETA {el / (i + 1) * (len(d) - i - 1):.0f}s", flush=True)
    V = pd.DataFrame(vols).fillna(0.0)
    keep = [c for c in V.columns if c in names]
    V = V[keep].rename(columns=names)
    long = pd.concat([d.reset_index(drop=True), V], axis=1)
    long.to_csv(a.out / "region_volumes_long.tsv", sep="\t", index=False, float_format="%.4f")
    # anchor: label-count hippocampus vs the table column
    hip = long["Left-Hippocampus"] + long["Right-Hippocampus"]
    rel = (hip / long["hip_table"] - 1).abs()
    anchor = long.assign(hip_count=hip, rel_diff=rel).groupby("dataset")["rel_diff"].max()
    print("anchor max |rel diff| hippocampus:\n" + anchor.to_string(), flush=True)
    if (anchor > a.anchor_tol).any():
        raise SystemExit(f"anchor failed (tol {a.anchor_tol})")
    rows = []
    for ds, g in long.groupby("dataset"):
        for reg in V.columns:
            if (g[reg] <= 0).any():
                rows.append((ds, reg, np.nan, int((g[reg] <= 0).sum())))
                continue
            rows.append((ds, reg, pooled_sd(g, reg), 0))
    sd = pd.DataFrame(rows, columns=["dataset", "region", "sd_pct", "n_zero_scans"])
    sd.to_csv(a.out / "region_sd_by_dataset.tsv", sep="\t", index=False, float_format="%.4f")
    wide = sd.pivot(index="region", columns="dataset", values="sd_pct")
    summ = pd.DataFrame({"median_sd_pct": wide.median(axis=1, skipna=True),
                         "n_datasets": wide.notna().sum(axis=1)})
    summ = summ.join(wide).sort_values("median_sd_pct", ascending=False)
    summ.to_csv(a.out / "region_sd_median.tsv", sep="\t", float_format="%.3f")
    (a.out / "run_config_region_sd.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(summ.to_string(), flush=True)


if __name__ == "__main__":
    main()
