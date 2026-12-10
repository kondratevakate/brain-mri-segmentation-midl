"""Count unstable SRPBS skull-cap fits in saved bone_vs_brain.tsv outputs (read-only, nothing refitted).

Purpose: back the statement "13 of 20 SRPBS skull fits were unstable" (the 2026-12-03 trial with the
KUT reference scan) with a saved file, and put it next to the full runs with the ATTd1 and YC1 references.

Each run is given as LABEL=DIR. DIR holds one sub-folder per chunk (person, or a second chunk of a person
whose folder name ends in "b"), each with bone_vs_brain.tsv as written by the v1 estimator
(analysis/simon_bone_vs_brain.py) or v2 (analysis/skull_bone_vs_brain_v2.py).

Criteria (thresholds are explicit arguments, no defaults):
  unstable   : scale_range_3_seeds > unstable_range (the 3-seed flag of both estimator versions)
  mismatch   : |skull_cap_scale_volume_pct - brain_labels_pct| > mismatch_pct (the v2 QC flag, recomputed)
  consistent_wrong : mismatch and not unstable
The saved "unstable" column is cross-checked against the recomputed seed-range flag.

Output is aggregate only (SRPBS is restricted): per run and per anonymised person (P1, P2, ... in sorted
folder order), counts and ranges. No subject IDs, scan keys or reference names are written.

Usage:
  python -I srpbs_skull_stability.py --out OUT_DIR --unstable-range 0.002 --mismatch-pct 5.0 \
      smoke_KUT=<dir> full_ATTd1=<dir> full_YC1=<dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["scale_range_3_seeds", "unstable", "skull_cap_scale_volume_pct", "brain_labels_pct",
            "registration_metric", "registration_start"]


def person_of(folder_name: str) -> str:
    """Chunk folders 'sub-NN' and 'sub-NNb' belong to the same person."""
    return folder_name[:-1] if folder_name.endswith("b") else folder_name


def load_run(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("*/bone_vs_brain.tsv"))
    if not files:
        raise SystemExit(f"no */bone_vs_brain.tsv under {run_dir}")
    frames = []
    for f in files:
        d = pd.read_csv(f, sep="\t")
        missing = [c for c in REQUIRED if c not in d.columns]
        if missing:
            raise SystemExit(f"{f}: missing columns {missing}")
        d["_person"] = person_of(f.parent.name)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def flag(d: pd.DataFrame, unstable_range: float, mismatch_pct: float) -> pd.DataFrame:
    d = d.copy()
    d["unstable_recomputed"] = d["scale_range_3_seeds"].astype(float) > unstable_range
    saved = d["unstable"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if saved.isna().any():
        raise SystemExit("unreadable values in the saved 'unstable' column")
    d["unstable_saved"] = saved.astype(bool)
    diff = (d["skull_cap_scale_volume_pct"].astype(float) - d["brain_labels_pct"].astype(float)).abs()
    if diff.isna().any():
        raise SystemExit("missing skull or brain percent values")
    d["mismatch"] = diff > mismatch_pct
    d["consistent_wrong"] = d["mismatch"] & ~d["unstable_recomputed"]
    d["unstable_or_mismatch"] = d["mismatch"] | d["unstable_recomputed"]
    return d


def summarise(d: pd.DataFrame, label: str, scope: str) -> dict:
    r = d["scale_range_3_seeds"].astype(float)
    v = d["skull_cap_scale_volume_pct"].astype(float)
    m = d["registration_metric"].astype(float)
    return {
        "run": label, "scope": scope, "n_fits": len(d),
        "n_unstable": int(d["unstable_recomputed"].sum()),
        "n_unstable_saved_flag": int(d["unstable_saved"].sum()),
        "saved_flag_agrees": bool((d["unstable_saved"] == d["unstable_recomputed"]).all()),
        "n_mismatch": int(d["mismatch"].sum()),
        "n_consistent_wrong": int(d["consistent_wrong"].sum()),
        "n_unstable_or_mismatch": int(d["unstable_or_mismatch"].sum()),
        "seed_range_median": float(np.median(r)), "seed_range_max": float(r.max()),
        "skull_pct_min": float(v.min()), "skull_pct_max": float(v.max()),
        "metric_min": float(m.min()), "metric_max": float(m.max()),
        "n_starts_used": int(d["registration_start"].nunique()),
    }


def summarise_run(d: pd.DataFrame, label: str) -> list[dict]:
    rows = [summarise(d, label, "all")]
    for i, p in enumerate(sorted(d["_person"].unique()), 1):
        rows.append(summarise(d[d["_person"] == p], label, f"P{i}"))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--unstable-range", required=True, type=float)
    ap.add_argument("--mismatch-pct", required=True, type=float)
    ap.add_argument("runs", nargs="+", help="LABEL=DIR")
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.glob("summary*.tsv")):
        raise SystemExit(f"{a.out} already holds a summary; use a new folder")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.runs:
        if "=" not in spec:
            raise SystemExit(f"run must be LABEL=DIR, got {spec}")
        label, path = spec.split("=", 1)
        rows += summarise_run(flag(load_run(Path(path)), a.unstable_range, a.mismatch_pct), label)
    s = pd.DataFrame(rows)
    s.insert(2, "unstable_range", a.unstable_range)
    s.insert(3, "mismatch_pct", a.mismatch_pct)
    s.to_csv(a.out / "summary.tsv", sep="\t", index=False, float_format="%.6g")
    print(s[s["scope"] == "all"].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
