"""Cost table for re-running the RQ4 segmenters on SRPBS or ON-Harmony (no VM is created; arithmetic only).

Usage: python -I analysis/v23_rq4/rq4_rerun_costing.py --out <folder> --vcpus <usable vCPU> --usd-core-h <spot core price>
           --usd-gib-h <spot RAM price> --gib-per-vcpu <machine RAM per vCPU> --usd-disk-h <disk price per hour>
           --hours-left <compute hours before results are needed>

Per-scan costs (core-hours) are measured, with their source:
- FS 7.4 cross: median 7.2 h at -threads 1 (segprod recon-all logs, 20 SIMON scans, 6.68-7.81 h).
- FS 7.4 long: base 5.69 h at -openmp 2 (20 timepoints) = 11.4 core-h per person (upper bound for fewer
  timepoints) + 3.8 h per timepoint at -threads 1 (20 logs, 3.72-3.90 h). Needs cross first.
- FS 8: median 4.03 h at -threads 1 (6 segprod logs, 2.47-4.45 h); peak memory near 20 GB (synthmorph VmPeak).
- SAMSEG cross: 559 and 617 s wall (segsmoke logs); thread count not logged, counted as 4 vCPU = 0.65 core-h.
- SynthSeg 245 s, TigerBX 65 s, brainchop mindmap 59 s, mindsnap 43 s: median wall per scan on this 8-core laptop
  (segextra full run, 51 scans each), counted as 4 vCPU on GCP = 0.46 core-h for the four.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CORE_H = {"fs74_cross": 7.2, "fs74_long_tp": 3.8, "fs74_long_base_per_person": 11.4, "fs8": 4.03,
          "samseg": 4 * 588 / 3600, "fast4": 4 * (245 + 65 + 59 + 43) / 3600}
# local wall minutes per scan: fast tools 2.5 min/scan/tool (TTA smoke, relayed); SAMSEG not run locally (2x GCP, hypothesis)
LOCAL_MIN = {"fast4": 4 * 2.5, "samseg": 2 * 588 / 60}

OPTIONS = [  # name, dataset, scans, people, tools
    ("SRPBS: all missing (FS 7.4 cross+long, SAMSEG, fast 4)", "SRPBS", 86, 9, ["fs74_cross", "fs74_long", "samseg", "fast4"]),
    ("SRPBS: no FS 7.4 long", "SRPBS", 86, 9, ["fs74_cross", "samseg", "fast4"]),
    ("SRPBS: SAMSEG + fast 4", "SRPBS", 86, 9, ["samseg", "fast4"]),
    ("SRPBS: fast 4 only", "SRPBS", 86, 9, ["fast4"]),
    ("ON-Harmony: all 165, all 8 segmenters", "ON-Harmony", 165, 20, ["fs74_cross", "fs74_long", "fs8", "samseg", "fast4"]),
    ("ON-Harmony: 120 person-scanner cells, no FS 7.4 long", "ON-Harmony", 120, 20, ["fs74_cross", "fs8", "samseg", "fast4"]),
    ("ON-Harmony: 10 people x 6 scanners, no FS 7.4 long", "ON-Harmony", 60, 10, ["fs74_cross", "fs8", "samseg", "fast4"]),
    ("ON-Harmony: 10 people x 6 scanners, FS 7.4 cross + SAMSEG + fast 4", "ON-Harmony", 60, 10, ["fs74_cross", "samseg", "fast4"]),
    ("ON-Harmony: all 165, SAMSEG + fast 4", "ON-Harmony", 165, 20, ["samseg", "fast4"]),
    ("ON-Harmony: all 165, fast 4 only", "ON-Harmony", 165, 20, ["fast4"]),
]


def core_hours(scans: int, people: int, tools: list[str]) -> float:
    h = 0.0
    for t in tools:
        if t == "fs74_long":
            h += people * CORE_H["fs74_long_base_per_person"] + scans * CORE_H["fs74_long_tp"]
        else:
            h += scans * CORE_H[t]
    return h


def critical_path_h(tools: list[str]) -> float:
    """Longest chain for one scan: FS 7.4 cross -> base (counted 5.7 h) -> long."""
    if "fs74_long" in tools:
        return 7.2 + 5.7 + 3.8
    if "fs74_cross" in tools:
        return 7.2
    if "fs8" in tools:
        return 4.03
    return 0.2


def table(vcpus: int, usd_core_h: float, usd_gib_h: float, gib_per_vcpu: float, usd_disk_h: float,
          hours_left: float) -> pd.DataFrame:
    rate = vcpus * (usd_core_h + gib_per_vcpu * usd_gib_h) + usd_disk_h
    rows = []
    for name, ds, scans, people, tools in OPTIONS:
        ch = core_hours(scans, people, tools)
        wall = max(ch / vcpus, critical_path_h(tools)) + 1.0  # +1 h setup and packing
        local = None if any(t.startswith(("fs74", "fs8")) for t in tools) else \
            scans * sum(LOCAL_MIN[t] for t in tools) / 60
        rows.append({"option": name, "dataset": ds, "scans": scans, "core_h": round(ch), "gcp_wall_h": round(wall, 1),
                     "gcp_usd": round(wall * rate, 2), "cap_usd": round(max(3 * wall * rate, 3), 0),
                     "gcp_fits": wall <= hours_left, "local_wall_h": None if local is None else round(local, 1),
                     "local_fits": None if local is None else local <= hours_left})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    for a in ["vcpus", "usd-core-h", "usd-gib-h", "gib-per-vcpu", "usd-disk-h", "hours-left"]:
        ap.add_argument(f"--{a}", required=True, type=float)
    a = ap.parse_args(argv)
    t = table(int(a.vcpus), a.usd_core_h, a.usd_gib_h, a.gib_per_vcpu, a.usd_disk_h, a.hours_left)
    t.to_csv(a.out / "rerun_cost_table.tsv", sep="\t", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
