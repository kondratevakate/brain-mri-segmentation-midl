"""Collect FastSurfer aseg+DKT volumes of a ds004332 (or any BIDS-named) run into one CSV.

Usage: python -I collect_volumes.py <out_dir with <sid>/stats/aseg+DKT.VINN.stats> <status.tsv> <out.csv>
Columns: sid, sub, acq, rec, run, condition (run-01 still, run-02 nod, run-03 shake; dataset README),
pmc (on/off from acq), status, then one column per structure in mm3 (Volume_mm3 of aseg+DKT.VINN.stats).
A scan without DONE status or without stats is written with empty volumes, never zeros.
"""
import csv
import os
import re
import sys

STRUCTS = ["Left-Hippocampus", "Right-Hippocampus", "Left-Amygdala", "Right-Amygdala",
           "Left-Thalamus", "Right-Thalamus", "Left-Caudate", "Right-Caudate",
           "Left-Putamen", "Right-Putamen", "Left-Lateral-Ventricle", "Right-Lateral-Ventricle"]
CONDITION = {"01": "still", "02": "nod", "03": "shake"}


def parse_stats(path: str) -> dict:
    vols = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 5:
                vols[parts[4]] = float(parts[3])
    return vols


def bids_fields(sid: str) -> dict:
    out = {}
    for key in ("sub", "acq", "rec", "run"):
        m = re.search(rf"(?:^|_){key}-([A-Za-z0-9]+)", sid)
        out[key] = m.group(1) if m else ""
    out["condition"] = CONDITION.get(out["run"], "")
    acq = out["acq"].lower()
    out["pmc"] = "on" if acq.endswith("pmcon") else "off" if acq.endswith("pmcoff") else ""
    return out


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    out_dir, status_path, out_csv = sys.argv[1:]
    status = {}
    with open(status_path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                status[parts[0]] = parts[1]  # last line per sid wins
    rows = []
    for sid in sorted(status):
        row = {"sid": sid, **bids_fields(sid), "status": status[sid]}
        # aseg+DKT.stats is a symlink to aseg+DKT.VINN.stats (FastSurfer 2.5.3); read the target, since symlinks
        # made in WSL or kept by tar are not readable from Windows Python.
        stats = os.path.join(out_dir, sid, "stats", "aseg+DKT.VINN.stats")
        vols = parse_stats(stats) if status[sid] == "DONE" and os.path.isfile(stats) else {}
        for s in STRUCTS:
            row[s] = vols.get(s, "")
        h = (vols.get("Left-Hippocampus"), vols.get("Right-Hippocampus"))
        row["Total-Hippocampus"] = h[0] + h[1] if None not in h else ""
        rows.append(row)
    cols = ["sid", "sub", "acq", "rec", "run", "condition", "pmc", "status", *STRUCTS, "Total-Hippocampus"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(out_csv, len(rows), "rows,", sum(r["status"] == "DONE" for r in rows), "done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
