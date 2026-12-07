#!/usr/bin/env python3
"""Table 10 -- cross-sectional vs longitudinal CV%% (FreeSurfer 7.4, Reuter stream).

For the 12 subcortical structures, compute the across-timepoint coefficient of
variation (CV%% = sd / mean * 100) two ways:

  * **cross-sectional** -- each timepoint reconstructed independently
        SUBJECTS_DIR/<tp>/stats/aseg.stats
  * **longitudinal**    -- each timepoint reconstructed against the unbiased
        within-subject template (`-long <tp> kate_base`)
        SUBJECTS_DIR/<tp>.long.kate_base/stats/aseg.stats

Reuter et al. (2012): the longitudinal stream initialises each timepoint from a
common template, which removes processing-induced variance -> we expect
**longitudinal CV%% < cross-sectional CV%%** (ratio < 1). Any region where it is
NOT lower is itself a finding (template did not stabilise it).

n = 2 timepoints here (2018 GE, 2022 Siemens) -- the two cross-sectional recons
that succeeded; 2024 (3D-IR) failed Talairach and is excluded. With n=2, the
population sd reduces to |a-b|/2, so CV%% = 100*|a-b| / (a+b).

No third-party deps (stdlib only) so it runs on the compute box without a venv.

Usage
-----
    python docs/table10_longitudinal_cv.py [SUBJECTS_DIR]

SUBJECTS_DIR defaults to $SUBJECTS_DIR, else the reprocessed_2026/fs_long path.
Re-run after the longitudinal recon finishes; the long columns fill in then.
"""
from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

# aseg.stats StructName -> display label (FreeSurfer 7.x: "Thalamus", not "Thalamus-Proper")
REGIONS = [
    ("Left-Hippocampus", "L Hippocampus"),
    ("Right-Hippocampus", "R Hippocampus"),
    ("Left-Amygdala", "L Amygdala"),
    ("Right-Amygdala", "R Amygdala"),
    ("Left-Thalamus", "L Thalamus"),
    ("Right-Thalamus", "R Thalamus"),
    ("Left-Caudate", "L Caudate"),
    ("Right-Caudate", "R Caudate"),
    ("Left-Putamen", "L Putamen"),
    ("Right-Putamen", "R Putamen"),
    ("Left-Pallidum", "L Pallidum"),
    ("Right-Pallidum", "R Pallidum"),
]
TIMEPOINTS = ["2018", "2022"]   # cross recons that succeeded; base built from these
BASE = "kate_base"

def parse_aseg(path: Path) -> dict[str, float]:
    """{StructName: Volume_mm3} from a FreeSurfer aseg.stats table body.

    Columns: Index SegId NVoxels Volume_mm3 StructName normMean normStdDev ...
    """
    vols: dict[str, float] = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) >= 5:
            try:
                vols[p[4]] = float(p[3])
            except ValueError:
                continue
    return vols


def cv_pct(vals: list[float]) -> float:
    m = statistics.mean(vals)
    if m == 0:
        return float("nan")
    return 100.0 * statistics.pstdev(vals) / m


def collect(sd: Path, kind: str) -> dict[str, dict[str, float] | None]:
    """kind='cross' -> <tp>/ ; kind='long' -> <tp>.long.kate_base/"""
    out: dict[str, dict[str, float] | None] = {}
    for tp in TIMEPOINTS:
        sub = tp if kind == "cross" else f"{tp}.long.{BASE}"
        f = sd / sub / "stats" / "aseg.stats"
        out[tp] = parse_aseg(f) if f.exists() else None
    return out


def main() -> int:
    # No default location: the FreeSurfer subjects dir must be given explicitly.
    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SUBJECTS_DIR")
    if not arg:
        print("usage: table10_longitudinal_cv.py <SUBJECTS_DIR> (or set SUBJECTS_DIR)", file=sys.stderr)
        return 2
    sd = Path(arg)
    if not sd.exists():
        print(f"SUBJECTS_DIR not found: {sd}", file=sys.stderr)
        return 1

    cross = collect(sd, "cross")
    longi = collect(sd, "long")

    cross_ready = all(cross[tp] is not None for tp in TIMEPOINTS)
    long_ready = all(longi[tp] is not None for tp in TIMEPOINTS)

    print(f"# Table 10 -- cross-sectional vs longitudinal CV%  (FreeSurfer 7.4, n={len(TIMEPOINTS)} tp: {', '.join(TIMEPOINTS)})\n")
    print(f"SUBJECTS_DIR: {sd}")
    print(f"cross-sectional recons: {'READY' if cross_ready else 'MISSING (run cross stage)'}")
    print(f"longitudinal recons:    {'READY' if long_ready else 'PENDING (run -long on the second computer)'}\n")

    header = "| Region | cross CV% | long CV% | ratio (long/cross) |"
    print(header)
    print("|---|---|---|---|")

    cross_cvs, long_cvs = [], []
    for struct, label in REGIONS:
        def vols(d):
            return [d[tp][struct] / 1000.0 for tp in TIMEPOINTS] if all(d[tp] for tp in TIMEPOINTS) and all(struct in d[tp] for tp in TIMEPOINTS) else None
        cv_c = cv_pct(vols(cross)) if vols(cross) else None
        cv_l = cv_pct(vols(longi)) if vols(longi) else None
        if cv_c is not None:
            cross_cvs.append(cv_c)
        if cv_l is not None:
            long_cvs.append(cv_l)
        sc = f"{cv_c:.2f}" if cv_c is not None else "--"
        sl = f"{cv_l:.2f}" if cv_l is not None else "pending"
        sr = f"{cv_l / cv_c:.2f}x" if (cv_c not in (None, 0) and cv_l is not None) else "--"
        print(f"| {label} | {sc} | {sl} | {sr} |")

    print()
    if cross_cvs:
        print(f"Median cross-sectional CV%: {statistics.median(cross_cvs):.2f}")
    if long_cvs:
        print(f"Median longitudinal CV%:    {statistics.median(long_cvs):.2f}")
        if cross_cvs:
            print(f"=> longitudinal stream {'REDUCES' if statistics.median(long_cvs) < statistics.median(cross_cvs) else 'does NOT reduce'} median across-scan CV (expected: reduces).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
