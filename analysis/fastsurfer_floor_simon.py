"""Rotation floor of FastSurfer volumes on SIMON (H1): copies rotated 1/3/5 deg vs the 0 deg interpolated copy.

Usage (all arguments required): python -I fastsurfer_floor_simon.py <out_dir_with_sid_folders> <result_dir>
Each session: orig, r0 (0.3 mm shift, 0 deg), r1, r3, r5; same scan content, so any difference is method.
Cross-session spread = spread of the 10 `orig` scans (years and scanners differ, so it includes biology).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ASEG = ["Left-Thalamus", "Right-Thalamus", "Left-Caudate", "Right-Caudate", "Left-Putamen", "Right-Putamen", "Left-Pallidum",
        "Right-Pallidum", "Left-Hippocampus", "Right-Hippocampus", "Left-Amygdala", "Right-Amygdala"]
VENT = ["Left-Lateral-Ventricle", "Right-Lateral-Ventricle"]


def read(p):
    rows = [l.split() for l in p.read_text().splitlines() if l and not l.startswith("#")]
    return {r[4]: float(r[3]) for r in rows}


def main(out, res):
    res = Path(res)
    res.mkdir(parents=True, exist_ok=False)
    d = {p.parent.parent.name: read(p) for p in sorted(Path(out).glob("*/stats/aseg+DKT.VINN.stats"))}
    ses = sorted({k.rsplit("_", 1)[0] for k in d})
    rows = []
    for s in ses:
        for name in ASEG + VENT + [k for k in d[s + "_r0"] if k.startswith("ctx-")]:
            base = d[s + "_r0"][name]
            rows.append(dict(session=s, structure=name, r0=base, orig=d[s + "_orig"][name],
                             **{t: 100 * (d[f"{s}_{t}"][name] / base - 1) for t in ("r1", "r3", "r5")},
                             orig_vs_r0=100 * (d[s + "_orig"][name] / base - 1)))
    t = pd.DataFrame(rows)
    t.to_csv(res / "floor_per_scan.tsv", sep="\t", index=False, float_format="%.4f")
    g = []
    for nm, q in t.groupby("structure"):
        sd = q.r0.std(ddof=1) / q.r0.mean() * 100
        rot = np.concatenate([q[c].to_numpy() for c in ("r1", "r3", "r5")])
        g.append(dict(structure=nm, mean_mm3=q.r0.mean(), med_abs_r1=q.r1.abs().median(), med_abs_r3=q.r3.abs().median(),
                      med_abs_r5=q.r5.abs().median(), med_abs_orig_vs_r0=q.orig_vs_r0.abs().median(), max_abs=np.abs(rot).max(),
                      rot_rms=np.sqrt((rot ** 2).mean()), cross_session_cv=sd))
    g = pd.DataFrame(g)
    g["ratio_cross_to_rot_rms"] = g.cross_session_cv / g.rot_rms
    g.to_csv(res / "floor_summary.tsv", sep="\t", index=False, float_format="%.4f")
    sub = g[g.structure.isin(ASEG)]
    print(sub.round(2).to_string(index=False))
    print("VENT", g[g.structure.isin(VENT)].round(2).to_string(index=False))
    c = g[g.structure.str.startswith("ctx")]
    print("cortex n", len(c), "median rot_rms %.2f, p90 %.2f, cross cv median %.2f, ratio median %.2f" % (
        c.rot_rms.median(), c.rot_rms.quantile(.9), c.cross_session_cv.median(), c.ratio_cross_to_rot_rms.median()))
    print("subcortical ratio >=3 in %d of %d; median ratio %.2f" % ((sub.ratio_cross_to_rot_rms >= 3).sum(), len(sub), sub.ratio_cross_to_rot_rms.median()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
