"""Precision needed for two clinical questions, from our own data.

Q1 (within person, over time): is this person's hippocampus shrinking faster than normal ageing?
Q2 (one scan, vs population): is this person's hippocampus small for their age, sex and head size?

Inputs (aggregates printed only, no participant IDs):
  MR-ART still scans (148 healthy adults, one Siemens 3T, FastSurfer 2.5.3): between-person spread
  SIMON (one person, many scanners): scanner offsets in hippocampal volume
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MRART = Path(sys.argv[1])  # .../mr-art-ds004173/1.0.2
SIMON_TSV = Path(sys.argv[2])

# --- Q2: between-person spread on one scanner (MR-ART) ---
part = pd.read_csv(MRART / "raw" / "participants.tsv", sep="	")
rows = []
for d in (MRART / "derived" / "fastsurfer-2.5.3-segonly-gpu-t4-v1" / "out").glob("*_acq-standard"):
    txt = (d / "stats" / "aseg+DKT.VINN.stats").read_text()
    m = re.search(r"# Measure Mask, MaskVol, Mask Volume, ([\d.]+)", txt)
    vol = {}
    for line in txt.splitlines():
        f = line.split()
        if not line.startswith("#") and len(f) > 4 and f[4] in ("Left-Hippocampus", "Right-Hippocampus"):
            vol[f[4]] = float(f[3])
    rows.append(dict(sub=d.name.split("_")[0], mask=float(m.group(1)),
                     hL=vol["Left-Hippocampus"], hR=vol["Right-Hippocampus"]))
lr = pd.DataFrame(rows)
t = lr.merge(part, left_on="sub", right_on="participant_id").dropna(subset=["mask", "age", "sex"])
t["hip"] = np.log(t.hL + t.hR)
X_age = np.c_[np.ones(len(t)), t.age, t.age ** 2, (t.sex.astype(str).str.upper().str[0] == "M").astype(float)]
X_full = np.c_[X_age, np.log(t["mask"])]


def resid_sd(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return 100 * np.sqrt((r ** 2).sum() / (len(y) - X.shape[1])), b


sd_raw = 100 * t.hip.std(ddof=1)
sd_age, _ = resid_sd(X_age, t.hip.to_numpy())
sd_pop, b = resid_sd(X_full, t.hip.to_numpy())
print(f"MR-ART n={len(t)}, age {t.age.min():.0f}-{t.age.max():.0f}")
print(f"between-person SD of hippocampal volume: raw {sd_raw:.1f}%, after age+age2+sex {sd_age:.1f}%, "
      f"after age+age2+sex+head size (mask) {sd_pop:.1f}%")
print(f"age slope at mean age: {100*(b[1]+2*b[2]*t.age.mean()):.2f} %/yr (cross-sectional, one scanner)")

# --- scanner offsets for one person (SIMON) ---
s = pd.read_csv(SIMON_TSV, sep="\t")
s = s[s.ok]
off = s.groupby("scanner").hippocampus_pct.agg(["mean", "count"])
off = off[off["count"] >= 2]
spread = off["mean"].max() - off["mean"].min()
sd_off = off["mean"].std(ddof=1)
print(f"SIMON scanners with >=2 reliable scans: {len(off)}; scanner-mean hippocampus offsets: "
      f"SD {sd_off:.1f}%, max-min {spread:.1f}%")
print(f"  as z-shift vs population SD {sd_pop:.1f}%: SD {sd_off/sd_pop:.2f} z, max-min {spread/sd_pop:.2f} z")

# --- Q1 vs Q2 detection, AD excess hippocampal atrophy 3.33 %/yr (Barnes 2009 meta-analysis) ---
excess = 3.33
for name, sd_meas in [("cross-scanner SIMON", 3.0), ("same-session repeat SIMON", 1.4)]:
    mdc = 2.77 * sd_meas
    det80 = (1.96 + 0.84) * np.sqrt(2) * sd_meas  # change detected with 80% probability, 5% false alarm
    print(f"Q1 {name}: SD {sd_meas}%, MDC95 {mdc:.1f}% -> {mdc/excess:.1f} yr of excess atrophy; "
          f"80%-detection change {det80:.1f}% -> {det80/excess:.1f} yr")
# Q2: person starting at the population median, one-sided 5th centile threshold (z=-1.645)
for z0 in (0.0, 1.0):
    need = (1.645 + z0) * sd_pop
    print(f"Q2 start z={z0:+.0f}: needs {need:.1f}% loss to fall below 5th centile -> "
          f"{need/excess:.1f} yr of excess atrophy (no scanner bias)")
