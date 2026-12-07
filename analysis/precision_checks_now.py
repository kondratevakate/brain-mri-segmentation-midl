"""Cheap checks of the claims in PREREGISTRATION_extension.md section 4a, on data already on disk.

C1  Does dividing by a same-scan size measure remove scanner offsets (geometry cancels in a ratio)?  SIMON
C2  Are scanner errors correlated across structures?                                              SIMON
C3  Is the 6.4% between-person SD robust to the covariate model?                                  MR-ART
C4  Fraction of healthy people with >=1 of 12 structures below the 5th centile (46% if independent) MR-ART
C5  Does the motion error depend on anatomy (age, ventricle size), not only on the motion score?   MR-ART
Prints aggregates only, no participant IDs.

usage: python -I precision_checks_now.py <MR-ART 1.0.2 root> <SIMON bone_vs_brain_all.tsv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MRART = Path(sys.argv[1])
SIMON = Path(sys.argv[2])
OUT = MRART / "derived" / "fastsurfer-2.5.3-segonly-gpu-t4-v1" / "out"
STRUCT12 = ["Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala", "Accumbens-area",
            "VentralDC", "Lateral-Ventricle", "Inf-Lat-Vent", "Cerebellum-Cortex", "Cerebellum-White-Matter"]

# ---------------- SIMON ----------------
s = pd.read_csv(SIMON, sep="\t")
s = s[s.ok].copy()
lg = lambda c: np.log1p(s[c] / 100)
s["skull"] = lg("skull_cap_scale_volume_pct")
names = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
for n in names + ["brain_labels"]:
    s[n] = lg(f"{n}_pct")

print("C1  SIMON, %d reliable scans, %d scanners" % (len(s), s.scanner.nunique()))
print("    structure            SD over scans (%%): raw | /skull | /brain   scanner-mean offset SD (%%): raw | /skull | /brain")
for n in names:
    v = {"raw": s[n], "skull": s[n] - s.skull, "brain": s[n] - s.brain_labels}
    sd = {k: 100 * x.std(ddof=1) for k, x in v.items()}
    g = {k: 100 * x.groupby(s.scanner).mean()[s.groupby("scanner").size() >= 2].std(ddof=1) for k, x in v.items()}
    print(f"    {n:20s} {sd['raw']:5.2f} | {sd['skull']:5.2f} | {sd['brain']:5.2f}"
          f"            {g['raw']:5.2f} | {g['skull']:5.2f} | {g['brain']:5.2f}")
print(f"    normalizers themselves: skull SD {100*s.skull.std(ddof=1):.2f}%, brain SD {100*s.brain_labels.std(ddof=1):.2f}%,"
      f" corr(skull, brain) {np.corrcoef(s.skull, s.brain_labels)[0,1]:.2f}")

big = s.groupby("scanner").size() >= 2
off = s.groupby("scanner")[names].mean()[big]
r = off.corr().to_numpy()[np.triu_indices(len(names), 1)]
res = s[names] - s.groupby("session")[names].transform("mean") * 0  # per-scan deviations
rs = s[names].corr().to_numpy()[np.triu_indices(len(names), 1)]
print(f"\nC2  correlation of scanner-mean offsets across {len(names)} structures ({big.sum()} scanners): "
      f"median {np.median(r):.2f}, range {r.min():.2f} to {r.max():.2f}; per-scan median {np.median(rs):.2f}")
hc = off.corr().loc["hippocampus"].drop("hippocampus").round(2).to_dict()
print("    hippocampus vs others (scanner means):", hc)

# ---------------- MR-ART ----------------
def read_stats(d):
    vol = {}
    for line in (d / "stats" / "aseg+DKT.VINN.stats").read_text().splitlines():
        f = line.split()
        if line.startswith("# Measure Mask,"):
            vol["mask"] = float(line.split(",")[3])
        elif not line.startswith("#") and len(f) > 4:
            vol[f[4]] = float(f[3])
    return vol


rows = []
for d in OUT.iterdir():
    sub, acq = d.name.split("_")
    v = read_stats(d)
    row = {"sub": sub, "acq": acq.replace("acq-", ""), "mask": v["mask"]}
    for st in STRUCT12:
        row[st] = v[f"Left-{st}"] + v[f"Right-{st}"]
    rows.append(row)
a = pd.DataFrame(rows)
part = pd.read_csv(MRART / "raw" / "participants.tsv", sep="\t")
a = a.merge(part, left_on="sub", right_on="participant_id")
sc = pd.read_csv(MRART / "raw" / "derivatives" / "scores.tsv", sep="\t")
sc["sub"] = sc.bids_name.str.split("_").str[0]
sc["acq"] = sc.bids_name.str.split("_").str[1].str.replace("acq-", "")
a = a.merge(sc[["sub", "acq", "score"]], on=["sub", "acq"], how="left")
st = a[a.acq == "standard"].reset_index(drop=True)
male = (st.sex == "M").astype(float)


def resid(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ b, X.shape[1]


y = np.log(st.Hippocampus.to_numpy())
one, age, lm = np.ones(len(st)), st.age.to_numpy(), np.log(st["mask"].to_numpy())
models = {
    "age+age2+sex+mask (reported)": np.c_[one, age, age**2, male, lm],
    "age+age2+age3+sex+mask": np.c_[one, age, age**2, age**3, male, lm],
    "age2 x sex + mask": np.c_[one, age, age**2, male, male * age, male * age**2, lm],
    "ratio hippo/mask, age+age2+sex": None,
}
print(f"\nC3  MR-ART still scans n={len(st)}: between-person SD of hippocampal volume (%)")
for k, X in models.items():
    if X is None:
        r_, p = resid(np.c_[one, age, age**2, male], y - lm)
    else:
        r_, p = resid(X, y)
    sd = 100 * np.sqrt((r_**2).sum() / (len(y) - p))
    mad = 100 * 1.4826 * np.median(np.abs(r_ - np.median(r_)))
    print(f"    {k:32s} SD {sd:.2f}   robust (MAD) {mad:.2f}")

Xf = np.c_[one, age, age**2, male, lm]
Z = np.column_stack([resid(Xf, np.log(st[c].to_numpy()))[0] for c in STRUCT12])
Z = Z / Z.std(axis=0, ddof=Xf.shape[1])
lo = (Z < -1.645).any(axis=1).mean()
emp = (Z < np.percentile(Z, 5, axis=0)).any(axis=1).mean()
rz = np.corrcoef(Z.T)[np.triu_indices(12, 1)]
print(f"\nC4  12 structures, healthy n={len(st)}: any z<-1.645 in {100*lo:.0f}% (empirical 5th centile: {100*emp:.0f}%);"
      f" independence predicts {100*(1-0.95**12):.0f}%. Residual correlation between structures median {np.median(rz):.2f}")

w = a.pivot_table(index="sub", columns="acq", values=["Hippocampus", "Lateral-Ventricle", "score", "age"])
print("\nC5  motion error |HM - still| in hippocampal volume, MR-ART")
for hm in ["headmotion1", "headmotion2"]:
    e = 100 * np.abs(np.log(w["Hippocampus"][hm] / w["Hippocampus"]["standard"]))
    dfm = pd.DataFrame({"err": e, "score": w["score"][hm], "age": w["age"]["standard"],
                        "vent": np.log(w["Lateral-Ventricle"]["standard"])}).dropna()
    med = dfm.groupby("score").err.median().round(2).to_dict()
    n_s = dfm.groupby("score").size().to_dict()
    ra, pa = stats.spearmanr(dfm.err, dfm.age)
    rv, pv = stats.spearmanr(dfm.err, dfm.vent)
    # anatomy effect within motion score: rank residual of error after score
    dfm["err_r"] = dfm.err - dfm.groupby("score").err.transform("median")
    rv2, pv2 = stats.spearmanr(dfm.err_r, dfm.vent)
    print(f"    {hm}: n={len(dfm)}, median error by score {med} (n {n_s}); "
          f"Spearman err~age {ra:.2f} (p {pa:.3f}), err~ventricles {rv:.2f} (p {pv:.3f}), "
          f"err~ventricles within score {rv2:.2f} (p {pv2:.3f})")
