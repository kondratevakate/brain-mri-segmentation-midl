"""Aggregate the SRPBS skull-reference v2 repair (2026-12-11). Aggregates only: no per-person or per-scan values are printed or written.

For one reference: v1 table (all fits) with the refitted fits replaced by their v2 rows (v2 already keeps the lowest
shell metric over the v1 starts and the brain-mask start). Flags: unstable = 3-seed scale range > 0.002; mismatch =
|skull cap % - brain labels %| > 5 points. Skull measure = 100 ln(scale^3). Site means over the movers plus the reference
site at 0; SD with ddof=1.

Usage (all arguments required):
  python -I srpbs_skull_repair_v2_agg.py <v1 run dir with sub-*/bone_vs_brain.tsv> <v2 repair dir> <tag> <out tsv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNSTABLE_RANGE, MISMATCH_PCT = 0.002, 5.0


def load(folder, pattern):
    return pd.concat([pd.read_csv(f, sep="\t") for f in sorted(Path(folder).glob(pattern))], ignore_index=True)


def site(key):
    return key.split("_ses-site")[1]


def flags(d):
    unstable = d["scale_range_3_seeds"] > UNSTABLE_RANGE
    mismatch = (d["skull_cap_scale_volume_pct"] - d["brain_labels_pct"]).abs() > MISMATCH_PCT
    return unstable, mismatch


def site_sd(d):
    d = d.assign(site=d["key"].map(site), m=100 * np.log(d["skull_cap_scale"] ** 3))
    means = d.groupby("site")["m"].mean()
    ref = site(d["reference"].iloc[0])
    means[ref] = 0.0
    return float(means.std(ddof=1)), len(means)


def merge(v1, v2):
    keep = v1[~v1["key"].isin(v2["key"])]
    return pd.concat([keep, v2[v1.columns.intersection(v2.columns)]], ignore_index=True)


def summarize(v1, v2):
    after = merge(v1, v2)
    u0, m0 = flags(v1)
    u1, m1 = flags(after)
    rows = {"n_fits": len(v1), "n_refitted": len(v2)}
    for name, u, m in (("before", u0, m0), ("after", u1, m1)):
        rows.update({f"{name}_unstable": int(u.sum()), f"{name}_mismatch": int(m.sum()), f"{name}_either": int((u | m).sum())})
    before_keys = set(v1.loc[u0 | m0, "key"])
    after_keys = set(after.loc[u1 | m1, "key"])
    rows["repaired"] = len(before_keys - after_keys)  # flagged before, clean after (matched by key)
    rows["newly_flagged"] = len(after_keys - before_keys)
    rows["before_site_sd"], rows["n_sites"] = site_sd(v1)
    rows["after_site_sd"], _ = site_sd(after)
    left = after[u1 | m1]
    rows["remaining_by_site"] = ";".join(f"{k}:{v}" for k, v in left["key"].map(site).value_counts().sort_index().items())
    return rows


def main(argv):
    v1_dir, v2_dir, tag, out = argv
    v1 = load(v1_dir, "sub-*/bone_vs_brain.tsv")
    v2 = load(v2_dir, f"ref{tag}_sub-*/bone_vs_brain.tsv")
    if not v2["key"].isin(v1["key"]).all():
        raise ValueError("a repaired key is not in the v1 table")
    rows = summarize(v1, v2)
    pd.DataFrame([{"reference": tag, **rows}]).to_csv(out, sep="\t", index=False, float_format="%.4f")
    print(rows)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
