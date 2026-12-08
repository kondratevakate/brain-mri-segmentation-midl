"""Leave-one-scanner-out: how much of the between-scanner SD the worst single scanner carries (appendix table).

Kate's decision 2026-12-08: no scanner is excluded from the figure (the tool must cope with every scanner); the
appendix reports, per dataset and structure, the scanner whose removal lowers the scanner SD the most.

Scanner SD definitions are the ones of the main figure:
- SIMON: SD of scanner-model means of 100 ln(volume), models with >= 2 scans, skull-ok set (budget_sources_v2.py).
- ON-Harmony, SRPBS: contrast_offset_multi.py cmd_test (images shared across people and duplicate copies removed,
  y = 100 (ln V minus the person's mean ln V), SD of group means over groups with >= 2 scans).
share_pct = 100 (1 - sd_without^2 / sd_all^2): the part of the between-scanner variance that goes away without it.

    python -I budget_worst_scanner.py --simon TSV --onharmony TSV --srpbs TSV --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_bootstrap_ci import dedup_images, scanner_sd  # noqa: E402
from budget_sources_v2 import sd_of_means  # noqa: E402

STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex"]


def leave_one_out(d: pd.DataFrame, group: str, fn) -> pd.DataFrame:
    """Rows: one per left-out group with the SD without it; groups with < 2 scans never enter the SD anyway."""
    rows = []
    for g in sorted(d[group].astype(str).unique()):
        rows.append(dict(left_out=g, n_scans=int((d[group].astype(str) == g).sum()),
                         sd_without=fn(d[d[group].astype(str) != g])))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("simon", "onharmony", "srpbs", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)

    sk = pd.read_csv(a.simon, sep="\t")
    sk = sk[sk["ok"].astype(bool) & ~sk["unstable"].astype(bool)].copy()
    onh = dedup_images(pd.read_csv(a.onharmony, sep="\t"))
    srp = dedup_images(pd.read_csv(a.srpbs, sep="\t"))
    sets = [("SIMON", sk, "scanner", lambda st: (lambda d: sd_of_means(d, "scanner", f"{st}_ml")[0])),
            ("ON-Harmony", onh, "group", lambda st: (lambda d: scanner_sd(d, st))),
            ("SRPBS", srp, "group", lambda st: (lambda d: scanner_sd(d, st)))]
    full, best = [], []
    for name, d, group, make in sets:
        for st in STRUCTS:
            fn = make(st)
            sd_all = fn(d)
            loo = leave_one_out(d, group, fn).assign(dataset=name, structure=st, sd_all=sd_all)
            loo["share_pct"] = 100 * (1 - loo.sd_without ** 2 / sd_all ** 2)
            full.append(loo)
            w = loo.loc[loo.sd_without.idxmin()]
            best.append(dict(dataset=name, structure=st, n_scanners=int((d.groupby(group).size() >= 2).sum()),
                             sd_all=sd_all, worst_scanner=w.left_out, n_scans_worst=w.n_scans,
                             sd_without_worst=w.sd_without, share_pct=w.share_pct))
    pd.concat(full).to_csv(a.out / "leave_one_scanner_out_all.tsv", sep="\t", index=False, float_format="%.4f")
    b = pd.DataFrame(best)
    b.to_csv(a.out / "worst_scanner.tsv", sep="\t", index=False, float_format="%.4f")
    (a.out / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(b.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
