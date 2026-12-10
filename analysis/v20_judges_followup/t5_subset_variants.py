"""Task 5 (v20 judges follow-up): subset variants for Kate's decision (computed both ways, no judgement).

All from saved tables with the code paths of budget_sources_v2.py (pooled_within, sd_of_means, protocol_split):
- SIMON SD of scanner-model means: skull-ok set (bone_affine_v1/scans_merged.tsv, ok and not unstable; Table 2)
  vs all SIMON scans (placebo_exposures_v1/scans.tsv). Models with >= 2 scans enter the SD.
- SIMON same-session repeat: pooled within-session SD over sessions with >= 2 scans, skull-ok set (paper 1.45%)
  vs all sessions in scans.tsv.
- MyConnectome (20 Skyra sessions, hippocampus > 0): SD over all 20 (Table 2, 1.11%); within-voxel-size part as
  budget_sources_v2.protocol_split (sum of squares within groups / (n - 1), 0.95%); the same with df n - k; and the
  SD over the 14 sessions of the most common voxel size only (one protocol in the strict sense).

    python -I t5_subset_variants.py --analysis DIR --skull-ok TSV --scans TSV --out DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("analysis", "skull-ok", "scans", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.analysis))
    from budget_sources_v2 import pooled_within, sd_of_means, protocol_split  # noqa: E402
    out = a.out / "t5_subset_variants.tsv"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")

    sk = pd.read_csv(a.skull_ok, sep="\t")
    sk = sk[sk["ok"].astype(bool) & ~sk["unstable"].astype(bool)]
    sc = pd.read_csv(a.scans, sep="\t")
    s = sc[sc["dataset"] == "SIMON"]
    myc = sc[(sc["dataset"] == "MyConnectome") & (sc["scanner"] == "Skyra") & (sc["hippocampus"] > 0)]
    vox = myc["voxel_mm"].round(2)
    top = vox.value_counts().idxmax()
    rows = []

    def add(item, variant, st, v, n_units, unit, n_scans, src):
        rows.append(dict(item=item, variant=variant, structure=st, sd_pct=v, n_units=n_units, unit=unit,
                         n_scans=n_scans, source=src))

    for st in STRUCTS:
        v, n = sd_of_means(sk, "scanner", f"{st}_ml")
        add("SIMON scanner SD", "skull-ok set (Table 2)", st, v, n, "models with >=2 scans", len(sk), str(a.skull_ok))
        ss = s[s[st] > 0]
        v, n = sd_of_means(ss, "scanner", st)
        add("SIMON scanner SD", "all SIMON scans", st, v, n, "models with >=2 scans", len(ss), str(a.scans))
        v, n = pooled_within(sk, "session", f"{st}_ml")
        nsc = int(sk.groupby("session").size().loc[lambda x: x >= 2].sum())
        add("SIMON same-session repeat", "skull-ok sessions (paper 1.45)", st, v, n, "sessions with >=2 scans", nsc,
            str(a.skull_ok))
        v, n = pooled_within(ss, "session", st)
        nsc = int(ss.groupby("session").size().loc[lambda x: x >= 2].sum())
        add("SIMON same-session repeat", "all same-session pairs", st, v, n, "sessions with >=2 scans", nsc,
            str(a.scans))
        y = 100.0 * np.log(myc[st].to_numpy(float))
        add("MyConnectome repeat", "all 20 sessions, all voxel sizes (Table 2)", st, float(np.std(y, ddof=1)), 20,
            "sessions", 20, str(a.scans))
        w, b = protocol_split(y, vox.to_numpy())
        add("MyConnectome repeat", "within-voxel-size part, SS/(n-1) (sources_long 0.95)", st, w, 20, "sessions",
            20, str(a.scans))
        k = vox.nunique()
        add("MyConnectome repeat", f"pooled within voxel size, SS/(n-k), k={k}", st, w * np.sqrt(19 / (20 - k)), 20,
            "sessions", 20, str(a.scans))
        yt = y[(vox == top).to_numpy()]
        add("MyConnectome repeat", f"one voxel size only ({top} mm)", st, float(np.std(yt, ddof=1)), len(yt),
            "sessions", len(yt), str(a.scans))
    r = pd.DataFrame(rows)
    r.to_csv(out, sep="\t", index=False, float_format="%.4f")
    print(r[r.structure == "hippocampus"].drop(columns=["source"]).round(3).to_string(index=False))
    print("MyConnectome voxel sizes:", vox.value_counts().to_dict())


if __name__ == "__main__":
    main()
