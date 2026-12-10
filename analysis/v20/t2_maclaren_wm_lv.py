"""T2-mac (v20, exploratory, from saved files only): Maclaren white matter and lateral ventricle cells of Table 2.

Same formula as the Maclaren row of Table tab:budget (budget_sources_v2.maclaren_repeat): pooled within-person SD
of 100 ln(label-count volume) over the 40 scans of each of 3 people (budget_sources_v2.pooled_within), from
FastSurfer aseg+DKT.stats.

The label sets for white matter and lateral ventricles are not guessed: several candidate definitions are computed
on the MyConnectome stats files and matched against the MyConnectome white_matter / lateral_ventricles columns of
scans.tsv (the volumes behind the MyConnectome row of the table). Only a candidate that reproduces scans.tsv
(max deviation < 1e-4 ml) is used for Maclaren; otherwise the script stops. The four existing Maclaren cells are
recomputed as an anchor against sources_long.tsv.

    python -I t2_maclaren_wm_lv.py --maclaren-out DIR --maclaren-csv CSV --stats-myc DIR --scans TSV
        --sources TSV --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budget_sources_v2 import pooled_within, read_stats  # noqa: E402

CC = ["CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior"]
CANDIDATES = {
    "white_matter": {
        "wm_2_41": ["Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter"],
        "wm_2_41_cc": ["Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter"] + CC,
        "wm_2_41_cc_hypo": ["Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter", "WM-hypointensities"] + CC,
    },
    "lateral_ventricles": {
        "lv_4_43": ["Left-Lateral-Ventricle", "Right-Lateral-Ventricle"],
        "lv_4_5_43_44": ["Left-Lateral-Ventricle", "Right-Lateral-Ventricle", "Left-Inf-Lat-Vent", "Right-Inf-Lat-Vent"],
    },
}
OLD = {"hippocampus": ["Left-Hippocampus", "Right-Hippocampus"], "amygdala": ["Left-Amygdala", "Right-Amygdala"],
       "thalamus": ["Left-Thalamus", "Right-Thalamus"]}
TABLE_MACLAREN = {"hippocampus": 1.05, "amygdala": 1.60, "thalamus": 1.47, "cortex": 0.63}  # tab:budget v0.19


def volumes(stats: Path, labels: list[str], kind: str) -> float:
    t = read_stats(stats)
    m = t[t["name"].isin(labels)]
    if len(m) != len(labels):
        raise SystemExit(f"{stats}: found {len(m)} of {len(labels)} labels {labels}")
    return float(m[kind].sum())


def main() -> None:
    p = argparse.ArgumentParser()
    for a in ("--maclaren-out", "--maclaren-csv", "--stats-myc", "--scans", "--sources", "--out"):
        p.add_argument(a, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    # 1. definition anchor on MyConnectome
    sc = pd.read_csv(a.scans, sep="\t")
    myc = sc[(sc["dataset"] == "MyConnectome") & (sc["scanner"] == "Skyra") & (sc["hippocampus"] > 0)]
    if len(myc) != 20:
        raise SystemExit(f"MyConnectome: {len(myc)} sessions, expected 20")
    anchor_rows, chosen = [], {}
    for st, cands in CANDIDATES.items():
        for name, labels in cands.items():
            for kind in ("lab", "pv"):
                v = np.array([volumes(a.stats_myc / f"sub-01_{s}" / "stats" / "aseg+DKT.stats", labels, kind) / 1000
                              for s in myc["session"]])
                dev = float(np.abs(myc[st].to_numpy(float) - v).max())
                anchor_rows.append(dict(structure=st, candidate=name, kind=kind, labels=";".join(labels),
                                        max_abs_dev_ml=dev, match=dev < 1e-4))
                if dev < 1e-4:
                    chosen.setdefault(st, []).append((name, kind))
    anc = pd.DataFrame(anchor_rows)
    anc.to_csv(a.out / "definition_anchor_myconnectome.tsv", sep="\t", index=False, float_format="%.6f")
    print(anc.to_string(index=False))
    for st in CANDIDATES:
        # several candidates may match when the extra labels have 0 voxels (CC rows of FastSurfer's segonly
        # aseg+DKT.stats); the first (smallest) matching label set is used and all matches are written above
        if not chosen.get(st):
            raise SystemExit(f"{st}: no candidate definition reproduces scans.tsv")

    # 2. Maclaren volumes per scan
    dirs = sorted(d for d in a.maclaren_out.iterdir() if d.is_dir())
    print(f"Maclaren folders: {len(dirs)}", flush=True)
    rows = []
    for i, d in enumerate(dirs, 1):
        f = d / "stats" / "aseg+DKT.stats"
        t = read_stats(f)
        r = dict(sid=d.name, person=d.name.split("_")[0])
        for st, labels in OLD.items():
            r[st] = volumes(f, labels, "lab")
        r["cortex"] = float(t[t["name"].str.startswith("ctx-")]["lab"].sum())
        for st in CANDIDATES:
            name, kind = chosen[st][0]
            r[st] = volumes(f, CANDIDATES[st][name], kind)
        rows.append(r)
        if i % 40 == 0:
            print(f"  {i}/{len(dirs)}", flush=True)
    v = pd.DataFrame(rows)
    if v.groupby("person").size().to_dict() != {"sub-01": 40, "sub-02": 40, "sub-03": 40}:
        raise SystemExit(f"expected 3 x 40 scans, got {v.groupby('person').size().to_dict()}")
    v.to_csv(a.out / "maclaren_volumes_per_scan.tsv", sep="\t", index=False, float_format="%.3f")

    # 3. pooled within-person SD
    src = pd.read_csv(a.sources, sep="\t")
    out = []
    for st in ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]:
        sd, n = pooled_within(v, "person", st)
        per = {p: float(np.std(100 * np.log(g[st].to_numpy(float)), ddof=1)) for p, g in v.groupby("person")}
        old = src[(src["dataset"] == "Maclaren") & (src["structure"] == st) & (src["source"] == "repeat")]
        old_sd = float(old["sd_pct"].iloc[0]) if len(old) else np.nan
        out.append(dict(structure=st, pooled_within_sd_pct=sd, n_people=n, n_scans=len(v),
                        sd_sub01=per["sub-01"], sd_sub02=per["sub-02"], sd_sub03=per["sub-03"],
                        sources_long_v18=old_sd, table_v019=TABLE_MACLAREN.get(st, np.nan),
                        definition=(f"{chosen[st][0][0]} ({chosen[st][0][1]})" if st in CANDIDATES else "as v18")))
    res = pd.DataFrame(out)
    for st in TABLE_MACLAREN:
        r = res[res["structure"] == st].iloc[0]
        if abs(r["pooled_within_sd_pct"] - r["sources_long_v18"]) > 1e-3:
            raise SystemExit(f"anchor: Maclaren {st} {r['pooled_within_sd_pct']} vs sources_long {r['sources_long_v18']}")
    res.to_csv(a.out / "maclaren_repeat_six.tsv", sep="\t", index=False, float_format="%.4f")
    print(res.to_string(index=False))
    (a.out / "run_config.json").write_text(json.dumps({k: str(x) for k, x in vars(a).items()}, indent=2))


if __name__ == "__main__":
    main()
