"""Leave-pair-out residual r (sensitivity for rq4_tool_corr_v1.py): per pair, the per-scanner mean is taken over
the OTHER 7 tools. Writes into the existing output folder of rq4_tool_corr_v1.py; the input options must equal the
ones recorded in its config.json (checked). Paths are CLI arguments.

    python -I lpo.py --out DIR_OF_rq4_tool_corr_v1 --v29-dir DATA/rq4_regions_v29_20261212 --srpbs-sites 9|10
        [--srpbs-uto-dir DATA/rq4_srpbs_synthseg_uto_vm_v26_20261212] [--extra-sync srpbs=DIR ...]
        --onh-scanners common6|all8
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq4_tool_corr_v1 as t  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True, help="existing output folder of rq4_tool_corr_v1.py")
ap.add_argument("--v29-dir", type=Path, required=True)
ap.add_argument("--srpbs-sites", type=int, choices=[9, 10], required=True)
ap.add_argument("--srpbs-uto-dir", type=Path, help="needed for --srpbs-sites 10")
ap.add_argument("--extra-sync", action="append", default=[], help="KEY=DIR, repeatable")
ap.add_argument("--onh-scanners", choices=["common6", "all8"], required=True)
a = ap.parse_args()
out = a.out
if not (out / "pair_r_pooled.csv").exists():
    raise SystemExit(f"{out} is not an rq4_tool_corr_v1 output folder")
extra = t.parse_extra(a.extra_sync)
cfg = json.loads((out / "config.json").read_text())
mine = {"srpbs_sites": a.srpbs_sites, "onh_scanners": a.onh_scanners, "srpbs_uto_dir": str(a.srpbs_uto_dir),
        "extra_sync": {k: [str(x) for x in v] for k, v in extra.items()}, "v29_dir": str(a.v29_dir)}
diff = {k: (cfg.get(k), v) for k, v in mine.items() if cfg.get(k) != v}
if diff:
    raise SystemExit(f"{out}: options differ from its config.json: {diff}")
if (out / "pair_r_pooled_leave_pair_out.csv").exists():
    raise SystemExit(f"{out}: leave-pair-out tables exist already")
stats = t.r32.stats_by_tool(extra)
vec = t.all_vectors(stats, a.v29_dir, a.srpbs_sites, a.srpbs_uto_dir)
rows = []
for ds, per in vec.items():
    for k, m in per.items():
        dev = t.corr_dev(ds, m, a.onh_scanners)
        for i, ta in enumerate(t.TOOLS):
            for tb in t.TOOLS[i + 1:]:
                others = [x for x in t.TOOLS if x not in (ta, tb)]
                sm = dev[others].mean(axis=1)   # scanner mean over the OTHER 7 tools
                r, n = t.pair_r(dev[ta] - sm, dev[tb] - sm)
                rows.append({"dataset": t.DSN[ds], "structure": k, "tool_a": ta, "tool_b": tb, "n_common": n,
                             "r_resid_lpo": r})
rr = pd.DataFrame(rows)
rr.to_csv(out / "pair_r_by_cell_leave_pair_out.csv", index=False, float_format="%.4f")
p = rr.groupby(["tool_a", "tool_b"]).r_resid_lpo.agg(median="median", gt05=lambda s: int((s > .5).sum())).reset_index()
p.to_csv(out / "pair_r_pooled_leave_pair_out.csv", index=False, float_format="%.3f")
print(p.sort_values("median", ascending=False).to_string(index=False))
