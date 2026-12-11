"""usage: python -I rq4_full_agg.py <per_copy_tsv> <fig2_per_session_tsv> <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
pc, f2, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ST = ["hippocampus", "amygdala", "thalamus", "cortex", "cerebral_wm", "lat_ventricles"]
q = pd.read_csv(pc, sep="\t")
rows = []
for (s, m, st), g in q.groupby(["session", "segmenter", "structure"]):
    a = g[g["copy"] != "t00"]; c = g[g["copy"] == "t00"].iloc[0]
    sd = a.ml.std(ddof=1)
    rows.append({"session": s, "segmenter": m, "structure": st, "n_aug": len(a), "t00_ml": c.ml, "mean_aug_ml": a.ml.mean(),
                 "sd_ml": sd, "cv_pct": 100 * sd / a.ml.mean(), "mean_dice_vs_t00": a.dice_vs_t00.mean(),
                 "min_dice_vs_t00": a.dice_vs_t00.min(), "min_ml_over_t00_pct": 100 * (a.ml.min() / c.ml - 1),
                 "max_ml_over_t00_pct": 100 * (a.ml.max() / c.ml - 1)})
t = pd.DataFrame(rows); t.to_csv(out / "rq4_tta_full_sd_cv_dice.tsv", sep="\t", index=False, float_format="%.4f")
summ = t.pivot_table(index="segmenter", columns="structure", values="cv_pct", aggfunc="median")[ST]
dsum = t.pivot_table(index="segmenter", columns="structure", values="mean_dice_vs_t00", aggfunc="median")[ST]
summ.to_csv(out / "rq4_tta_full_summary_median_cv.tsv", sep="\t", float_format="%.3f")
dsum.to_csv(out / "rq4_tta_full_summary_median_dice.tsv", sep="\t", float_format="%.4f")
# side by side with Fig 2a data (same 3 segmenters, same sessions, 100*ln ml)
f = pd.read_csv(f2, sep="\t"); mp = {"tigerbx": "TigerBX", "brainchop_mindsnap": "mindsnap", "brainchop_mindmap": "mindmap"}
sess = sorted(t.session.unique())
f = f[f.method.isin(mp) & f.session.isin(sess) & f.structure.isin(ST)].copy(); f["segmenter"] = f.method.map(mp); f["l"] = 100 * np.log(f.ml)
sb = []
for st in ST:
    w = f[f.structure == st].pivot(index="session", columns="segmenter", values="l")
    assert w.shape == (len(sess), 3) and not w.isna().any().any(), (st, w.shape)
    c = w - w.mean()
    between_raw = np.sqrt((w.std(axis=1, ddof=1) ** 2).mean()); between_c = np.sqrt((c.std(axis=1, ddof=1) ** 2).mean())
    for m in w.columns:
        cv = t[(t.structure == st) & (t.segmenter == m)].cv_pct
        sb.append({"structure": st, "segmenter": m, "session_sd_pct": w[m].std(ddof=1), "tta_median_cv_pct": cv.median(),
                   "tta_rms_cv_pct": float(np.sqrt((cv ** 2).mean())), "between_segmenter_sd_raw_pct": between_raw,
                   "between_segmenter_sd_offsets_removed_pct": between_c})
sb = pd.DataFrame(sb); sb.to_csv(out / "rq4_tta_full_side_by_side.tsv", sep="\t", index=False, float_format="%.3f")
pd.set_option("display.width", 220)
print("MEDIAN CV % over sessions\n", summ.round(2)); print("MEDIAN mean-Dice\n", dsum.round(3)); print(sb.round(2).to_string(index=False))
print("worst min Dice rows\n", t.nsmallest(8, "min_dice_vs_t00")[["session", "segmenter", "structure", "min_dice_vs_t00", "min_ml_over_t00_pct", "max_ml_over_t00_pct"]].round(3).to_string(index=False))
