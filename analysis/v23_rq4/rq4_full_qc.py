"""RQ4 TTA full run: per session x segmenter x structure volumes, SD/CV over t01..t05, back-mapped Dice vs t00.
usage: python -I rq4_full_qc.py <run_dir> <worktree_analysis_dir> <simon_images_dir> <out_prefix> <session> [<session> ...]
Writes <run_dir>/<out_prefix>_per_copy.tsv (one session at a time, appended by the caller via distinct files)."""
import sys
from pathlib import Path
import nibabel as nib, numpy as np, pandas as pd
from scipy import ndimage

D, AN, IMG, OUT = map(Path, sys.argv[1:5]); SESS = sys.argv[5:]
sys.path.insert(0, str(AN))
from tta_augment import resample, rotation, world_transform  # noqa: E402

CTX_SNAP = list(range(1, 69))
LAB = {  # model -> (folder, glob, {structure: labels})
 "TigerBX": ("tigerbx", "*_tseg.nii.gz", {"hippocampus": [17, 53], "amygdala": [18, 54], "thalamus": [10, 49],
             "cortex": [3, 42], "cerebral_wm": [2, 41], "lat_ventricles": [4, 43, 5, 44]}),
 "mindsnap": ("brainchop_mindsnap", "mindsnap.nii.gz", {"hippocampus": [77, 78], "amygdala": [79, 80],
             "thalamus": [69, 70], "cortex": CTX_SNAP, "cerebral_wm": [85, 86, 99, 100, 101, 102, 103],
             "lat_ventricles": [87, 89, 88, 90]}),
 "mindmap": ("brainchop_mindmap", "mindmap.nii.gz", {"hippocampus": [14], "amygdala": [15], "thalamus": [7],
             "cortex": [2], "cerebral_wm": [1], "lat_ventricles": [3, 4]}),
}
def dice(a, b):
    s = a.sum() + b.sum(); return float(2 * (a & b).sum() / s) if s else float("nan")

rows = []
for case in SESS:
    prm = pd.read_csv(D / f"inputs/{case}_params.tsv", sep="\t").set_index("copy")
    sub = next(IMG.glob(f"*_{case}_run-1_T1w.nii.gz"))
    o = nib.load(sub); od = np.asarray(o.dataobj, np.float32)
    head = od > 0.05 * np.percentile(od[od > 0], 99)
    centre = (o.affine @ np.r_[np.array(ndimage.center_of_mass(head)), 1.0])[:3]
    for m, (folder, pat, st) in LAB.items():
        ref = {}
        for c in prm.index:
            p = prm.loc[c]
            t = world_transform(rotation(p.rx, p.ry, p.rz), np.array([p.tx, p.ty, p.tz]), bool(p.flip), centre)
            f = list((D / "out" / folder / f"{case}_{c}").glob(pat)); assert len(f) == 1, (case, m, c, f)
            s = nib.load(f[0]); lab = np.asarray(s.dataobj)
            vml = abs(np.linalg.det(s.affine[:3, :3])) / 1000
            for name, ids in st.items():
                mk = np.isin(lab, ids)
                bk = resample(mk.astype(np.float32), s.affine, np.linalg.inv(t)) > 0.5
                if c == "t00": ref[name] = bk
                rows.append({"session": case, "segmenter": m, "structure": name, "copy": c, "flip": bool(p.flip),
                             "ml": mk.sum() * vml, "dice_vs_t00": dice(bk, ref[name]),
                             "labelled_ml": (lab > 0).sum() * vml, "n_labels": int(len(np.unique(lab)) - 1)})
    print(case, "done", flush=True)
out = D / f"{OUT}_{'_'.join(s[-3:] for s in SESS)}.tsv"
if out.exists(): raise SystemExit(f"refusing to overwrite {out}")
pd.DataFrame(rows).to_csv(out, sep="\t", index=False, float_format="%.5f")
print(out)
