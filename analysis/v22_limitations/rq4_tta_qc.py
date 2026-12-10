"""RQ4 TTA, one session: hippocampus volume per copy and segmenter, back-mapped Dice vs the control copy,
whole-label volume (collapse check), per-segmenter TTA SD/CV, and a coronal overlay PNG.

Usage (all arguments required):
  python -I rq4_tta_qc.py <run_dir> <case_id> <original_t1.nii.gz>
<run_dir> holds inputs/<case>_tNN.nii.gz + <case>_params.tsv and out/<model>/<case>_tNN/ (from tta_run.sh).
Writes <run_dir>/qc_<case>_volumes.tsv, qc_<case>_summary.tsv, qc_<case>_coronal.png. Refuses to overwrite.
Labels are the ones used by analysis/tta_qc.py (mindsnap 77+78, mindmap 14, TigerBX 17+53)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tta_augment import resample, rotation, world_transform  # noqa: E402

MODELS = {  # title: (folder, file pattern, hippocampus labels, contour colour)
    "mindsnap": ("brainchop_mindsnap", "mindsnap.nii.gz", [77, 78], "#3fa0ff"),
    "mindmap": ("brainchop_mindmap", "mindmap.nii.gz", [14], "#ffb000"),
    "TigerBX": ("tigerbx", "*_tseg.nii.gz", [17, 53], "#ff4fd0"),
}


def voxel_ml(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(affine[:3, :3]))) / 1000.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def tta_summary(vols: pd.DataFrame) -> pd.DataFrame:
    """Per model: mean, SD (ddof 1) and CV% of hippocampus volume over the augmented copies (t01..),
    and the control t00 volume. The control is excluded from the SD (it is the reference copy)."""
    rows = []
    for m, g in vols.groupby("model"):
        aug = g[g["copy"] != "t00"]["hippo_ml"].to_numpy()
        if len(aug) < 2:
            raise ValueError(f"{m}: need >= 2 augmented copies, got {len(aug)}")
        mean, sd = aug.mean(), aug.std(ddof=1)
        rows.append({"model": m, "n_aug": len(aug), "t00_ml": float(g[g["copy"] == "t00"]["hippo_ml"].iloc[0]),
                     "mean_ml": mean, "sd_ml": sd, "cv_pct": 100 * sd / mean,
                     "min_dice_vs_t00": g["dice_vs_t00"].min()})
    return pd.DataFrame(rows)


def main(run_dir: str, case: str, original: str) -> None:
    D = Path(run_dir)
    outs = [D / f"qc_{case}_{s}" for s in ("volumes.tsv", "summary.tsv", "coronal.png")]
    if any(p.exists() for p in outs):
        raise SystemExit(f"refusing to overwrite QC outputs for {case} in {D}")
    prm = pd.read_csv(D / f"inputs/{case}_params.tsv", sep="\t").set_index("copy")
    o = nib.load(original)
    od = np.asarray(o.dataobj, np.float32)
    head = od > 0.05 * np.percentile(od[od > 0], 99)
    centre = (o.affine @ np.r_[np.array(ndimage.center_of_mass(head)), 1.0])[:3]
    rows, back, seg_t00 = [], {}, {}
    for c in prm.index:
        i = nib.load(D / f"inputs/{case}_{c}.nii.gz")
        p = prm.loc[c]
        t = world_transform(rotation(p.rx, p.ry, p.rz), np.array([p.tx, p.ty, p.tz]), bool(p.flip), centre)
        for m, (folder, pat, labels, _) in MODELS.items():
            found = list((D / "out" / folder / f"{case}_{c}").glob(pat))
            if len(found) != 1:
                raise FileNotFoundError(f"{m} {c}: expected 1 file matching {pat}, found {len(found)}")
            s = nib.load(found[0])
            if s.shape != i.shape or not np.allclose(s.affine, i.affine, atol=1e-3):
                raise ValueError(f"{found[0]}: grid differs from its input copy")
            lab = np.asarray(s.dataobj)
            hip = np.isin(lab, labels)
            if c == "t00":
                seg_t00[m] = (lab, hip)
            back[c, m] = resample(hip.astype(np.float32), s.affine, np.linalg.inv(t)) > 0.5
            rows.append({"case": case, "copy": c, "model": m, "flip": bool(p.flip),
                         "hippo_ml": hip.sum() * voxel_ml(s.affine), "labelled_ml": (lab > 0).sum() * voxel_ml(s.affine),
                         "n_labels": int(len(np.unique(lab)) - 1)})
    vols = pd.DataFrame(rows)
    vols["dice_vs_t00"] = [dice(back[r.copy, r.model], back["t00", r.model]) for r in vols.itertuples()]
    vols.to_csv(outs[0], sep="\t", index=False, float_format="%.4f")
    summ = tta_summary(vols)
    summ.to_csv(outs[1], sep="\t", index=False, float_format="%.4f")
    print(vols.to_string(index=False, float_format="%.3f"))
    print(summ.to_string(index=False, float_format="%.3f"))

    # coronal overlay through the hippocampus centroid of the control copy, canonical (RAS) orientation
    i0 = nib.load(D / f"inputs/{case}_t00.nii.gz")
    can = lambda a: np.asarray(nib.as_closest_canonical(nib.Nifti1Image(a, i0.affine)).dataobj)  # noqa: E731
    img = can(np.asarray(i0.dataobj, np.float32))
    union = np.any([can(seg_t00[m][1].astype(np.uint8)) > 0 for m in MODELS], axis=0)
    y = int(round(np.nonzero(union)[1].mean()))
    vmax = np.percentile(img[img > 0], 99)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6), facecolor="white")
    for k, m in enumerate([None, *MODELS]):
        a = ax[k]
        a.imshow(img[:, y, :].T, cmap="gray", origin="lower", vmin=0, vmax=vmax)
        if m:
            lab = can(seg_t00[m][0].astype(np.int32))[:, y, :].T
            a.imshow(np.ma.masked_equal(lab, 0) % 20, cmap="tab20", alpha=0.35, origin="lower", interpolation="nearest")
            a.contour(can(seg_t00[m][1].astype(np.uint8))[:, y, :].T, [0.5], colors=[MODELS[m][3]], linewidths=1.2)
        a.set_title("t00 control, no overlay" if m is None else f"{m}: all labels + hippocampus", fontsize=10)
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"SIMON {case}, coronal slice y={y} (RAS voxel), image left = subject right", fontsize=11)
    fig.tight_layout()
    fig.savefig(outs[2], dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(*sys.argv[1:])
