"""SIMON: does image contrast explain the scanner offset of the segmented volumes?

One person, 85 scans, 14 scanners. For every scan the tissue contrast is measured in the conformed image
(`orig.mgz`) inside eroded masks of the FastSurfer labels, and compared with the volume difference to the
reference scan that the skull-cap run already tabulated (`<structure>_pct`, uncorrected).

Contrast measures (medians inside masks eroded by one voxel, so that boundary voxels do not enter):
  gm_wm   cortex / white matter              (independent of the hippocampal mask: the main predictor)
  hip_wm  hippocampus / white matter
  cnr     (white matter - cortex) / (1.4826 * MAD of white matter)
  csf_wm  lateral ventricles / white matter
  hip_wm_local  hippocampus / white matter within 10 mm of it (tissue contrast, insensitive to smooth shading)
  shading       white matter within 10 mm of the hippocampus / all white matter (brightness of the brain centre)

Known limit, stated before the run: the masks come from the segmentation whose volumes are tested, so a mask
that drifts into the neighbouring tissue changes both the volume and the measured contrast.

Commands (all arguments required):
  measure <files_dir> <bone_vs_brain_all.tsv> <out_dir>   per-scan contrast table `contrast.tsv`
  qc      <files_dir> <out_dir>                           sheet: lowest, median and highest gm_wm scans with masks
  test    <bone_vs_brain_all.tsv> <out_dir> <accepted|all> correlations, leave-one-scanner-out, scatter figure
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simon_bone_vs_brain as sb  # noqa: E402

STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
PREDICTORS = ["gm_wm", "hip_wm", "cnr", "csf_wm", "hip_wm_local", "shading"]
LOCAL_MM = 10
MIN_VOXELS = 200


def masks(lab):
    cortex = ((lab >= 1000) & (lab < 3000)) | np.isin(lab, [3, 42])
    m = {"wm": np.isin(lab, [2, 41]), "cortex": cortex, "hip": np.isin(lab, [17, 53]), "csf": np.isin(lab, [4, 43])}
    return {k: ndi.binary_erosion(v, iterations=1) for k, v in m.items()}


def contrast(img, lab, vox):
    m = masks(lab)
    n = {k: int(v.sum()) for k, v in m.items()}
    if min(n.values()) < MIN_VOXELS:
        raise ValueError(f"eroded mask too small: {n}")
    med = {k: float(np.median(img[v])) for k, v in m.items()}
    wm = img[m["wm"]]
    noise = 1.4826 * float(np.median(np.abs(wm - med["wm"])))
    if med["wm"] <= 0 or noise <= 0:
        raise ValueError("white matter median or spread is not positive")
    # local reference: white matter within LOCAL_MM of the hippocampus. A smooth brightness gradient (coil shading)
    # moves the hippocampus and its neighbouring white matter together, a change of tissue contrast does not.
    near = ndi.distance_transform_edt(~np.isin(lab, [17, 53]), sampling=vox) <= LOCAL_MM
    local = m["wm"] & near
    if int(local.sum()) < MIN_VOXELS:
        raise ValueError(f"local white matter mask too small: {int(local.sum())}")
    wm_local = float(np.median(img[local]))
    return dict(hip_wm_local=med["hip"] / wm_local, shading=wm_local / med["wm"], gm_wm=med["cortex"] / med["wm"], hip_wm=med["hip"] / med["wm"], csf_wm=med["csf"] / med["wm"],
                cnr=(med["wm"] - med["cortex"]) / noise, wm_median=med["wm"], n_hip_eroded=n["hip"])


def cmd_measure(files_dir, table, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = pd.read_csv(table, sep="\t").key.tolist()
    rows = []
    for i, key in enumerate(keys):
        img, lab, vox = sb.load(files_dir, key)
        rows.append(dict(key=key, **contrast(img, lab, vox)))
        if (i + 1) % 10 == 0 or i + 1 == len(keys):
            print(f"{i + 1}/{len(keys)}", flush=True)
    pd.DataFrame(rows).to_csv(out / "contrast.tsv", sep="\t", index=False, float_format="%.5f")


def cmd_qc(files_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    c = pd.read_csv(out / "contrast.tsv", sep="\t").sort_values("gm_wm")
    pick = pd.concat([c.head(2), c.iloc[[len(c) // 2]], c.tail(2)])   # fixed rule, not chosen by eye
    fig, ax = plt.subplots(len(pick), 2, figsize=(11, 5.2 * len(pick)), squeeze=False)
    for i, (_, r) in enumerate(pick.iterrows()):
        img, lab, _ = sb.load(files_dir, r.key)
        m = masks(lab)
        k = int(np.round(np.mean(np.nonzero(np.isin(lab, [17, 53]))[2])))      # coronal slice through the hippocampus
        sl = img[:, :, k].T
        vmax = np.percentile(img[lab > 0], 99.5)
        ax[i, 0].imshow(sl, cmap="gray", vmin=0, vmax=vmax)
        ax[i, 0].set_title(f"{r.key}: cortex/WM {r.gm_wm:.3f}, hippocampus/WM {r.hip_wm:.3f}, CNR {r.cnr:.1f}", fontsize=9)
        ax[i, 1].imshow(sl, cmap="gray", vmin=0, vmax=vmax)
        for name, col in [("wm", "#ffd166"), ("cortex", "#06d6a0"), ("hip", "#ef476f"), ("csf", "#118ab2")]:
            ax[i, 1].contour(m[name][:, :, k].T, levels=[0.5], colors=col, linewidths=0.6)
        ax[i, 1].set_title("eroded masks: yellow WM, green cortex, red hippocampus, blue ventricles", fontsize=9)
        for q in ax[i]:
            q.axis("off")
    fig.tight_layout()
    fig.savefig(out / "qc_contrast_masks.png", dpi=80)


def loso(y, x, g):
    """Leave one scanner out: fit y = a + b x on the other scanners, predict the held-out one."""
    pred = np.full(len(y), np.nan)
    for s in np.unique(g):
        tr = g != s
        b, a = np.polyfit(x[tr], y[tr], 1)
        pred[~tr] = a + b * x[~tr]
    return y - pred


def cmd_test(table, out_dir, subset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    s = pd.read_csv(table, sep="\t").merge(pd.read_csv(out / "contrast.tsv", sep="\t"), on="key")
    if subset not in ("accepted", "all"):
        raise SystemExit("subset must be 'accepted' (scans the skull-cap run marked ok) or 'all'")
    if subset == "accepted":
        s = s[s.ok].reset_index(drop=True)
    print(f"scans {len(s)}, scanners {s.scanner.nunique()}, scanners with >= 2 scans {int((s.groupby('scanner').size() >= 2).sum())}")
    print("contrast by scanner (mean):")
    print(s.groupby("scanner")[PREDICTORS].mean().round(3).to_string())
    print("share of contrast variance between scanners (ANOVA eta^2): "
          + ", ".join(f"{p} {1 - s.groupby('scanner')[p].transform(lambda v: v - v.mean()).var(ddof=0) / s[p].var(ddof=0):.2f}"
                      for p in PREDICTORS))
    big = s.groupby("scanner").size() >= 2
    g = s.scanner.to_numpy()
    rows = []
    for n in STRUCTS:
        y = 100 * np.log1p(s[f"{n}_pct"] / 100)
        ym = y.groupby(s.scanner).mean()
        for p in PREDICTORS:
            xm = s.groupby("scanner")[p].mean()
            rb, pb = stats.spearmanr(xm, ym)
            yw, xw = y - y.groupby(s.scanner).transform("mean"), s[p] - s.groupby("scanner")[p].transform("mean")
            keep = s.scanner.map(big).to_numpy()
            rw, pw = stats.spearmanr(xw[keep], yw[keep])
            res = pd.Series(loso(y.to_numpy(), s[p].to_numpy(), g), index=s.index)
            rows.append(dict(structure=n, predictor=p, rho_between=rb, p_between=pb, n_scanners=len(ym),
                             rho_within=rw, p_within=pw, n_within=int(keep.sum()),
                             offset_sd_raw=ym[big].std(ddof=1),
                             offset_sd_loso=res.groupby(s.scanner).mean()[big].std(ddof=1),
                             scan_sd_raw=y.std(ddof=1), scan_sd_loso=res.std(ddof=1)))
    r = pd.DataFrame(rows)
    r.to_csv(out / f"contrast_results_{subset}.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))
    names = {"gm_wm": "cortex / white matter", "hip_wm": "hippocampus / white matter",
             "cnr": "(white matter - cortex) / noise", "csf_wm": "ventricles / white matter",
             "hip_wm_local": "hippocampus / white matter next to it",
             "shading": "white matter near hippocampus / all white matter"}
    fig, ax = plt.subplots(2, len(PREDICTORS), figsize=(5.2 * len(PREDICTORS), 10), squeeze=False)
    for i, n in enumerate(["hippocampus", "thalamus"]):
        y = 100 * np.log1p(s[f"{n}_pct"] / 100)
        for j, p in enumerate(PREDICTORS):
            for k, (sc, d) in enumerate(s.groupby("scanner")):
                ax[i, j].scatter(d[p], y[d.index], s=22, color=plt.cm.tab20(k % 20), label=f"{sc} ({len(d)})")
            ax[i, j].set_xlabel(f"intensity ratio: {names[p]}")
            ax[i, j].set_ylabel(f"{n}: volume difference to the reference scan, %")
    ax[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle(f"SIMON, one person, {subset} scans: volume difference against image contrast; one dot per scan, colour = scanner model")
    fig.tight_layout()
    fig.savefig(out / f"contrast_scatter_{subset}.png", dpi=90)


if __name__ == "__main__":
    cmds = {"measure": (cmd_measure, 3), "qc": (cmd_qc, 2), "test": (cmd_test, 3)}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds or len(sys.argv) != 2 + cmds[sys.argv[1]][1]:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]][0](*sys.argv[2:])
