"""Figure 3 panel (c) input: does the site variance of a structure volume belong to the images (data) or to the
segmenter (models)? SRPBS traveling subjects, FastSurfer and FreeSurfer 8 on the same sessions.

For each session both label maps are reduced to the six budget structures with one label recipe, volumes are
counted on each tool's own voxel grid, and the log volumes l_fa, l_fs are split exactly into
    common = (l_fa + l_fs) / 2       (what both tools see: the site effect on the image)
    tool   = (l_fa - l_fs) / 2       (what depends on the tool: site x segmenter interaction)
Var(l_fa) + Var(l_fs) = 2 Var(common) + 2 Var(tool), so the mean single-tool variance is the sum of the two.
A constant offset between the tools is a bias; it is reported separately and is not part of either variance.
Each part gets REML components person + site (budget_covariance.fit_vc, no interaction term: one scan per
person and site).

Also writes QC sheets (20 sessions evenly spaced in the table + the 4 with the lowest mean Dice).

    python -I budget_fig3_segmenter_split.py --volumes <contrast_volumes_without_4_duplicates.tsv>
        --fs8-zip <freesurfer8_travelling.zip> --out <new dir>
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import zipfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import budget_covariance as cov  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from nibabel.processing import resample_from_to  # noqa: E402

S = cov.STRUCTURES
# FreeSurfer aseg ids, the same for both tools (FastSurfer writes the FreeSurfer LUT). WM adds the corpus callosum
# (FS8 only) and WM hypointensities (both), so neither tool loses WM voxels to labels the other does not have.
IDS = {"hippocampus": [17, 53], "amygdala": [18, 54], "thalamus": [10, 49], "cortex": [3, 42],
       "white_matter": [2, 41, 77, 251, 252, 253, 254, 255], "lateral_ventricles": [4, 5, 43, 44]}
CODE = {s: k + 1 for k, s in enumerate(S)}
CONTOUR = {"hippocampus": "yellow", "amygdala": "cyan", "thalamus": "lime", "cortex": "orange",
           "white_matter": "deepskyblue", "lateral_ventricles": "red"}


def merged(lab: np.ndarray) -> np.ndarray:
    """Label map -> 0..6 codes of the six structures; cortex also takes the DKT parcels 1000-2999."""
    out = np.zeros(lab.shape, np.uint8)
    for s, ids in IDS.items():
        out[np.isin(lab, ids)] = CODE[s]
    out[(lab >= 1000) & (lab < 3000)] = CODE["cortex"]
    return out


def coronal_view(v: np.ndarray, affine: np.ndarray, k: int) -> np.ndarray:
    """Coronal slice k of a conformed (LIA) volume as an image with superior at row 0."""
    if nib.aff2axcodes(affine) != ("L", "I", "A"):
        raise ValueError(f"expected an LIA volume, got {nib.aff2axcodes(affine)}")
    return v[:, :, k].T  # axis 1 already runs superior -> inferior


def split_two_tools(vol: pd.DataFrame) -> pd.DataFrame:
    """vol: long table person, group, tool in {fastsurfer, fs8}, six structure columns in ml."""
    w = vol.pivot_table(index=["person", "group"], columns="tool", values=S)
    if w.isna().any().any():
        raise ValueError("a session lacks one of the two tools")
    rows = []
    for s in S:
        la, lb = np.log(w[(s, "fastsurfer")]), np.log(w[(s, "fs8")])
        res = {"structure": s, "n_sessions": len(w), "n_sites": w.index.get_level_values("group").nunique(),
               "offset_fs8_vs_fastsurfer_pct": 100 * float(np.expm1((lb - la).mean()))}
        for name, y in [("fastsurfer", la), ("fs8", lb), ("common", (la + lb) / 2), ("tool", (la - lb) / 2)]:
            c, _ = cov.fit_vc(np.exp(y).rename(s).reset_index(), s, False)
            total = float(np.var(100 * y, ddof=1))
            if c["residual"] <= 0 or c["scanner"] + c["person"] + c["residual"] > 3 * total:
                raise ValueError(f"{s}, {name}: degenerate REML fit {c} (sample variance {total:.3f})")
            res[f"site_var_{name}"] = max(c["scanner"], 0.0)
            res[f"rest_var_{name}"] = max(c["residual"], 0.0)
        rows.append(res)
    return pd.DataFrame(rows)


def qc_sheet(views: dict, pick: list[str], path: Path) -> None:
    fig, axes = plt.subplots(len(pick), 3, figsize=(9, 3 * len(pick)), squeeze=False)
    for row, key in zip(axes, pick):
        img, fa, fs, dice = views[key]
        for ax, lab, title in zip(row, [None, fa, fs],
                                  [key, "FastSurfer", f"FreeSurfer 8 (mean Dice {np.mean(list(dice.values())):.2f})"]):
            ax.imshow(img, cmap="gray", vmin=0, vmax=np.percentile(img, 99.5))
            if lab is not None:
                for s, col in CONTOUR.items():
                    if (lab == CODE[s]).any():
                        ax.contour(lab == CODE[s], [0.5], colors=col, linewidths=0.5)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("volumes", "fs8-zip", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results are never overwritten")
    t = pd.read_csv(a.volumes, sep="\t")
    t = t[t["group"] != cov.SRPBS_DUPLICATE_SITE]
    z = zipfile.ZipFile(a.fs8_zip)
    have = set(z.namelist())
    rows, views, skipped = [], {}, []
    for r in t.itertuples():
        key = f"sub-{int(r.person[1:]):02d}_ses-site{r.group}"
        name = f"freesurfer/{key}/mri/aparc.DKTatlas+aseg.mgz"
        if name not in have:
            skipped.append(key)
            continue
        a_img = nib.MGHImage.from_bytes(gzip.decompress(z.read(name)))
        b_img = nib.load(r.lab)
        native = {"fs8": (merged(np.asarray(a_img.dataobj).astype(np.int32)), a_img),
                  "fastsurfer": (merged(np.asarray(b_img.dataobj).astype(np.int32)), b_img)}
        for tool, (m, im) in native.items():
            vox = float(np.prod(im.header.get_zooms()[:3])) / 1000
            rows.append({"person": r.person, "group": r.group, "tool": tool,
                         "voxel_mm": float(im.header.get_zooms()[0]),
                         **{s: float((m == CODE[s]).sum()) * vox for s in S}})
        same = a_img.shape == b_img.shape and np.allclose(a_img.affine, b_img.affine, atol=1e-3)
        fs8_on_b = native["fs8"][0] if same else np.asarray(resample_from_to(
            nib.Nifti1Image(native["fs8"][0], a_img.affine), (b_img.shape, b_img.affine), order=0).dataobj)
        fa = native["fastsurfer"][0]
        dice = {}
        for s in S:
            x, y = fs8_on_b == CODE[s], fa == CODE[s]
            dice[s] = float(2 * (x & y).sum() / (x.sum() + y.sum()))
        k = int(np.median(np.nonzero(fa == CODE["hippocampus"])[2]))
        n = b_img.shape[0]
        c = slice(int(0.19 * n), int(0.81 * n))
        show = lambda v: coronal_view(v[c, c, :], b_img.affine, k)  # noqa: E731
        img = np.asarray(nib.load(r.img).dataobj, float)
        views[key] = (show(img), show(fa), show(fs8_on_b), dice)
        print(f"{len(views)}/{len(t)} {key}", flush=True)
    a.out.mkdir(parents=True)
    vol = pd.DataFrame(rows)
    vol.to_csv(a.out / "volumes_two_tools.tsv", sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(views).T[3].apply(pd.Series).to_csv(a.out / "dice_per_session.tsv", sep="\t", float_format="%.4f")
    keys = sorted(views)
    even = [keys[i] for i in np.linspace(0, len(keys) - 1, 20).round().astype(int)]
    worst = sorted(keys, key=lambda k: np.mean(list(views[k][3].values())))[:4]
    qc_sheet(views, even, a.out / "qc_overlay_even.png")
    qc_sheet(views, worst, a.out / "qc_overlay_worst_dice.png")
    split = split_two_tools(vol)
    split.to_csv(a.out / "split_site_variance.tsv", sep="\t", index=False, float_format="%.5f")
    (a.out / "run_config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(a).items()} | {"no_fs8_map": skipped, "label_ids": IDS,
                                                   "dropped_site": cov.SRPBS_DUPLICATE_SITE}, indent=2))
    print("no FreeSurfer 8 map:", skipped)
    print(split.round(3).T.to_string())


if __name__ == "__main__":
    main()
