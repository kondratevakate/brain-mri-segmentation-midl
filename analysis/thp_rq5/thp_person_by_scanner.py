"""Person x scanner interaction of brain volumes on the Traveling Human Phantom (OpenNeuro ds000206, 1.0.0).

THP is the RQ5 held-out set of PREREGISTRATION_extension.md (v0.12, section 2.3). Kate, 2026-12-07: freeze the
preregistration first. Kate, 2026-12-07: no Zenodo; the public commit 46a4c79, tagged prereg-v0.14 and pushed
2026-12-07T15:12:02Z, is the freeze. So every step that reads segmentation output refuses to run unless
--prereg-tag resolves, in the --repo checkout, to that commit. The manifest step reads only file names and headers.

Steps (all settings are required arguments, no defaults):

  manifest  --raw <ds000206 raw dir> --min-voxel-mm <float> --out <dir>
            Lists the T1w scans that enter (people only, no ball phantom; scans with mean voxel size below
            --min-voxel-mm are excluded, which drops the 0.6 mm DART runs 02-05). Writes manifest.tsv.
  qc        --manifest <tsv> --fs-out <FastSurfer subjects dir> --out <dir> --n-scans <int> --repo <checkout> --prereg-tag <tag>
            Coronal slice through the hippocampus with each budget structure in its own colour, on scans
            evenly spaced in the manifest (never chosen by quality).
  fit       --manifest <tsv> --fs-out <dir> --repo <brain-mri-segmentation-midl checkout> --out <dir>
            --n-boot <int> --seed <int> --prereg-tag <tag>
            Volumes with the labels of contrast_offset_multi.py; REML person + site + person:site + residual via
            budget_covariance.fit_vc on 100 * ln(volume); LR test of person:site (50:50 chi2 mixture);
            percentile bootstrap over people.
            With --onh-components <onharmony_variance_components.tsv> it also writes thp_rq5_verdict.tsv: observed
            SD sqrt(site + person:site + residual) with its bootstrap interval, the prediction sqrt(scanner +
            residual) from ON-Harmony (primary: all 8 scanners; sensitivity: without the GE MR750), and whether the
            prediction lies inside the interval (preregistration section 7.1).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Same label definitions as contrast_offset_multi.py / simon_bone_vs_brain.py (ON-Harmony budget tables).
LABELS = {"hippocampus": [17, 53], "amygdala": [18, 54], "thalamus": [10, 49], "white_matter": [2, 41],
          "lateral_ventricles": [4, 5, 43, 44]}
STRUCTURES = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
COLOURS = {"hippocampus": "#ef476f", "amygdala": "#f78c6b", "thalamus": "#ffd166", "cortex": "#06d6a0",
           "white_matter": "#c8c8c8", "lateral_ventricles": "#118ab2"}
SEG_FILE = Path("mri") / "aparc.DKTatlas+aseg.deep.mgz"
IMG_FILE = Path("mri") / "orig.mgz"


FROZEN_COMMIT = "46a4c79eed10d4a053bba75f8e44343b615320ff"


def require_frozen(repo: Path, tag: str) -> None:
    import subprocess
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
                       capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip() != FROZEN_COMMIT:
        raise SystemExit(f"THP is the RQ5 held-out set: tag {tag!r} in {repo} must resolve to the frozen "
                         f"preregistration commit {FROZEN_COMMIT}; got {r.stdout.strip() or r.stderr.strip()!r}.")


def manifest(raw: Path, min_vox: float, out: Path) -> None:
    import nibabel as nib
    rows = []
    for f in sorted(raw.glob("sub-THP000*/ses-*/anat/*_T1w.nii.gz")):
        sub, ses, run = f.name.split("_")[:3]
        vox = float(np.mean(nib.load(str(f)).header.get_zooms()[:3]))
        site = ses[len("ses-") + len(sub) - len("sub-"):]           # e.g. ses-THP0001JHU1 -> JHU1
        rows.append(dict(scan=f.name.replace("_T1w.nii.gz", ""), person=sub[4:], session=site,
                         group="".join(c for c in site if not c.isdigit()), run=run[4:], voxel_mm=round(vox, 3),
                         include=vox >= min_vox, path=str(f)))
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit(f"no T1w found under {raw}")
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "manifest.tsv", sep="\t", index=False)
    k = d[d.include]
    print(f"{len(d)} scans, {len(k)} included; per site (included):")
    print(k.groupby("group").size().to_string())
    rep = k.groupby(["person", "group"]).size()
    print(f"person x site cells with >= 2 scans: {int((rep >= 2).sum())}")


def load_seg(fs_out: Path, scan: str):
    import nibabel as nib
    seg = nib.load(str(fs_out / scan / SEG_FILE))
    return np.asarray(seg.dataobj), seg.header.get_zooms()[:3]


def volumes(man: pd.DataFrame, fs_out: Path) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(man.itertuples()):
        lab, vox = load_seg(fs_out, r.scan)
        v = {n: float(np.isin(lab, ids).sum() * np.prod(vox) / 1000) for n, ids in LABELS.items()}
        v["cortex"] = float((((lab >= 1000) & (lab < 3000)) | np.isin(lab, [3, 42])).sum() * np.prod(vox) / 1000)
        if any(v[s] <= 0 for s in STRUCTURES):
            raise SystemExit(f"{r.scan}: empty structure {[s for s in STRUCTURES if v[s] <= 0]}")
        rows.append(dict(scan=r.scan, person=r.person, group=r.group, session=r.session, run=r.run, **v))
        print(f"volumes {i + 1}/{len(man)}", flush=True)
    return pd.DataFrame(rows)


def qc(man: pd.DataFrame, fs_out: Path, out: Path, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import nibabel as nib
    pick = man.iloc[np.unique(np.linspace(0, len(man) - 1, n).round().astype(int))]
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(pick) / cols)), cols, figsize=(4 * cols, 4 * np.ceil(len(pick) / cols)),
                             squeeze=False)
    for ax, r in zip(axes.flat, pick.itertuples()):
        img = np.asarray(nib.load(str(fs_out / r.scan / IMG_FILE)).dataobj, float)
        lab, _ = load_seg(fs_out, r.scan)
        k = int(np.round(np.mean(np.nonzero(np.isin(lab, [17, 53]))[2])))    # conformed LIA: axis 2 = coronal
        ax.imshow(img[:, :, k].T, cmap="gray")
        sl = lab[:, :, k].T
        for j, s in enumerate(STRUCTURES):
            m = (((sl >= 1000) & (sl < 3000)) | np.isin(sl, [3, 42])) if s == "cortex" else np.isin(sl, LABELS[s])
            ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([COLOURS[s]]), alpha=0.45, interpolation="none")
        ax.set_title(f"{r.person} {r.session} run {r.run}", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    fig.suptitle("THP FastSurfer QC, coronal slice through the hippocampus: " +
                 ", ".join(f"{s.replace('_', ' ')} {c}" for s, c in COLOURS.items()), fontsize=9)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "qc_coronal_hippocampus.png", dpi=110)


PREDICTION_SETS = {"all 8 scanners": "primary", "without GE MR750": "sensitivity"}


def predicted_sd(components: pd.DataFrame, set_name: str, structure: str) -> float:
    """sqrt(scanner variance + residual variance) of one ON-Harmony set; raises if a row is missing."""
    c = components[(components["set"] == set_name) & (components["structure"] == structure)]
    sd = c.set_index("component")["sd_pct"]
    return float(np.hypot(sd.loc["scanner"], sd.loc["residual"]))


def observed_sd(variances) -> float:
    """Within-person SD across sites from variance components: site + person:site + residual."""
    return float(np.sqrt(sum(max(float(variances[k]), 0.0) for k in ("scanner", "ps", "residual"))))


def verdict_rows(structure: str, observed: float, boot_observed, components: pd.DataFrame) -> list:
    lo, hi = np.percentile(boot_observed, [2.5, 97.5])
    rows = []
    for set_name, role in PREDICTION_SETS.items():
        pred = predicted_sd(components, set_name, structure)
        where = "inside" if lo <= pred <= hi else ("observed above prediction" if pred < lo else
                                                   "observed below prediction")
        rows.append(dict(structure=structure, prediction_set=set_name, role=role, predicted_sd_pct=pred,
                         observed_sd_pct=observed, ci_lo=float(lo), ci_hi=float(hi), result=where))
    return rows


def fit(man: pd.DataFrame, fs_out: Path, repo: Path, out: Path, n_boot: int, seed: int,
        onh_components: Path) -> None:
    from scipy import stats
    sys.path.insert(0, str(repo / "analysis"))
    import budget_covariance as bc            # noqa: E402  fit_vc expects columns person, group, <structure>
    d = volumes(man, fs_out)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "thp_volumes.tsv", sep="\t", index=False)
    rng = np.random.default_rng(seed)
    people = d["person"].unique()
    rows, verdicts = [], []
    components = pd.read_csv(onh_components, sep="\t")
    for s in STRUCTURES:
        comp, ll_full = bc.fit_vc(d, s, True)
        _, ll_red = bc.fit_vc(d, s, False)
        lr = max(0.0, 2 * (ll_full - ll_red))
        p = 0.5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.0
        boot = []
        for _ in range(n_boot):
            pick = rng.choice(people, len(people), replace=True)
            bd = pd.concat([d[d["person"] == q].assign(person=f"b{k}") for k, q in enumerate(pick)])
            bcomp, _ = bc.fit_vc(bd, s, True)
            boot.append([bcomp["person"], bcomp["scanner"], bcomp["ps"], bcomp["residual"]])
        verdicts += verdict_rows(s, observed_sd(comp), [observed_sd(dict(zip(("person", "scanner", "ps", "residual"), b)))
                                                         for b in boot], components)
        boot = np.sqrt(np.clip(np.array(boot, float), 0, None))
        for k, key in enumerate(["person", "scanner", "ps", "residual"]):
            rows.append(dict(structure=s, component=key, sd_pct=float(np.sqrt(max(comp[key], 0.0))),
                             ci_lo=float(np.percentile(boot[:, k], 2.5)), ci_hi=float(np.percentile(boot[:, k], 97.5)),
                             lr_interaction=lr, p_interaction=p, n_scans=len(d), n_people=len(people),
                             n_boot=n_boot, seed=seed))
        print(f"fit {s} done", flush=True)
    pd.DataFrame(rows).to_csv(out / "thp_variance_components.tsv", sep="\t", index=False)
    pd.DataFrame(verdicts).to_csv(out / "thp_rq5_verdict.tsv", sep="\t", index=False)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("step", choices=["manifest", "qc", "fit"])
    for k in ("--raw", "--manifest", "--fs-out", "--repo", "--out", "--prereg-tag", "--onh-components"):
        a.add_argument(k)
    a.add_argument("--min-voxel-mm", type=float)
    a.add_argument("--n-scans", type=int)
    a.add_argument("--n-boot", type=int)
    a.add_argument("--seed", type=int)
    x = a.parse_args()
    need = {"manifest": ["raw", "min_voxel_mm", "out"], "qc": ["manifest", "fs_out", "out", "n_scans", "repo", "prereg_tag"],
            "fit": ["manifest", "fs_out", "repo", "out", "n_boot", "seed", "prereg_tag", "onh_components"]}[x.step]
    miss = [k for k in need if getattr(x, k) is None]
    if miss:
        raise SystemExit(f"{x.step}: missing required arguments {miss}")
    if x.step == "manifest":
        manifest(Path(x.raw), x.min_voxel_mm, Path(x.out))
        return
    require_frozen(Path(x.repo), x.prereg_tag)
    man = pd.read_csv(x.manifest, sep="\t")
    man = man[man["include"]]
    if x.step == "qc":
        qc(man, Path(x.fs_out), Path(x.out), x.n_scans)
    else:
        fit(man, Path(x.fs_out), Path(x.repo), Path(x.out), x.n_boot, x.seed, Path(x.onh_components))


if __name__ == "__main__":
    main()
