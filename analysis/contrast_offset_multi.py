"""Image contrast against segmented volume in datasets where the same person is scanned many times.

Replication of analysis/simon_contrast_offset.py outside SIMON, with the same contrast measures and masks.
Volumes are counted from the same FastSurfer labels; every volume is expressed as the log difference to the mean
of the same person, so differences between people do not enter.

Datasets (the layout is fixed per dataset, nothing is guessed):
  srpbs  <files_dir>  files named <subject>_ses-site<SITE><suffix>_orig.mgz and ..._aparcDKT+aseg.mgz;
                      group = site code after "site"; a trailing d<digit> is a repeat day at the same site
  myc    <out_dir>    FastSurfer subject folders <subject>_<session>/mri/orig.mgz and aparc.DKTatlas+aseg.deep.mgz;
                      group = device read from <scan table> (column `device`, dataset MyConnectome)
  onharmony <out_dir> FastSurfer subject folders <subject>_ses-<SCANNER><NNN>/mri/...; group = scanner code,
                      NNN = repeat number on that scanner (ON-Harmony, OpenNeuro ds004712)

Credentialed data rule: no participant identifier is printed or written; people are numbered p01.. in file order
and that numbering stays in the local table only.

Commands (all arguments required):
  measure srpbs <files_dir> <out_dir>
  measure myc   <fastsurfer_out_dir> <scan table tsv> <out_dir>
  measure onharmony <fastsurfer_out_dir> <out_dir>
  qc     <out_dir>          sheet: lowest, median and highest local contrast, masks drawn (no identifiers on it)
  test    <out_dir>          correlations between groups, within groups, leave one group out; ON-Harmony figure
  figure <in_dir> <new_out_dir>   ON-Harmony only: redraw the scatter into a new folder
"""
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simon_bone_vs_brain as sb  # noqa: E402
import simon_contrast_offset as sc  # noqa: E402

STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
PREDICTORS = sc.PREDICTORS


def load_pair(img_path, lab_path):
    o, s = nib.load(str(img_path)), nib.load(str(lab_path))
    if o.shape != s.shape or not np.allclose(o.affine, s.affine, atol=1e-3):
        raise ValueError("image and labels are on different grids")
    vox = [float(z) for z in o.header.get_zooms()[:3]]
    return np.asarray(o.dataobj).astype(np.float32), np.asarray(s.dataobj).astype(np.int32), vox


def manifest_srpbs(files_dir):
    rows = []
    for p in sorted(Path(files_dir).glob("*_orig.mgz")):
        m = re.fullmatch(r"(sub-[^_]+)_ses-site([A-Za-z0-9]+?)(d\d)?_orig\.mgz", p.name)
        if m is None:
            raise ValueError("unexpected file name pattern in the SRPBS folder")
        lab = p.with_name(p.name.replace("_orig.mgz", "_aparcDKT+aseg.mgz"))
        if not lab.exists():
            raise FileNotFoundError("labels missing for one SRPBS image")
        rows.append(dict(person=m.group(1), group=m.group(2), rep=m.group(3) or "", img=str(p), lab=str(lab)))
    return pd.DataFrame(rows)


def manifest_myc(out_dir, scan_table):
    t = pd.read_csv(scan_table, sep="\t")
    t = t[t.dataset == "MyConnectome"]
    dev = dict(zip(t.session.astype(str), t.device.astype(str)))
    rows = []
    for d in sorted(Path(out_dir).glob("sub-*_ses-*")):
        img, lab = d / "mri" / "orig.mgz", d / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
        if not (img.exists() and lab.exists()):
            continue
        ses = d.name.split("_", 1)[1]
        if ses not in dev:
            continue                      # sessions the exposure analysis excluded or did not list
        rows.append(dict(person="one", group=dev[ses], rep=ses, img=str(img), lab=str(lab)))
    if not rows:
        raise SystemExit("no MyConnectome session matched the scan table")
    return pd.DataFrame(rows)


def manifest_onharmony(out_dir):
    rows = []
    for d in sorted(Path(out_dir).glob("sub-*_ses-*")):
        m = re.fullmatch(r"(sub-[^_]+)_ses-([A-Z0-9]+?)(\d{3})", d.name)
        if m is None:
            raise ValueError("unexpected folder name pattern in the ON-Harmony output")
        img, lab = d / "mri" / "orig.mgz", d / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
        if not (img.exists() and lab.exists()):
            raise FileNotFoundError("image or labels missing for one ON-Harmony scan")
        rows.append(dict(person=m.group(1), group=m.group(2), rep=m.group(3), img=str(img), lab=str(lab)))
    if not rows:
        raise SystemExit("no ON-Harmony scan folder found")
    return pd.DataFrame(rows)


def cmd_measure(kind, *args):
    if kind == "srpbs" and len(args) == 2:
        man, out = manifest_srpbs(args[0]), Path(args[1])
    elif kind == "onharmony" and len(args) == 2:
        man, out = manifest_onharmony(args[0]), Path(args[1])
    elif kind == "myc" and len(args) == 3:
        man, out = manifest_myc(args[0], args[1]), Path(args[2])
    else:
        raise SystemExit(__doc__)
    out.mkdir(parents=True, exist_ok=True)
    codes = {p: f"p{i + 1:02d}" for i, p in enumerate(sorted(man.person.unique()))}
    rows, failed = [], 0
    for i, r in enumerate(man.itertuples()):
        try:
            img, lab, vox = load_pair(r.img, r.lab)
            c = sc.contrast(img, lab, vox)
        except (ValueError, FileNotFoundError) as e:
            failed += 1
            print(f"scan {i + 1}: skipped ({type(e).__name__}: {str(e)[:80]})", flush=True)
            continue
        vol = {n: float(np.isin(lab, ids).sum() * np.prod(vox) / 1000) for n, ids in sb.LABELS.items() if n in STRUCTS}
        cortex = ((lab >= 1000) & (lab < 3000)) | np.isin(lab, [3, 42])       # same definition as the contrast mask
        vol["cortex"] = float(cortex.sum() * np.prod(vox) / 1000)
        if set(vol) != set(STRUCTS):
            raise SystemExit(f"label table lacks structures: {sorted(set(STRUCTS) - set(vol))}")
        rows.append(dict(person=codes[r.person], group=r.group, rep=r.rep, voxel_mm=round(float(np.mean(vox)), 3),
                         img=r.img, lab=r.lab, **c, **{f"{n}_ml": v for n, v in vol.items()}))
        if (i + 1) % 10 == 0 or i + 1 == len(man):
            print(f"{i + 1}/{len(man)}", flush=True)
    pd.DataFrame(rows).to_csv(out / "contrast_volumes.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"measured {len(rows)}, skipped {failed}; people {len(codes)}, groups {man.group.nunique()}")


def cmd_qc(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    c = pd.read_csv(out / "contrast_volumes.tsv", sep="\t").sort_values("hip_wm_local")
    pick = pd.concat([c.head(2), c.iloc[[len(c) // 2]], c.tail(2)])   # fixed rule, not chosen by eye
    fig, ax = plt.subplots(len(pick), 2, figsize=(11, 5.2 * len(pick)), squeeze=False)
    for i, (_, r) in enumerate(pick.iterrows()):
        img, lab, vox = load_pair(r.img, r.lab)
        m = sc.masks(lab)
        k = int(np.round(np.mean(np.nonzero(np.isin(lab, [17, 53]))[2])))
        sl = img[:, :, k].T
        vmax = np.percentile(img[lab > 0], 99.5)
        ax[i, 0].imshow(sl, cmap="gray", vmin=0, vmax=vmax)
        ax[i, 0].set_title(f"group {r.group}: hippocampus / white matter next to it {r.hip_wm_local:.3f}, "
                           f"cortex / white matter {r.gm_wm:.3f}", fontsize=9)
        ax[i, 1].imshow(sl, cmap="gray", vmin=0, vmax=vmax)
        for name, col in [("wm", "#ffd166"), ("cortex", "#06d6a0"), ("hip", "#ef476f"), ("csf", "#118ab2")]:
            ax[i, 1].contour(m[name][:, :, k].T, levels=[0.5], colors=col, linewidths=0.6)
        ax[i, 1].set_title("eroded masks: yellow WM, green cortex, red hippocampus, blue ventricles", fontsize=9)
        for q in ax[i]:
            q.axis("off")
    fig.tight_layout()
    fig.savefig(out / "qc_contrast_masks.png", dpi=80)


def cmd_test(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    s = pd.read_csv(out / "contrast_volumes.tsv", sep="\t")
    # Identical images under several names (SRPBS: the ATT cycles and ATV are one image per person; two people share
    # one image at two sites, registry note 2026-12-03). A scan is identified by all its measured values.
    sig = s[PREDICTORS + [f"{n}_ml" for n in STRUCTS]].round(5).astype(str).agg("|".join, axis=1)
    shared = s.person.groupby(sig).transform("nunique") > 1
    print(f"dropped as one image assigned to several people: {int(shared.sum())} scans")
    s, sig = s[~shared], sig[~shared]
    dup = sig.duplicated()
    print(f"dropped as repeated copies of one image inside a person: {int(dup.sum())} scans")
    s = s[~dup].reset_index(drop=True)
    n_people = s.person.nunique()
    print(f"scans {len(s)}, people {n_people}, groups {s.group.nunique()}; scans per group: "
          + ", ".join(f"{g} {n}" for g, n in s.groupby('group').size().items()))
    # person removed from the volume and from the contrast: what is left is scan-to-scan change inside a person
    y_all = {n: 100 * (np.log(s[f"{n}_ml"]) - np.log(s[f"{n}_ml"]).groupby(s.person).transform("mean")) for n in STRUCTS}
    x_all = {p: s[p] - s.groupby("person")[p].transform("mean") for p in PREDICTORS}
    big = s.groupby("group").size() >= 2
    keep = s.group.map(big).to_numpy()
    g = s.group.to_numpy()
    print("contrast by group (mean of the raw ratios):")
    print(s.groupby("group")[PREDICTORS].mean().round(3).to_string())
    rows = []
    for n in STRUCTS:
        y = y_all[n]
        ym = y.groupby(s.group).mean()
        for p in PREDICTORS:
            x = x_all[p]
            xm = x.groupby(s.group).mean()
            rb, pb = stats.spearmanr(xm, ym) if len(ym) >= 4 else (np.nan, np.nan)
            yw, xw = y - y.groupby(s.group).transform("mean"), x - x.groupby(s.group).transform("mean")
            rw, pw = stats.spearmanr(xw[keep], yw[keep])
            ra, pa = stats.spearmanr(x, y)
            if s.group.nunique() >= 3:
                res = pd.Series(sc.loso(y.to_numpy(), x.to_numpy(), g), index=s.index)
                lo_off, lo_scan = res.groupby(s.group).mean()[big].std(ddof=1), res.std(ddof=1)
            else:
                lo_off = lo_scan = np.nan
            rows.append(dict(structure=n, predictor=p, rho_all=ra, p_all=pa, rho_between=rb, p_between=pb,
                             n_groups=len(ym), rho_within=rw, p_within=pw, n_within=int(keep.sum()),
                             offset_sd_raw=ym[big].std(ddof=1), offset_sd_loso=lo_off,
                             scan_sd_raw=y.std(ddof=1), scan_sd_loso=lo_scan))
    r = pd.DataFrame(rows)
    r.to_csv(out / "contrast_results.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))
    if out.name.startswith("contrast_offset_onharmony"):
        make_figure(s).savefig(out / "contrast_scatter.png", dpi=100)
    else:
        print("no scatter figure: scanner labels are defined for ON-Harmony only")


# Scanner code -> label, read from the ON-Harmony T1w sidecars (Manufacturer, ManufacturersModelName).
SCANNERS = {"NOT1ACH": ("Philips Achieva (NOT)", "#2a78d6", "o"),
            "NOT2ING": ("Philips Ingenia (NOT)", "#1baf7a", "s"),
            "NOT3GEM": ("GE Discovery MR750 (NOT), TI 0.45 s", "#e34948", "D"),
            "NOT4GEP": ("GE Signa Premier (NOT)", "#eda100", "^"),
            "OXF1PRI": ("Siemens Prisma 1 (OXF)", "#4a3aa7", "v"),
            "OXF2PRI": ("Siemens Prisma 2 (OXF)", "#e87ba4", "P"),
            "OXF3TRI": ("Siemens TrioTim (OXF)", "#008300", "X"),
            "OXF4GEP": ("GE Signa Premier (OXF)", "#eb6834", "<")}
PANELS = {"gm_wm": "Cortex / white matter",
          "hip_wm_local": "Hippocampus / nearby white matter",
          "csf_wm": "Ventricles / white matter"}


def make_figure(s):
    """Hippocampus and thalamus volume against three contrast ratios; y limits are shared inside a row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    unknown = set(s.group) - set(SCANNERS)
    if unknown:
        raise ValueError(f"no label for scanner codes: {sorted(unknown)}")
    fig, ax = plt.subplots(2, len(PANELS), figsize=(15, 9.5), sharey="row", sharex="col", squeeze=False)
    for i, n in enumerate(["hippocampus", "thalamus"]):
        logv = np.log(s[f"{n}_ml"])
        y = 100 * (logv - logv.groupby(s.person).transform("mean"))
        for j, (p, title) in enumerate(PANELS.items()):
            x = s[p] - s.groupby("person")[p].transform("mean")
            for code, (label, colour, marker) in SCANNERS.items():
                m = (s.group == code).to_numpy()
                ax[i, j].scatter(x[m], y[m], s=36, color=colour, marker=marker, edgecolors="none", alpha=0.85,
                                 label=f"{label}, {int(m.sum())} scans")
            ax[i, j].axhline(0, color="grey", lw=0.6)
            ax[i, j].axvline(0, color="grey", lw=0.6)
            ax[i, j].tick_params(labelsize=12)
            if i == 0:
                ax[i, j].set_title(title, fontsize=14)
        half = 1.08 * float(np.abs(y).max())
        ax[i, 0].set_ylim(-half, half)
        ax[i, 0].set_ylabel(f"{n.capitalize()} volume, %", fontsize=14)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=12, frameon=False, markerscale=1.4)
    fig.suptitle(f"ON-Harmony, {s.person.nunique()} people: volume against image contrast, "
                 "both as the difference to the same person's mean", fontsize=14)
    fig.supxlabel("contrast ratio, difference to the person's mean", fontsize=13, y=0.12)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    return fig


def cmd_figure(in_dir, out_dir):
    """Redraw the ON-Harmony scatter from an existing table into a new folder (the input folder is not touched)."""
    s = pd.read_csv(Path(in_dir) / "contrast_volumes.tsv", sep="\t")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    make_figure(s).savefig(out / "contrast_scatter.png", dpi=100)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "measure":
        cmd_measure(sys.argv[2], *sys.argv[3:])
    elif len(sys.argv) == 3 and sys.argv[1] == "qc":
        cmd_qc(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "figure":
        cmd_figure(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "test":
        cmd_test(sys.argv[2])
    else:
        raise SystemExit(__doc__)
