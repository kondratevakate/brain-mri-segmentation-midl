"""Figure 2 v2: extra whole-brain and white-matter volumes on SIMON, with one label recipe for every
aseg-type segmenter.

Usage (all arguments required):
  python -I fig2_extract_v2.py <segprod_extracted_out_dir> <fastsurfer_floor_out_dir> <segextra_dir> <out_tsv>

Measures written (ml), rows: method, case, session, image, measure, ml.
  brain_tissue  : all brain labels, without the ventricles (lateral, inferior lateral, 3rd, 4th, 5th), the
                  CSF label (24), choroid plexus and vessel labels, and without SAMSEG non-brain classes.
                  FS 7.4 and FS 8 are counted on aseg.mgz voxels (their BrainSegVol summary includes
                  label 24, which in FS 8 holds about 260 ml of outer CSF).
  cerebral_wm   : left + right cerebral white matter + corpus callosum labels (251-255 or the brainchop
                  CC labels) + WM-hypointensity labels, where a tool writes them as separate labels.
  brain_tissue_class / wm_tissue_class : ANTsPyNet Atropos tissue classes (total minus CSF class; WM class).
Refuses to overwrite the output.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

VENT_CSF_IDS = {4, 5, 14, 15, 43, 44, 72, 24, 31, 63, 30, 62}
WM_IDS = {2, 41, 77, 78, 79, 251, 252, 253, 254, 255}
NONBRAIN_NAMES = {"Unknown", "Skull", "Soft_Nonbrain_Tissue", "Fluid_Inside_Eyes", "Intra-Cranial"}
VENT_CSF_NAMES = {"Left-Lateral-Ventricle", "Right-Lateral-Ventricle", "Left-Inf-Lat-Vent", "Right-Inf-Lat-Vent",
                  "3rd-Ventricle", "4th-Ventricle", "5th-Ventricle", "CSF", "Left-choroid-plexus",
                  "Right-choroid-plexus", "Left-vessel", "Right-vessel"}
WM_NAMES = {"Left-Cerebral-White-Matter", "Right-Cerebral-White-Matter", "WM-hypointensities",
            "Left-WM-hypointensities", "Right-WM-hypointensities", "CC_Posterior", "CC_Mid_Posterior",
            "CC_Central", "CC_Mid_Anterior", "CC_Anterior"}


def split_case(c: str) -> tuple[str, str]:
    s, _, rot = c.partition("_")
    return s, (rot or "orig")


def mgz_measures(p: Path) -> dict:
    img = nib.load(str(p))
    lab = np.asarray(img.dataobj).astype(np.int32)
    vox = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    ids, n = np.unique(lab, return_counts=True)
    c = dict(zip(ids.tolist(), n.tolist()))
    brain = sum(v for k, v in c.items() if k != 0 and k not in VENT_CSF_IDS)
    wm = sum(c.get(k, 0) for k in WM_IDS)
    return {"brain_tissue": brain * vox, "cerebral_wm": wm * vox}


def stats_rows(p: Path) -> dict:
    """Label rows of an aseg-style stats file: name -> mm3."""
    out = {}
    for line in p.read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            out[f[4]] = float(f[3])
    return out


def samseg_rows(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        if line.startswith("# Measure"):
            f = [x.strip() for x in line[len("# Measure"):].split(",")]
            out[f[0]] = float(f[1])
    return out


def name_measures(r: dict) -> dict:
    brain = sum(v for k, v in r.items() if k not in VENT_CSF_NAMES and k not in NONBRAIN_NAMES)
    wm = sum(v for k, v in r.items() if k in WM_NAMES)
    return {"brain_tissue": brain / 1000, "cerebral_wm": wm / 1000}


META = {"case", "set", "session", "rotation", "total intracranial", "total_labelled_ml", "tiv_ml"}


def table_columns(model: str, index: list) -> tuple[list, list, list]:
    """For a per-label volume table: (label columns, ventricle/CSF columns, cerebral WM columns).
    SynthSeg cortical parcels (ctx-*) repeat the cerebral cortex volume and are dropped; 'VentralDC' is
    brain tissue, not a ventricle."""
    cols = [k for k in index if k not in META]
    if model == "synthseg":
        cols = [k for k in cols if not k.startswith("ctx-")]
    low = {k: k.lower() for k in cols}
    vent = [k for k in cols if "ventral" not in low[k] and ("ventricle" in low[k] or "-vent" in low[k]
            or "_vent" in low[k] or low[k].endswith("csf"))]
    wm = [k for k in cols if "cerebellum" not in low[k] and (
        ("cerebral" in low[k] and ("white" in low[k] or "_wm" in low[k])) or "cc_" in low[k])]
    return cols, vent, wm


def main(prod: str, floor: str, extra: str, out: str) -> None:
    prod, floor, extra, out = Path(prod), Path(floor), Path(extra), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    rows = []

    def add(method, case, meas):
        s, img = split_case(case)
        rows.extend({"method": method, "case": case, "session": s, "image": img, "measure": k, "ml": v}
                    for k, v in meas.items())

    for d in sorted((prod / "fs74").glob("ses-*")):
        method = "fs74_long" if d.name.endswith(".long.base") else "fs74_cross"
        add(method, d.name.split(".")[0], mgz_measures(d / "mri" / "aseg.mgz"))
    for d in sorted((prod / "fs8").glob("ses-*")):
        add("fs8", d.name, mgz_measures(d / "mri" / "aseg.mgz"))
    seen = None
    for d in sorted((prod / "samseg").glob("ses-*")):
        r = samseg_rows(d / "samseg.stats")
        seen = seen or sorted(k for k in r if k not in VENT_CSF_NAMES and k not in NONBRAIN_NAMES)
        add("samseg", d.name, name_measures(r))
    print("SAMSEG labels counted as brain:", seen)
    for root in (prod / "fast", floor):
        for p in sorted(root.glob("ses-*/stats/aseg+DKT.VINN.stats")):
            add("fastsurfer", p.parent.parent.name, name_measures(stats_rows(p)))

    for model in ["synthseg", "tigerbx", "brainchop_mindmap", "brainchop_mindsnap"]:
        t = pd.read_csv(extra / f"{model}_volumes.csv")
        for _, v in t.iterrows():
            cols, vent, wm = table_columns(model, list(v.index))
            m = {"brain_tissue": float(sum(v[k] for k in cols if k not in vent)),
                 "cerebral_wm": float(sum(v[k] for k in wm))}
            if _ == 0:  # print the label choice once per model for the log
                print(model, "excluded from brain:", vent, "| WM:", wm)
            add(model, v["case"], m)
    t = pd.read_csv(extra / "antspynet_atropos_volumes.csv")
    for _, v in t.iterrows():
        add("antspynet_atropos", v["case"], {"brain_tissue_class": float(v["total_labelled_ml"] - v["1_CSF"]),
                                             "wm_tissue_class": float(v["3_white_matter"])})
    t = pd.DataFrame(rows)
    dup = t.duplicated(["method", "case", "measure"])
    if dup.any():
        raise SystemExit(f"duplicate rows: {t[dup].head()}")
    t.to_csv(out, sep="\t", index=False, float_format="%.4f")
    print(t.pivot_table(index="method", columns=["measure", "image"], values="ml", aggfunc="count").fillna(0)
          .astype(int).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
