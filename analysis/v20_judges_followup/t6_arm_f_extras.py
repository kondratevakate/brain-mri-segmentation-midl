"""Task 6 (v20 judges follow-up, coordinator's arm (f) items A to E). Saved tables only; no image is opened.

A  Rotation floor (hippocampus, SIMON, fig2_v3c_tta_per_copy.tsv; dev = 100 ln(ml) of a rotated copy minus the
   mean over the 4 copies of the same image). Per segmenter, pooled over sessions (Methods definition, tex l.168):
   sqrt(sum dev^2 / (n_sessions x 3)). Per session, pooled over the 7 segmenters (what tex l.303 reports):
   sqrt(sum dev^2 / (7 x 3)); anchored to fig2_v3c_tta_per_session.tsv sd_pooled.
B  ON-Harmony without the MR750 (group NOT3GEM), all 6 structures, scan-weighted (Table 2) and cell-weighted
   person mean; copied from the t3 bootstrap output (the estimate and its person-bootstrap interval).
C  MR-ART skull figure (paper fig_mrart_skull.png = mrart_skull_fig_paper_v10_20261209, drawn by
   mrart_bone_summary.py --paper-figure from bone_full_v1/summary/bone_vs_brain_all.tsv, 13 visibly_broken).
   A copy of that table with visibly_broken set from summary/segmentation_failures_v2_20261208.tsv (14 scans) is
   written here and the unchanged paper_figure() draws it into a new sub-folder.
D  Fig 3c set size: counts of sessions and sites in budget_fig3_segmenter_split_v1_20261208/volumes_two_tools.tsv
   against the Table 2 SRPBS set (dedup_images on contrast_offset_srpbs_v1). Aggregate counts only.
E  SIMON rho 0.87 (tex l.257): contrast_offset_v1/contrast_results_accepted.tsv, hippocampus, hip_wm_local, and
   the scan and model counts of the "accepted" set (simon_contrast_offset.py cmd_test: ok scans of the SIMON
   skull table bone_full_v2_3seeds/bone_vs_brain_all.tsv, 85 scans, merged with contrast.tsv).

    python -I t6_arm_f_extras.py --analysis DIR --data DIR --mrart DIR --t3 TSV --out DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("analysis", "data", "mrart", "t3", "simon-skull", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--only", choices=["E"], help="rerun item E only (first E run used the wrong scan table)")
    a = ap.parse_args()
    sys.path.insert(0, str(a.analysis))
    D, out = a.data, a.out
    if a.only == "E":
        return item_e(a, D, out)
    for f in ("t6a_rotation_floor_per_segmenter.tsv", "t6a_rotation_floor_per_session.tsv",
              "t6b_onharmony_without_mr750.tsv", "t6d_fig3c_set.tsv", "t6e_simon_rho.tsv", "t6c_mrart_skull_14"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists; results are never overwritten")

    # A
    run = D / "fig2_decomposition_simon_v3c_paper_v19_20261209"
    pc = pd.read_csv(run / "fig2_v3c_tta_per_copy.tsv", sep="\t")
    cnt = pc.groupby(["method", "session"]).size()
    if not (cnt == 4).all():
        raise SystemExit("rotation: every method x session needs 4 copies")
    per_m = pc.groupby("method").apply(lambda g: pd.Series(dict(
        n_sessions=g.session.nunique(), sd_pooled_over_sessions=np.sqrt((g.dev ** 2).sum() / (g.session.nunique() * 3)),
        min_session_sd=g.groupby("session").dev.apply(lambda x: np.sqrt((x ** 2).sum() / 3)).min(),
        max_session_sd=g.groupby("session").dev.apply(lambda x: np.sqrt((x ** 2).sum() / 3)).max())),
        include_groups=False).reset_index()
    per_s = pc.groupby("session").apply(lambda g: pd.Series(dict(
        n_methods=g.method.nunique(), sd_pooled_over_methods=np.sqrt((g.dev ** 2).sum() / (g.method.nunique() * 3)))),
        include_groups=False).reset_index()
    ref = pd.read_csv(run / "fig2_v3c_tta_per_session.tsv", sep="\t").set_index("session")["sd_pooled"]
    per_s["anchor_sd_pooled"] = per_s.session.map(ref)
    if (per_s.sd_pooled_over_methods - per_s.anchor_sd_pooled).abs().max() > 1e-3:
        raise SystemExit("rotation per-session anchor failed")
    per_m.to_csv(out / "t6a_rotation_floor_per_segmenter.tsv", sep="\t", index=False, float_format="%.4f")
    per_s.to_csv(out / "t6a_rotation_floor_per_session.tsv", sep="\t", index=False, float_format="%.4f")
    print("A per segmenter:\n", per_m.round(3).to_string(index=False))
    print("A per session range", per_s.sd_pooled_over_methods.min().round(3), per_s.sd_pooled_over_methods.max().round(3))

    # B
    t3 = pd.read_csv(a.t3, sep="\t")
    b = t3[t3.row == "ON-Harmony, without the MR750"]
    b.to_csv(out / "t6b_onharmony_without_mr750.tsv", sep="\t", index=False, float_format="%.4f")
    print("B\n", b[b.structure == "hippocampus"].round(3).to_string(index=False))

    # C
    from mrart_bone_summary import paper_figure
    bone = pd.read_csv(a.mrart / "bone_full_v1" / "summary" / "bone_vs_brain_all.tsv", sep="\t")
    fail = set(pd.read_csv(a.mrart / "summary" / "segmentation_failures_v2_20261208.tsv", sep="\t")["sid"])
    old = set(bone.sid[bone.visibly_broken.astype(bool)])
    bone["visibly_broken"] = bone.sid.isin(fail)
    if len(fail) != 14 or bone.visibly_broken.sum() != 14 or not old <= fail:
        raise SystemExit(f"failure list: {len(fail)} ids, {bone.visibly_broken.sum()} matched, old subset {old <= fail}")
    cdir = out / "t6c_mrart_skull_14"
    cdir.mkdir()
    bone.to_csv(cdir / "bone_vs_brain_all_flags14.tsv", sep="\t", index=False, float_format="%.4f")
    png = paper_figure(cdir / "bone_vs_brain_all_flags14.tsv", cdir / "figure")
    print("C figure", png, "added flag:", len(fail - old))

    # D
    from budget_bootstrap_ci import dedup_images
    v = pd.read_csv(D / "budget_fig3_segmenter_split_v1_20261208" / "volumes_two_tools.tsv", sep="\t")
    t2 = dedup_images(pd.read_csv(D / "contrast_offset_srpbs_v1" / "contrast_volumes.tsv", sep="\t"))
    s3 = sorted(v.group.unique()); s2 = sorted(t2.group.unique())
    drow = [dict(set="Fig 3c (FastSurfer and FreeSurfer 8)", n_sessions=len(v) // v.tool.nunique(),
                 n_sites=len(s3), sites=",".join(s3)),
            dict(set="Table 2 SRPBS (identical-image rule)", n_sessions=len(t2), n_sites=len(s2), sites=",".join(s2))]
    pd.DataFrame(drow).to_csv(out / "t6d_fig3c_set.tsv", sep="\t", index=False)
    print("D\n", pd.DataFrame(drow).to_string(index=False))

    item_e(a, D, out)


def item_e(a, D, out):
    """E. Input of simon_contrast_offset.py test is the SIMON skull table with an ok column (bone_full_v2_3seeds,
    85 scans), not bone_affine_v1/scans_merged.tsv (54 scans), which the first E run used by mistake."""
    if (out / "t6e_simon_rho.tsv").exists():
        raise SystemExit("t6e_simon_rho.tsv exists; results are never overwritten")
    cr = pd.read_csv(D / "contrast_offset_v1" / "contrast_results_accepted.tsv", sep="\t")
    e = cr[(cr.structure == "hippocampus") & (cr.predictor == "hip_wm_local")].copy()
    sm = pd.read_csv(a.simon_skull, sep="	")
    ct = pd.read_csv(D / "contrast_offset_v1" / "contrast.tsv", sep="\t")
    s = sm.merge(ct, on="key")
    s = s[s.ok.astype(bool)]
    size = s.groupby("scanner").size()
    e["n_scans_accepted"] = len(s)
    e["n_models_accepted"] = len(size)
    e["n_models_ge2"] = int((size >= 2).sum())
    e["n_scans_in_models_ge2"] = int(size[size >= 2].sum())
    e["skull_table"] = str(a.simon_skull)
    e.to_csv(out / "t6e_simon_rho.tsv", sep="\t", index=False, float_format="%.4f")
    print("E\n", e.round(4).T.to_string())


if __name__ == "__main__":
    main()
