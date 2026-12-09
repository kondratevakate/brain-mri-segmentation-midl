"""MyConnectome: why is the skull-cap scale noisier than the hippocampus? Diagnostic runs (2026-12-09).

Uses the registration code of simon_bone_vs_brain.py unchanged (load, shell_mask, head_mask, to_sitk, scale_fit,
ageing_delta.register). For each session against one reference session it reports:
  - scale_shell:  similarity scale on the original shell (3-30 mm outside the brain, above the brain centre),
                  seed 1 only (the published value is the median of seeds 1-3; seed spread is < 0.0003 there);
  - scale_inner:  the same fit restricted to shell voxels deeper than SKIN_DEPTH_MM below the skin of the
                  reference ("deep part"; on ses-012 only 9% of the shell, in patches over the vertex, forehead and
                  temples where the covering is thickest; it is NOT a bone mask: QC 2026-12-09);
  - scale_outer:  shell voxels within SKIN_DEPTH_MM of the skin ("superficial part": scalp and most of the bone);
  - scale_brain:  similarity fit on the brain labels of the reference dilated by 3 mm (an anchor that does not
                  use the skull at all: if the scanner geometry scales, the brain image scales the same way);
  - registration-free native-space measures of the head cap above the brain centre, in mm:
      cap_thickness_mm  mean distance from the brain surface to the skin along the cap (= bone + scalp + CSF),
      head_cap_ml, brain_cap_ml  volumes of the head mask and of the brain labels above the brain centre.
Every session is also fitted with the rigid start of the original script (ageing_delta.register on the shell).

Mode "synthetic" resamples one session with a known isotropic scale (and onto a coarser grid) and checks that the
shell scale recovers it (rival: the tool itself is wrong).

Usage (all arguments required):
    python myc_bone_diagnosis.py sessions <out_root> <avatar_src> <out_dir> <reference_key> <n_workers> <key> [<key> ...]
    python myc_bone_diagnosis.py synthetic <out_root> <avatar_src> <out_dir> <key>
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simon_bone_vs_brain as sb  # noqa: E402

SKIN_DEPTH_MM = 7.0      # split of the shell by depth below the skin: superficial vs deep (not scalp vs bone)
BRAIN_DILATE_MM = 3.0


def masks(img, lab, vox):
    brain = lab > 0
    shell = sb.shell_mask(img, brain, vox)
    head = sb.head_mask(img, vox)
    depth = ndi.distance_transform_edt(head, sampling=vox)          # distance below the skin
    inner, outer = shell & (depth > SKIN_DEPTH_MM), shell & (depth <= SKIN_DEPTH_MM)
    braind = ndi.distance_transform_edt(~brain, sampling=vox) <= BRAIN_DILATE_MM
    return {"shell": shell, "inner": inner, "outer": outer, "brain": braind}, head, brain


def native_measures(img, lab, vox):
    brain = lab > 0
    head = sb.head_mask(img, vox)
    level = int(np.round(np.mean(np.nonzero(brain)[1])))
    cap = np.zeros_like(brain)
    cap[:, :level, :] = True
    # distance from each skin voxel of the cap to the nearest brain voxel
    skin = head & ~ndi.binary_erosion(head) & cap
    d = ndi.distance_transform_edt(~brain, sampling=vox)
    v = float(np.prod(vox)) / 1000.0
    return {"cap_thickness_mm": float(np.median(d[skin])), "head_cap_ml": float((head & cap).sum()) * v,
            "brain_cap_ml": float((brain & cap).sum()) * v}


def mk(a, vox):
    return sitk.Cast(sb.to_sitk(a, vox), sitk.sitkUInt8)


_REF = {}


def _init(out_root, avatar_src, ref_key):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    sys.path.insert(0, str(avatar_src))
    img, lab, vox = sb.load(out_root, ref_key)
    ms, _, _ = masks(img, lab, vox)
    _REF.update(out_root=out_root, key=ref_key, f=sb.to_sitk(img, vox), vox=vox,
                m={k: mk(a, vox) for k, a in ms.items()}, n={k: int(a.sum()) for k, a in ms.items()})


def one(key):
    import ageing_delta as ad
    t0 = time.time()
    img, lab, vox = sb.load(_REF["out_root"], key)
    m = sb.to_sitk(img, vox)
    f = _REF["f"]
    T, metric = ad.register(f, m, _REF["m"]["shell"])
    rec = {"key": key, "reference": _REF["key"], "voxel_mm": vox[0], "rigid_metric": metric,
           "rigid_start": ad.register.last["start"]}
    for name, mask in _REF["m"].items():
        rec[f"scale_{name}"] = sb.scale_fit(f, m, mask, T, 1)
    rec.update(native_measures(img, lab, vox))
    rec["brain_labels_ml"] = float((lab > 0).sum()) * float(np.prod(vox)) / 1000.0
    rec["seconds"] = time.time() - t0
    return rec


def sessions(out_root, avatar_src, out_dir, ref_key, n_workers, keys):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / f"scales_ref_{ref_key.split('_')[-1]}.tsv"
    if tsv.exists():
        raise FileExistsError(tsv)
    keys = [ref_key] + [k for k in keys if k != ref_key]
    with Pool(int(n_workers), initializer=_init, initargs=(out_root, avatar_src, ref_key)) as pool:
        for i, rec in enumerate(pool.imap_unordered(one, keys)):
            pd.DataFrame([rec]).to_csv(tsv, sep="\t", index=False, float_format="%.5f", mode="a", header=(i == 0))
            print(f"{i + 1}/{len(keys)} {rec['key']} shell {rec['scale_shell']:.4f} inner {rec['scale_inner']:.4f} "
                  f"outer {rec['scale_outer']:.4f} brain {rec['scale_brain']:.4f} {rec['seconds']:.0f}s", flush=True)


def resample_scaled(img_s, scale, spacing=None):
    """Image of the same head made `scale` times larger (about the image centre), optionally on a new grid."""
    size = np.array(img_s.GetSize())
    sp = np.array(img_s.GetSpacing())
    centre = img_s.TransformContinuousIndexToPhysicalPoint((size - 1) / 2.0)
    T = sitk.Similarity3DTransform()
    T.SetCenter(centre)
    T.SetScale(1.0 / scale)     # resampling maps output points to input points: inverse of the wanted scaling
    if spacing is None:
        ref = img_s
    else:
        new_size = [int(round(n * s / spacing)) for n, s in zip(size, sp)]
        ref = sitk.Image(new_size, sitk.sitkFloat32)
        ref.SetSpacing([spacing] * 3)
        ref.SetOrigin(img_s.GetOrigin())
        ref.SetDirection(img_s.GetDirection())
    return sitk.Resample(img_s, ref, T, sitk.sitkBSpline, 0.0, sitk.sitkFloat32)


def synthetic(out_root, avatar_src, out_dir, key):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / "synthetic_recovery.tsv"
    if tsv.exists():
        raise FileExistsError(tsv)
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad
    img, lab, vox = sb.load(out_root, key)
    ms, _, _ = masks(img, lab, vox)
    f = sb.to_sitk(img, vox)
    shell = mk(ms["shell"], vox)
    rows = []
    for scale, spacing in [(1.0, None), (1.01, None), (1.02, None), (0.985, None), (1.0, 0.9), (1.0, 1.0), (1.015, 0.9)]:
        m = resample_scaled(f, scale, spacing)
        T, metric = ad.register(f, m, shell)
        fits = [sb.scale_fit(f, m, shell, T, s) for s in sb.SEEDS]
        rows.append({"key": key, "true_scale": scale, "moving_spacing_mm": spacing or vox[0],
                     "recovered_scale": float(np.median(fits)), "seed_range": max(fits) - min(fits)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False, float_format="%.5f")


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    if sys.argv[1] == "sessions" and len(sys.argv) >= 8:
        sessions(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7:])
    elif sys.argv[1] == "synthetic" and len(sys.argv) == 6:
        synthetic(*sys.argv[2:6])
    else:
        sys.exit(__doc__)
