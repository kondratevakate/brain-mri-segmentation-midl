"""Sensitivity check of the skull cap scale estimator on real motion scans (MR-ART).

Rival explanation tested: the estimator starts at scale 1 and might stay there on a blurred motion
scan, which would make the skull look stable for the wrong reason. Here the motion scan itself is
resampled with a known object size factor k (plus a 3 degree rotation and a 2 mm shift) and the
estimator is run on (still scan, resized motion scan). If the estimator is sensitive, the estimate
equals k times the estimate of the untouched pair.

Usage (all arguments required):
    python mrart_bone_injection.py <derived_dir> <avatar_src_dir> <bone_vs_brain_all_tsv> <out_tsv> <factors_csv> <sid> [<sid> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

import mrart_bone_smoke as bs
from mrart_bone_calibration import ROTATION_DEG, SHIFT_MM


def main(derived, avatar_src, base_tsv, out_tsv, factors, sids):
    derived, out_tsv = Path(derived), Path(out_tsv)
    if out_tsv.exists():
        raise FileExistsError(out_tsv)
    factors = [float(x) for x in factors.split(",")]
    base = pd.read_csv(base_tsv, sep="\t").set_index("sid")
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad  # noqa: E402

    first = True
    for sid in sids:
        sub = sid.split("_acq-")[0]
        s_img, s_brain = bs.load(derived, f"{sub}_acq-standard")
        m_img, m_brain = bs.load(derived, sid)
        f, m0 = bs.to_sitk(s_img), bs.to_sitk(m_img)
        mask = sitk.Cast(bs.to_sitk(bs.shell_mask(s_img, s_brain)), sitk.sitkUInt8)
        centre = [float(c) for c in np.mean(np.nonzero(m_brain), axis=1)]
        for k in factors:
            t = sitk.Similarity3DTransform()
            t.SetCenter(centre)
            t.SetRotation((1.0, 0.0, 0.0), np.deg2rad(ROTATION_DEG))
            t.SetTranslation(SHIFT_MM)
            t.SetScale(1.0 / k)
            m = sitk.Resample(m0, m0, t, sitk.sitkBSpline, 0.0)
            T, metric = ad.register(f, m, mask)
            est = ad.cranium_scale(f, m, mask, T)
            b = float(base.loc[sid, "skull_cap_scale"])
            rec = {"sid": sid, "radiologist_score": int(base.loc[sid, "radiologist_score"]),
                   "cortex_pct": float(base.loc[sid, "cortex_pct"]), "injected_size_factor": k,
                   "untouched_pair_scale": b, "expected_scale": k * b, "estimated_scale": est,
                   "error": est - k * b, "registration_metric": metric}
            pd.DataFrame([rec]).to_csv(out_tsv, sep="\t", index=False, float_format="%.5f", mode="a", header=first)
            first = False
            print(f"{sid} injected {k:.4f} expected {k * b:.5f} estimated {est:.5f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
