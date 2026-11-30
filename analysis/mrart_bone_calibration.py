"""Known-truth calibration of the skull cap scale estimator used in mrart_bone_smoke.py.

The still scan of a person is resampled with a known similarity transform (object size factor k,
plus a fixed 3 degree rotation and a 2 mm shift) and the estimator is run on (still, transformed
still). The image content is identical, so any deviation of the estimate from k is estimator
error (interpolation, optimizer, mask), not motion artefact or biology.

Usage (all arguments required):
    python -I mrart_bone_calibration.py <derived_dir> <avatar_src_dir> <out_tsv> <factors_csv> <sub> [<sub> ...]

Example factors: 0.995,1.000,1.005,1.010 . Rows are appended to <out_tsv> as they finish.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

import mrart_bone_smoke as bs

ROTATION_DEG = 3.0
SHIFT_MM = (2.0, -1.0, 1.5)


def main(derived, avatar_src, out_tsv, factors, subs):
    derived, out_tsv = Path(derived), Path(out_tsv)
    if out_tsv.exists():
        raise FileExistsError(out_tsv)
    factors = [float(x) for x in factors.split(",")]
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad  # noqa: E402

    first = True
    for sub in subs:
        img, brain = bs.load(derived, f"{sub}_acq-standard")
        shell = bs.shell_mask(img, brain)
        f = bs.to_sitk(img)
        mask = sitk.Cast(bs.to_sitk(shell), sitk.sitkUInt8)
        centre = [float(c) for c in np.mean(np.nonzero(brain), axis=1)]  # sitk x,y,z = array axes 0,1,2
        for k in factors:
            t = sitk.Similarity3DTransform()
            t.SetCenter(centre)
            t.SetRotation((1.0, 0.0, 0.0), np.deg2rad(ROTATION_DEG))
            t.SetTranslation(SHIFT_MM)
            t.SetScale(1.0 / k)  # output(x) = input(T(x)): sampling with 1/k makes the object k times larger
            m = sitk.Resample(f, f, t, sitk.sitkBSpline, 0.0)
            T, metric = ad.register(f, m, mask)
            est = ad.cranium_scale(f, m, mask, T)
            rec = {"sub": sub, "true_size_factor": k, "estimated_scale": est, "registration_metric": metric}
            pd.DataFrame([rec]).to_csv(out_tsv, sep="\t", index=False, float_format="%.5f", mode="a", header=first)
            first = False
            print(f"{sub} true {k:.4f} estimated {est:.5f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
