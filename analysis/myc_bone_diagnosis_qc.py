"""QC sheet for the MyConnectome skull-cap diagnosis: each session after the rigid shell registration of
simon_bone_vs_brain.py, in three planes through the cap, with the reference outlines drawn on it.

Rows are sessions (chosen in advance: best, typical and worst by the published skull-cap scale, plus the
reference itself). Columns: axial slice 25 mm above the brain centre, mid-sagittal slice, coronal slice through
the brain centre; each shows the moved session in gray with the reference skin (cyan), the reference brain
surface (yellow) and the deep part of the shell (magenta, more than 7 mm below the reference skin). A fourth
column shows the difference to the reference on the sagittal slice, each image scaled to its own brightness.

Usage (all arguments required):
    python myc_bone_diagnosis_qc.py <out_root> <avatar_src> <scales_tsv> <out_png> <reference_key> <key> [<key> ...]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import myc_bone_diagnosis as md  # noqa: E402
import simon_bone_vs_brain as sb  # noqa: E402


def main(out_root, avatar_src, scales_tsv, out_png, ref_key, keys):
    if Path(out_png).exists():
        raise FileExistsError(out_png)
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad
    sc = pd.read_csv(scales_tsv, sep="\t").set_index("key")
    r_img, r_lab, r_vox = sb.load(out_root, ref_key)
    ms, head, brain = md.masks(r_img, r_lab, r_vox)
    f = sb.to_sitk(r_img, r_vox)
    shell = md.mk(ms["shell"], r_vox)
    cx, cy, cz = [int(round(c)) for c in np.mean(np.nonzero(brain), axis=1)]
    ky = cy - int(round(25 / r_vox[1]))
    # LIA arrays: axis0 = L (right->left), axis1 = I (sup->inf), axis2 = A (post->ant)
    cuts = {"axial 25 mm above brain centre": lambda a: np.rot90(a[:, ky, :]),
            "mid-sagittal (anterior right)": lambda a: a[cx, :, :],
            "coronal through brain centre": lambda a: a[:, :, cz].T}
    fig, axes = plt.subplots(len(keys), 4, figsize=(17, 4.4 * len(keys)), squeeze=False)
    for i, key in enumerate(keys):
        img, lab, vox = sb.load(out_root, key)
        m = sb.to_sitk(img, vox)
        T, metric = (sitk.Euler3DTransform(), 0.0) if key == ref_key else ad.register(f, m, shell)
        moved = sitk.GetArrayFromImage(sitk.Resample(m, f, T, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        n0, n1 = r_img / np.percentile(r_img, 99.5), moved / max(np.percentile(moved, 99.5), 1e-6)
        row = sc.loc[key] if key in sc.index else None
        lab_txt = "reference" if row is None else (
            f"shell {100 * (row.scale_shell ** 3 - 1):+.1f}%  deep {100 * (row.scale_inner ** 3 - 1):+.1f}%  "
            f"superficial {100 * (row.scale_outer ** 3 - 1):+.1f}%  brain image {100 * (row.scale_brain ** 3 - 1):+.1f}%")
        for j, (name, cut) in enumerate(cuts.items()):
            ax = axes[i, j]
            ax.imshow(cut(n1), cmap="gray", vmin=0, vmax=1)
            ax.contour(cut(head), levels=[0.5], colors="#00b4d8", linewidths=0.7)
            ax.contour(cut(brain), levels=[0.5], colors="#ffd60a", linewidths=0.6)
            ax.contour(cut(ms["inner"]), levels=[0.5], colors="#ff4fd8", linewidths=0.5)
            ax.set_title(f"{key}, {name}" if j else f"{key} ({vox[0]:.1f} mm)\n{lab_txt}", fontsize=8.5)
            ax.axis("off")
        cut = cuts["mid-sagittal (anterior right)"]
        axes[i, 3].imshow(cut(n1 - n0), cmap="RdBu_r", vmin=-0.4, vmax=0.4)
        axes[i, 3].set_title("sagittal difference (session minus reference)\nred = brighter in session", fontsize=8.5)
        axes[i, 3].axis("off")
        print(f"{i + 1}/{len(keys)} {key}", flush=True)
    fig.suptitle(f"Reference {ref_key}. Cyan = reference skin, yellow = reference brain, magenta = deep part of the "
                 f"shell (more than 7 mm below the skin); each session moved by the rigid shell registration.",
                 fontsize=10, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (4.4 * len(keys))))
    fig.savefig(out_png, dpi=80)


if __name__ == "__main__":
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
