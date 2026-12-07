"""SIMON: per-axis (affine) skull cap scale, to test whether scanner offsets are a non-uniform linear scaling.

Same reference scan, same skull cap shell, same rigid start, metric and optimiser as simon_bone_vs_brain.py; the
only change is the transform: 12-parameter affine instead of the 7-parameter similarity. A uniform linear scaling
changes every volume by det(M), wherever the structure lies, so the volume correction is det(M) in place of scale^3.
The fit is repeated with three sampling seeds; the median det is used and the range reported.

Commands (all arguments required):
  control <files_dir> <avatar_src_dir> <reference_key> <out_dir>
      method control before any real scan is read: the reference is resampled with a known per-axis scaling
      (plus rotation and shift) and the fit must return it. Images are clipped to the source range (lesson L83).
  run     <files_dir> <avatar_src_dir> <reference_key> <out_dir> <existing bone_vs_brain_all.tsv> <part i/n>
      fits every scan of the existing table; appends to <out_dir>/affine_part<i>.tsv
  qc      <files_dir> <avatar_src_dir> <reference_key> <out_dir>
      QC sheet: scans with the largest, smallest and median anisotropy, aligned rigidly and with the affine
  compare <out_dir> <existing bone_vs_brain_all.tsv>
      scanner-offset SD of each structure: raw, / scale^3 (similarity), / det (affine)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simon_bone_vs_brain as sb  # noqa: E402

SEEDS = (1, 2, 3)
UNSTABLE_DET_RANGE = 0.006   # same tolerance as the similarity run (0.002 linear is about 0.006 in volume)
STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]


def affine_fit(f, m, mask, T, seed):
    f, m = sitk.Cast(f, sitk.sitkFloat32), sitk.Cast(m, sitk.sitkFloat32)
    init = sitk.AffineTransform(3)
    init.SetCenter(T.GetCenter())
    init.SetMatrix(T.GetMatrix())
    init.SetTranslation(T.GetTranslation())
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50)
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=seed)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-5, 200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(f, m)
    while hasattr(out, "GetNumberOfTransforms"):
        out = out.GetNthTransform(0)
    A = sitk.AffineTransform(out)
    return A, float(R.GetMetricValue())


def summarize(fits):
    """Median-det fit of three; axis scales = column norms of M in the fixed image axes (x = L-R, y = S-I, z = A-P
    for the LIA arrays as loaded by simon_bone_vs_brain.to_sitk)."""
    dets = [float(np.linalg.det(np.reshape(A.GetMatrix(), (3, 3)))) for A, _ in fits]
    k = int(np.argsort(dets)[1])
    M = np.reshape(fits[k][0].GetMatrix(), (3, 3))
    ax = np.linalg.norm(M, axis=0)
    sv = np.linalg.svd(M, compute_uv=False)
    return dict(det=dets[k], det_range=max(dets) - min(dets), sx_lr=ax[0], sy_si=ax[1], sz_ap=ax[2],
                sv_max=sv[0], sv_min=sv[-1], anisotropy=float(sv[0] / sv[-1] - 1), metric=fits[k][1]), fits[k][0]


def setup(files_dir, avatar_src, ref_key):
    sys.path.insert(0, str(avatar_src))
    import ageing_delta as ad
    r_img, r_lab, r_vox = sb.load(files_dir, ref_key)
    shell = sb.shell_mask(r_img, r_lab > 0, r_vox)
    f = sb.to_sitk(r_img, r_vox)
    mask = sitk.Cast(sb.to_sitk(shell, r_vox), sitk.sitkUInt8)
    return ad, f, mask, r_img, r_vox, shell


def cmd_control(files_dir, avatar_src, ref_key, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ad, f, mask, r_img, r_vox, _ = setup(files_dir, avatar_src, ref_key)
    c = f.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in f.GetSize()])
    rows = []
    for name, sc in [("identity", (1, 1, 1)), ("iso+1%", (1.01, 1.01, 1.01)), ("aniso", (1.02, 1.00, 0.985)),
                     ("aniso2", (0.99, 1.015, 1.0))]:
        t0 = time.time()
        K = sitk.AffineTransform(3)
        K.SetCenter(c)
        K.Scale(sc)                       # output(x) = ref(K x): the object in the moving image is 1/sc times as large
        E = sitk.Euler3DTransform(c, np.radians(2.0), np.radians(-1.5), np.radians(1.0), (1.5, -1.0, 2.0))
        comp = sitk.CompositeTransform([K, E])
        mov = sitk.Resample(f, f, comp, sitk.sitkBSpline, 0.0)
        mov = sitk.Clamp(mov, sitk.sitkFloat32, 0.0, float(r_img.max()))
        T, _ = ad.register(f, mov, mask)
        s, _A = summarize([affine_fit(f, mov, mask, T, seed) for seed in SEEDS])
        sim = [sb.scale_fit(f, mov, mask, T, seed) for seed in SEEDS]
        exp_det = 1.0 / float(np.prod(sc))
        rows.append(dict(case=name, expected_det=exp_det, det=s["det"], det_range=s["det_range"],
                         similarity_cubed=float(np.median(sim)) ** 3,
                         expected_axes="/".join(f"{1 / x:.4f}" for x in sc),
                         axes=f"{s['sx_lr']:.4f}/{s['sy_si']:.4f}/{s['sz_ap']:.4f}", seconds=time.time() - t0))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "control.tsv", sep="\t", index=False, float_format="%.5f")


def cmd_run(files_dir, avatar_src, ref_key, out_dir, table, part):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i, n = (int(x) for x in part.split("/"))
    t = pd.read_csv(table, sep="\t")
    # scans the similarity run accepted come first: they carry the comparison; the rejected ones follow
    keys = (t.key[t.ok].tolist() + t.key[~t.ok].tolist())[i::n]
    dst = out / f"affine_part{i}.tsv"
    done = set(pd.read_csv(dst, sep="\t").key) if dst.exists() else set()
    ad, f, mask, _, _, _ = setup(files_dir, avatar_src, ref_key)
    t0 = time.time()
    for j, key in enumerate(keys):
        if key in done:
            continue
        m_img, _, m_vox = sb.load(files_dir, key)
        m = sb.to_sitk(m_img, m_vox)
        T, rigid_metric = ad.register(f, m, mask)
        s, A = summarize([affine_fit(f, m, mask, T, seed) for seed in SEEDS])
        rec = dict(key=key, rigid_metric=rigid_metric, **s, matrix=" ".join(f"{x:.6f}" for x in A.GetMatrix()))
        pd.DataFrame([rec]).to_csv(dst, sep="\t", index=False, float_format="%.5f", mode="a", header=not dst.exists())
        el = time.time() - t0
        print(f"part {i}: {j + 1}/{len(keys)} {key} det {s['det']:.4f} range {s['det_range']:.4f} "
              f"anisotropy {100 * s['anisotropy']:.2f}% | {el / 60:.1f} min, ETA {el / (j + 1) * (len(keys) - j - 1) / 60:.1f} min",
              flush=True)


def read_parts(out):
    a = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(Path(out).glob("affine_part*.tsv"))], ignore_index=True)
    if a.key.duplicated().any():
        raise SystemExit("duplicate keys in the affine parts")
    return a


def cmd_qc(files_dir, avatar_src, ref_key, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    a = read_parts(out)
    a = a[a.det_range <= UNSTABLE_DET_RANGE].sort_values("anisotropy")
    pick = pd.concat([a.head(2), a.iloc[[len(a) // 2]], a.tail(3)])   # fixed rule, not chosen by eye
    ad, f, mask, r_img, r_vox, shell = setup(files_dir, avatar_src, ref_key)
    k = int(np.round(np.mean(np.nonzero(sb.head_mask(r_img, r_vox))[1]))) - int(round(10 / r_vox[1]))
    outline = np.rot90(sb.head_mask(r_img, r_vox)[:, k, :])
    fig, ax = plt.subplots(len(pick), 3, figsize=(13, 4.3 * len(pick)), squeeze=False)
    n0 = np.rot90(r_img[:, k, :]) / np.percentile(r_img, 99.5)
    for i, (_, r) in enumerate(pick.iterrows()):
        m_img, _, m_vox = sb.load(files_dir, r.key)
        m = sb.to_sitk(m_img, m_vox)
        T, _ = ad.register(f, m, mask)
        A = sitk.AffineTransform(3)
        A.SetCenter(T.GetCenter())
        A.SetMatrix([float(x) for x in r.matrix.split()])
        # translation is not stored: refit once with the seed-1 start to draw (det is taken from the table)
        A, _ = affine_fit(f, m, mask, T, 1)
        for j, (tr, name) in enumerate([(T, "rigid"), (A, "affine")]):
            mv = sitk.GetArrayFromImage(sitk.Resample(m, f, tr, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
            n1 = np.rot90(mv[:, k, :]) / max(np.percentile(mv, 99.5), 1e-6)
            ax[i, j].imshow(n1, cmap="gray", vmin=0, vmax=1)
            ax[i, j].contour(outline, levels=[0.5], colors="#00b4d8", linewidths=0.7)
            ax[i, j].set_title(f"{r.key}, {name}; blue = skin outline of the reference", fontsize=9)
            if j == 1:
                ax[i, 2].imshow(n1 - n0, cmap="RdBu_r", vmin=-0.4, vmax=0.4)
                ax[i, 2].set_title(f"affine minus reference; volume factor {r.det:.4f}, axes L-R {r.sx_lr:.4f} "
                                   f"S-I {r.sy_si:.4f} A-P {r.sz_ap:.4f}", fontsize=9)
        for q in ax[i]:
            q.axis("off")
    fig.tight_layout()
    fig.savefig(out / "qc_affine_alignment.png", dpi=80)


def cmd_compare(out_dir, table):
    out = Path(out_dir)
    a = read_parts(out)
    s = pd.read_csv(table, sep="\t").merge(a, on="key")
    print(f"scans {len(s)}; ok in the similarity run {int(s.ok.sum())}; affine stable {int((s.det_range <= UNSTABLE_DET_RANGE).sum())}")
    s = s[s.ok & (s.det_range <= UNSTABLE_DET_RANGE)].copy()
    s["sim"] = 3 * np.log(s.skull_cap_scale)
    s["aff"] = np.log(s.det)
    print(f"used {len(s)} scans, {s.scanner.nunique()} scanners")
    print(f"similarity scale^3 against affine det: corr {np.corrcoef(s.sim, s.aff)[0, 1]:.3f}; "
          f"SD of the difference {100 * (s.aff - s.sim).std():.2f}%; SD sim {100 * s.sim.std():.2f}%, aff {100 * s.aff.std():.2f}%")
    print("anisotropy (largest / smallest singular value - 1), %: "
          + ", ".join(f"{q}: {100 * s.anisotropy.quantile(p):.2f}" for q, p in [("median", .5), ("p90", .9), ("max", 1)]))
    for c in ("sx_lr", "sy_si", "sz_ap"):
        print(f"  {c}: SD over scans {100 * s[c].std():.2f}%, SD of scanner means "
              f"{100 * s.groupby('scanner')[c].mean()[s.groupby('scanner').size() >= 2].std():.2f}%")
    big = s.groupby("scanner").size() >= 2
    rows = []
    for n in STRUCTS + ["brain_labels"]:
        y = np.log1p(s[f"{n}_pct"] / 100)
        v = {"raw": y, "similarity": y - s.sim, "affine": y - s.aff}
        rows.append(dict(structure=n, **{f"scan_sd_{k}": 100 * x.std(ddof=1) for k, x in v.items()},
                         **{f"offset_sd_{k}": 100 * x.groupby(s.scanner).mean()[big].std(ddof=1) for k, x in v.items()}))
    r = pd.DataFrame(rows)
    r.to_csv(out / "compare.tsv", sep="\t", index=False, float_format="%.3f")
    s.drop(columns=["matrix"]).to_csv(out / "scans_merged.tsv", sep="\t", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(r.round(2).to_string(index=False))
    print(f"scanners with >= 2 scans: {int(big.sum())}")


if __name__ == "__main__":
    cmds = {"control": (cmd_control, 4), "run": (cmd_run, 6), "qc": (cmd_qc, 4), "compare": (cmd_compare, 2)}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds or len(sys.argv) != 2 + cmds[sys.argv[1]][1]:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]][0](*sys.argv[2:])
