"""Does the skull-cap scale depend on the registration method? QC on a few SIMON sessions. Read-only on data.

Reference scan, skull cap shell and rigid start are those of simon_bone_affine.setup / ageing_delta.register,
unchanged. Fits started from that rigid result, each with a similarity (one scale) and a 12-parameter affine:

  sitk_mi    SimpleITK, Mattes MI, 50 bins   (the current method; its affine is also the full 12-parameter affine)
  sitk_corr  SimpleITK, global correlation
  ants_mi    ANTs antsRegistration, MI, 50 bins
  ants_cc    ANTs antsRegistration, neighbourhood cross-correlation, radius 4 voxels

All fits: mask on the reference only, 20 % random sampling, levels shrink 2x1 and smoothing 1x0 voxels, 200
iterations per level, three seeds; the fit with the median det(A) is reported with the range of det(A).
"scale" is det(A)^(1/3) for both models; sx, sy, sz are the column norms of A in the reference axes
(x = L-R, y = S-I, z = A-P). own_metric is not comparable between methods; full_mi and full_corr are evaluated
by SimpleITK on every mask voxel for every transform, so they are (lower = better for both).

ANTs runs in Linux (Smart App Control blocks its DLL on this Windows machine); environment used:
WSL Ubuntu-24.04, ~/.venvs/skullreg (antspyx 0.6.3, SimpleITK 2.5.3).

Usage (all arguments required):
  python -I skull_reg_methods_qc.py --analysis-dir D --avatar-src D --files-dir D --ref-key K --out-dir D
      --threads N --cases control|sessions|mask --keys K [K ...] --methods M [M ...]
      (--keys is ignored for control: pass the reference)

--cases mask: sensitivity of the sitk_mi fits to the head-mask threshold and smoothing that bound the skull cap
shell of the reference (MASK_VARIANTS).
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

SEEDS = (1, 2, 3)
METHODS = ("sitk_mi", "sitk_corr", "ants_mi", "ants_cc")
MODELS = ("similarity", "affine")
CONTROL_CASES = (("control_iso+1%", (1.01, 1.01, 1.01)), ("control_aniso", (1.02, 1.00, 0.985)))
COLORS = {"similarity": "#00e5ff", "affine": "#ffd60a"}


def flatten(T):
    """Any linear SimpleITK transform (also composite) as one AffineTransform, from the images of four points."""
    b = np.array(T.TransformPoint((0.0, 0.0, 0.0)))
    A = np.column_stack([(np.array(T.TransformPoint(tuple(100.0 * e))) - b) / 100.0 for e in np.eye(3)])
    out = sitk.AffineTransform(3)
    out.SetMatrix([float(v) for v in A.ravel()])
    out.SetTranslation([float(v) for v in b])
    return out


def matrix(T):
    return np.reshape(T.GetMatrix(), (3, 3))


def sitk_method(metric):
    R = sitk.ImageRegistrationMethod()
    if metric == "mi":
        R.SetMetricAsMattesMutualInformation(50)
    elif metric == "corr":
        R.SetMetricAsCorrelation()
    else:
        raise ValueError(metric)
    R.SetInterpolator(sitk.sitkLinear)
    return R


def fit_sitk(f, m, mask, T0, metric, model, seed):
    init = sitk.Similarity3DTransform() if model == "similarity" else sitk.AffineTransform(3)
    init.SetCenter(T0.GetCenter())
    init.SetMatrix(T0.GetMatrix())
    init.SetTranslation(T0.GetTranslation())
    R = sitk_method(metric)
    R.SetMetricFixedMask(mask)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, seed=seed)
    R.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-5, 200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(f, m)
    return flatten(out), float(R.GetMetricValue())


def fit_ants(paths, tmp, metric, model, seed):
    """One antsRegistration stage, every option given. paths: fixed, moving, mask, rigid start (ITK files)."""
    from ants.internal import get_lib_fn
    f, m, mask, init = paths
    spec = {"mi": f"MI[{f},{m},1,50,Random,0.2]", "cc": f"CC[{f},{m},1,4,Random,0.2]"}[metric]
    prefix = str(Path(tmp) / f"{metric}_{model}_{seed}_")
    out = Path(prefix + "Composite.h5")
    out.unlink(missing_ok=True)
    args = ["--dimensionality", "3", "--float", "0", "--interpolation", "Linear", "--use-histogram-matching", "0",
            "--random-seed", str(seed), "--collapse-output-transforms", "0", "--write-composite-transform", "1",
            "--initial-moving-transform", init,
            "--transform", {"similarity": "Similarity[0.1]", "affine": "Affine[0.1]"}[model],
            "--metric", spec, "--convergence", "[200x200,1e-6,10]", "--shrink-factors", "2x1",
            "--smoothing-sigmas", "1x0vox", "--masks", f"[{mask},NULL]", "--output", f"[{prefix}]", "--verbose", "1"]
    log = Path(prefix + "log.txt")
    saved = os.dup(1)
    with open(log, "w") as fh:          # ANTs prints from C++: redirect the file descriptor, not sys.stdout
        sys.stdout.flush()
        os.dup2(fh.fileno(), 1)
        try:
            code = get_lib_fn("antsRegistration")(args)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
    if code != 0 or not out.exists():
        raise RuntimeError(f"antsRegistration exit {code}: {log.read_text()[-600:]}")
    # last optimiser line: "<n>DIAGNOSTIC, iteration, metricValue, ..."
    vals = [ln.split(",")[2] for ln in log.read_text().splitlines()
            if "DIAGNOSTIC," in ln and not ln.startswith("XXDIAGNOSTIC")]
    if not vals:
        raise RuntimeError("no metric lines in the ANTs log")
    return flatten(sitk.ReadTransform(str(out))), float(vals[-1])


def full_metrics(f, m, mask, T):
    out = {}
    for name in ("mi", "corr"):
        R = sitk_method(name)
        R.SetMetricFixedMask(mask)
        R.SetMetricSamplingStrategy(R.NONE)
        R.SetInitialTransform(T, inPlace=False)
        out[f"full_{name}"] = float(R.MetricEvaluate(f, m))
    return out


def surface(mask):
    return mask ^ ndi.binary_erosion(mask)


def cap_surface_mm(sb, f, m, T, r_dist, cap, vox):
    mv = sitk.GetArrayFromImage(sitk.Resample(m, f, T, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
    return float(r_dist[surface(sb.head_mask(mv, vox)) & cap].mean())


def qc_sheet(m, mask, vox, tr, rigid, methods, title, rows_text, path):
    """Reference shell warped onto the moving scan (its own grid), three planes plus a zoom, one row per method."""
    img = sitk.GetArrayFromImage(m).transpose(2, 1, 0)
    img = img / np.percentile(img, 99.5)

    def warp(T):
        soft = sitk.Resample(sitk.Cast(mask, sitk.sitkFloat32), m, T.GetInverse(), sitk.sitkLinear, 0.0)   # smooth contours
        return sitk.GetArrayFromImage(soft).transpose(2, 1, 0)

    w = {k: warp(T) for k, T in tr.items()}
    w0 = warp(rigid)
    ci, cj, ck = (int(round(v)) for v in np.mean(np.nonzero(w[(methods[0], "similarity")] > 0.5), axis=1))
    planes = [("axial", lambda a: np.rot90(a[:, cj, :])), ("coronal", lambda a: a[:, :, ck].T),
              ("sagittal", lambda a: a[ci, :, :])]
    sag = w[(methods[0], "similarity")][ci] > 0.5
    top, col = int(np.nonzero(sag)[0].min()), int(round(np.nonzero(sag)[1].mean()))
    half = int(round(25 / vox[0]))
    zoom = (slice(max(top - half // 2, 0), top + half), slice(col - half, col + half))
    def box(cut, pad=int(round(12 / vox[0]))):
        yy, xx = np.nonzero(cut(w[(methods[0], "similarity")]) > 0.5)
        return slice(max(yy.min() - pad, 0), yy.max() + pad), slice(max(xx.min() - pad, 0), xx.max() + pad)

    planes = [(n, (lambda a, c=c, b=box(c): c(a)[b])) for n, c in planes]
    fig, ax = plt.subplots(len(methods), 4, figsize=(18, 5.0 * len(methods)), squeeze=False)
    for i, meth in enumerate(methods):
        for j, (name, cut) in enumerate(planes + [("sagittal zoom, top of head", None)]):
            c = cut if cut else (lambda a: a[ci, :, :][zoom])
            a = ax[i, j]
            a.imshow(c(img), cmap="gray", vmin=0, vmax=1, interpolation="nearest" if cut is None else "antialiased")
            if cut is None:
                a.contour(c(w0), levels=[0.5], colors="#ff4d6d", linewidths=0.8, linestyles="dotted")
            for model in MODELS:
                a.contour(c(w[(meth, model)]), levels=[0.5], colors=COLORS[model], linewidths=0.9 if cut is None else 0.6)
            a.set_title(f"{meth}: {name}", fontsize=10)
            a.axis("off")
        ax[i, 0].text(0.0, -0.02, rows_text[meth], transform=ax[i, 0].transAxes, fontsize=10, va="top", family="monospace")
    fig.suptitle(title + "\ngrey = this scan; lines = reference skull cap shell warped onto it: cyan similarity, "
                         "yellow affine, red dotted (zoom only) rigid start", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    fig.savefig(path, dpi=75)
    plt.close(fig)


# (name, head-mask threshold as a fraction of p99, Gaussian smoothing in mm); the first is the current estimator
MASK_VARIANTS = (("thr0.15_s1.0", 0.15, 1.0), ("thr0.10_s1.0", 0.10, 1.0), ("thr0.15_s0.5", 0.15, 0.5),
                 ("thr0.15_s1.5", 0.15, 1.5))


def shell_variant(sb, img, brain, vox, thr, sigma_mm):
    """simon_bone_vs_brain.shell_mask with the head-mask threshold and smoothing given instead of fixed."""
    m = ndi.binary_fill_holes(ndi.gaussian_filter(img, sigma_mm / vox[0]) > thr * np.percentile(img, 99))
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("empty head mask")
    head = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    dist = ndi.distance_transform_edt(~brain, sampling=vox)
    shell = head & (dist > sb.BRAIN_MARGIN_MM) & (dist <= sb.SHELL_REACH_MM)
    shell[:, int(np.round(np.mean(np.nonzero(brain)[1]))):, :] = False
    return shell


def run_mask(o, sb, sa, out):
    """Baseline method only (sitk_mi): rigid start, similarity and affine repeated with each mask variant."""
    tsv = out / "mask.tsv"
    if tsv.exists():
        raise SystemExit(f"{tsv} exists; use a new output folder")
    ad, f, base_mask, r_img, vox, base_shell = sa.setup(o.files_dir, o.avatar_src, o.ref_key)
    f = sitk.Cast(f, sitk.sitkFloat32)
    brain = sb.load(o.files_dir, o.ref_key)[1] > 0
    shells = {n: shell_variant(sb, r_img, brain, vox, t, s) for n, t, s in MASK_VARIANTS}
    if not np.array_equal(shells["thr0.15_s1.0"], base_shell):
        raise AssertionError("the baseline variant does not reproduce simon_bone_vs_brain.shell_mask")
    sizes = {n: float(s.sum() * np.prod(vox) / 1000) for n, s in shells.items()}
    print("shell volume, ml:", {n: round(v, 1) for n, v in sizes.items()}, flush=True)
    xm = int(np.round(np.mean(np.nonzero(base_shell)[0])))
    fig, ax = plt.subplots(1, len(shells), figsize=(5 * len(shells), 5.5))
    for a, (n, s) in zip(ax, shells.items()):
        a.imshow(r_img[xm] / np.percentile(r_img, 99.5), cmap="gray", vmin=0, vmax=1)
        a.contour(s[xm], levels=[0.5], colors="#ffd60a", linewidths=0.6)
        diff = int((s != base_shell).sum())
        a.set_title(f"{n}: {sizes[n]:.0f} ml, {diff} voxels differ from current", fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "qc_mask_variants_reference.png", dpi=110)
    plt.close(fig)
    t0, done, total = time.time(), 0, len(o.keys) * len(shells)
    for key in o.keys:
        m_img, _, m_vox = sb.load(o.files_dir, key)
        m = sitk.Cast(sb.to_sitk(m_img, m_vox), sitk.sitkFloat32)
        for name, s in shells.items():
            mask = sitk.Cast(sb.to_sitk(s, vox), sitk.sitkUInt8)
            T0, _ = ad.register(f, m, mask)
            for model in MODELS:
                fits = [fit_sitk(f, m, mask, T0, "mi", model, seed) for seed in SEEDS]
                dets = [float(np.linalg.det(matrix(T))) for T, _ in fits]
                M = matrix(fits[int(np.argsort(dets)[1])][0])
                ax_ = np.linalg.norm(M, axis=0)
                rec = dict(case=key, variant=name, model=model, scale=float(np.cbrt(np.linalg.det(M))), sx_lr=ax_[0],
                           sy_si=ax_[1], sz_ap=ax_[2], det_range_3_seeds=max(dets) - min(dets), shell_ml=sizes[name])
                pd.DataFrame([rec]).to_csv(tsv, sep="\t", index=False, float_format="%.5f", mode="a",
                                           header=not tsv.exists())
            done += 1
            el = time.time() - t0
            print(f"{done}/{total} {key} {name} | ETA {el / done * (total - done) / 60:.0f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    for a in ("--analysis-dir", "--avatar-src", "--files-dir", "--ref-key", "--out-dir", "--cases"):
        p.add_argument(a, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", required=True, choices=METHODS)
    o = p.parse_args()
    if o.cases not in ("control", "sessions", "mask"):
        raise ValueError("--cases must be control, sessions or mask")
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(o.threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(o.threads)
    sys.path.insert(0, o.analysis_dir)
    import simon_bone_affine as sa
    import simon_bone_vs_brain as sb

    out = Path(o.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if o.cases == "mask":
        run_mask(o, sb, sa, out)
        return
    tsv = out / f"{o.cases}.tsv"
    if tsv.exists():
        raise SystemExit(f"{tsv} exists; use a new output folder")
    ad, f, mask, r_img, vox, _shell = sa.setup(o.files_dir, o.avatar_src, o.ref_key)
    f = sitk.Cast(f, sitk.sitkFloat32)
    r_head = sb.head_mask(r_img, vox)
    cap = np.zeros_like(r_head)
    cap[:, : int(np.round(np.mean(np.nonzero(r_head)[1]))), :] = True
    r_dist = ndi.distance_transform_edt(~surface(r_head), sampling=vox)

    cases = [c[0] for c in CONTROL_CASES] if o.cases == "control" else o.keys
    tmp = tempfile.mkdtemp(prefix="skullreg_")
    t0, done, total = time.time(), 0, len(cases) * len(o.methods) * len(MODELS)
    for case in cases:
        expected = None
        if o.cases == "control":      # same construction as simon_bone_affine.cmd_control
            sc = dict(CONTROL_CASES)[case]
            c = f.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in f.GetSize()])
            K = sitk.AffineTransform(3)
            K.SetCenter(c)
            K.Scale(sc)
            E = sitk.Euler3DTransform(c, np.radians(2.0), np.radians(-1.5), np.radians(1.0), (1.5, -1.0, 2.0))
            m = sitk.Resample(f, f, sitk.CompositeTransform([K, E]), sitk.sitkBSpline, 0.0)
            m = sitk.Clamp(m, sitk.sitkFloat32, 0.0, float(r_img.max()))
            m_vox, expected = vox, 1.0 / np.array(sc)
        else:
            m_img, _, m_vox = sb.load(o.files_dir, case)
            m = sitk.Cast(sb.to_sitk(m_img, m_vox), sitk.sitkFloat32)
        T0, rigid_metric = ad.register(f, m, mask)
        init = sitk.AffineTransform(3)
        init.SetCenter(T0.GetCenter())
        init.SetMatrix(T0.GetMatrix())
        init.SetTranslation(T0.GetTranslation())
        paths = [str(Path(tmp) / n) for n in ("fixed.nii", "moving.nii", "mask.nii", "init.mat")]
        sitk.WriteImage(f, paths[0])
        sitk.WriteImage(m, paths[1])
        sitk.WriteImage(mask, paths[2])
        sitk.WriteTransform(init, paths[3])
        base = dict(case=case, rigid_start=ad.register.last["start"], rigid_metric=rigid_metric)
        rows = [dict(base, method="rigid_start", model="rigid", scale=1.0, **full_metrics(f, m, mask, init),
                     cap_surface_mm=cap_surface_mm(sb, f, m, init, r_dist, cap, vox))]
        transforms, text = {}, {}
        for meth in o.methods:
            tool, metric = meth.split("_")
            for model in MODELS:
                t1 = time.time()
                if tool == "sitk":
                    fits = [fit_sitk(f, m, mask, T0, metric, model, s) for s in SEEDS]
                else:
                    fits = [fit_ants(paths, tmp, metric, model, s) for s in SEEDS]
                dets = [float(np.linalg.det(matrix(T))) for T, _ in fits]
                T, own = fits[int(np.argsort(dets)[1])]
                M = matrix(T)
                ax = np.linalg.norm(M, axis=0)
                cos = (M / ax).T @ (M / ax)
                rec = dict(base, method=meth, model=model, scale=float(np.cbrt(np.linalg.det(M))), sx_lr=ax[0],
                           sy_si=ax[1], sz_ap=ax[2], max_shear_cos=float(np.abs(cos - np.diag(np.diag(cos))).max()),
                           det_range_3_seeds=max(dets) - min(dets), own_metric=own, **full_metrics(f, m, mask, T),
                           cap_surface_mm=cap_surface_mm(sb, f, m, T, r_dist, cap, vox),
                           matrix=" ".join(f"{v:.7f}" for v in M.ravel()),
                           offset=" ".join(f"{v:.5f}" for v in T.GetTranslation()))
                if expected is not None:
                    want = float(np.cbrt(np.prod(expected)))
                    rec.update(expected_scale=want, scale_error_pct=100 * (rec["scale"] / want - 1),
                               expected_axes="/".join(f"{v:.4f}" for v in expected))
                rows.append(rec)
                transforms[(meth, model)] = T
                done += 1
                el = time.time() - t0
                print(f"{done}/{total} {case} {meth} {model} scale {rec['scale']:.5f} axes {ax[0]:.4f}/{ax[1]:.4f}/"
                      f"{ax[2]:.4f} range {rec['det_range_3_seeds']:.4f} surf {rec['cap_surface_mm']:.2f} mm "
                      f"| {time.time() - t1:.0f}s, ETA {el / done * (total - done) / 60:.0f} min", flush=True)
            s, a = rows[-2], rows[-1]
            text[meth] = (f"similarity: scale {s['scale']:.4f}, surface {s['cap_surface_mm']:.2f} mm\n"
                          f"affine:     scale {a['scale']:.4f}, axes {a['sx_lr']:.3f}/{a['sy_si']:.3f}/{a['sz_ap']:.3f},"
                          f" surface {a['cap_surface_mm']:.2f} mm")
        pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(tsv, sep="\t", index=False, float_format="%.5f",
                                                           mode="a", header=not tsv.exists())
        qc_sheet(m, mask, m_vox, transforms, init, o.methods, f"{case} against reference {o.ref_key}", text,
                 out / f"qc_{case.replace('%', 'pct').replace('+', 'p')}.png")


COLUMNS = ["case", "method", "model", "scale", "sx_lr", "sy_si", "sz_ap", "max_shear_cos", "det_range_3_seeds",
           "own_metric", "full_mi", "full_corr", "cap_surface_mm", "rigid_start", "rigid_metric", "expected_scale",
           "scale_error_pct", "expected_axes", "matrix", "offset"]

if __name__ == "__main__":
    main()
