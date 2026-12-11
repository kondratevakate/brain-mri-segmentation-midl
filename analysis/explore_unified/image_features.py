"""Image-level physical features per scan, on the NATIVE image (not the uint8 conformed orig.mgz).

Exploratory, separate from the paper. For each scan:
- native image: FastSurfer mri/orig/001.mgz when kept, else the raw BIDS NIfTI;
- tissue masks: FastSurfer aparc.DKTatlas+aseg.deep.mgz resampled (nearest) onto the native grid;
- head / air masks: from the native intensities (Otsu threshold, largest component, hole fill, dilation).

Features (MRIQC-style names where the definition follows MRIQC 0.16 so they can be validated against MR-ART's
shipped MRIQC JSONs; differences: no INU correction, FastSurfer labels instead of FSL FAST, our air mask):
  snr_wm, snr_gm      mean / sd inside the eroded tissue mask
  snrd_wm             Dietrich SNR: mean_wm / (sigma_air * sqrt(2/(4-pi)))^-1 ... see snr_dietrich()
  cnr                 |mu_gm - mu_wm| / sqrt(sd_air^2 + sd_gm^2 + sd_wm^2)
  cjv                 (sd_wm + sd_gm) / |mu_wm - mu_gm|
  efc                 entropy focus criterion (MRIQC normalisation)
  fber                median(fg^2) / median(bg^2), bg = air voxels with nonzero value
  wm2max              median_wm / p99.95(head)
  sigma_rayleigh      noise sigma from the air second moment, Rayleigh model: sqrt(mean(bg^2)/2)
  sigma_mad           noise sigma from the air median, Rayleigh model: median / sqrt(2 ln 2)
  zero_frac_air       fraction of exact zeros in the air mask (defacing, padding, vendor masking)
  fwhm_x/y/z_mm       smoothness from first differences inside the brain (AFNI 3dFWHMx classic formula)
  inu_range           p95/p5 of a Gaussian-smoothed (sigma 15 mm) WM intensity field (bias-field proxy)
  hf_power_frac       3D power above half Nyquist / total, Hann-windowed head (resolution + noise proxy)
  spec_slope          slope of log radial power vs log k between 0.1 and 0.4 of Nyquist
  spec_knee_frac      lowest k (fraction of Nyquist) where radial power drops to 2x the noise floor
  gm_wm_contrast      (mu_wm - mu_gm) / (mu_wm + mu_gm)
  csf_wm_contrast     (mu_wm - mu_csf) / (mu_wm + mu_csf), CSF = lateral ventricles

Restricted data: this script is not to be run on SRPBS from an agent prompt with printing; it prints only
aggregate counts and the dataset name. QC sheets go to the private data folder, never git.

usage:
    python -I image_features.py --manifest manifest.tsv --out <new folder> [--qc]
manifest columns: dataset, scan_key, native, labels
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

DIETRICH = np.sqrt(2.0 / (4.0 - np.pi))
WM, GM_RIBBON, VENT = [2, 41], [3, 42], [4, 43]


def otsu(x: np.ndarray, bins: int = 256) -> float:
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def head_mask(img: np.ndarray) -> np.ndarray:
    x = img[img > 0]
    hi = np.percentile(x, 99.5)
    t = otsu(np.clip(x, 0, hi))
    m = img > 0.5 * t  # half Otsu: keeps dark scalp/skull edge inside the head
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("empty head mask")
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_closing(m, iterations=3)
    m = np.stack([ndi.binary_fill_holes(m[:, :, k]) for k in range(m.shape[2])], axis=2)
    return ndi.binary_fill_holes(m)


def fwhm_1st_diff(img: np.ndarray, mask: np.ndarray, vox: list[float]) -> list[float]:
    """Classic 3dFWHMx: FWHM = vox * sqrt(-2 ln2 / ln(1 - var(d) / (2 var(x))))."""
    v = float(np.var(img[mask]))
    out = []
    for ax in range(3):
        d = np.diff(img, axis=ax)
        m = mask.take(range(d.shape[ax]), axis=ax) & np.roll(mask, -1, axis=ax).take(range(d.shape[ax]), axis=ax)
        r = 1.0 - float(np.var(d[m])) / (2.0 * v)
        out.append(float(vox[ax] * np.sqrt(-2 * np.log(2) / np.log(r))) if 0 < r < 1 else np.nan)
    return out


def masked_gauss(img: np.ndarray, mask: np.ndarray, sigma_vox: list[float]) -> np.ndarray:
    num = ndi.gaussian_filter(np.where(mask, img, 0.0), sigma_vox)
    den = ndi.gaussian_filter(mask.astype(np.float32), sigma_vox)
    return np.where(den > 0.2, num / np.maximum(den, 1e-6), np.nan)


def spectrum(img: np.ndarray, head: np.ndarray, vox: list[float]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Radial power spectrum of the Hann-windowed volume (whole FOV; air included so the noise floor shows)."""
    w = np.ones(img.shape, np.float32)
    for ax, n in enumerate(img.shape):
        s = [1, 1, 1]
        s[ax] = n
        w = w * np.hanning(n).astype(np.float32).reshape(s)
    x = (img - img[head].mean()) * w
    P = np.abs(np.fft.fftn(x.astype(np.float32))) ** 2
    ks = [np.fft.fftfreq(n, d=v) for n, v in zip(img.shape, vox)]  # cycles / mm
    nyq = [0.5 / v for v in vox]
    kx, ky, kz = np.meshgrid(*(k / q for k, q in zip(ks, nyq)), indexing="ij")  # fraction of own-axis Nyquist
    kr = np.sqrt((kx ** 2 + ky ** 2 + kz ** 2) / 3.0)
    edges = np.linspace(0, 1, 51)
    idx = np.digitize(kr.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < 50)
    rad = np.bincount(idx[ok], weights=P.ravel()[ok], minlength=50) / np.maximum(np.bincount(idx[ok], minlength=50), 1)
    kc = (edges[:-1] + edges[1:]) / 2
    total = float(P[kr <= 1].sum())
    hf = float(P[(kr > 0.5) & (kr <= 1)].sum()) / total
    sel = (kc >= 0.1) & (kc <= 0.4) & (rad > 0)
    slope = float(np.polyfit(np.log(kc[sel]), np.log(rad[sel]), 1)[0])
    floor = float(np.median(rad[kc > 0.8]))
    above = np.nonzero(rad < 2 * floor)[0]
    knee = float(kc[above[0]]) if len(above) else np.nan
    return {"hf_power_frac": hf, "spec_slope": slope, "spec_knee_frac": knee}, kc, rad


def features(native: Path, labels: Path) -> tuple[dict, dict]:
    ni = nib.load(str(native))
    img = np.asarray(ni.dataobj, dtype=np.float32)
    if img.ndim == 4:
        img = img[..., 0]
    vox = [float(z) for z in ni.header.get_zooms()[:3]]
    lab_img = nib.load(str(labels))
    lab = np.asarray(resample_from_to(lab_img, (img.shape, ni.affine), order=0).dataobj).astype(np.int32)
    head = head_mask(img)
    brain = lab > 0
    air = ~ndi.binary_dilation(head, iterations=max(1, int(round(5 / min(vox)))))
    wm = ndi.binary_erosion(np.isin(lab, WM))
    gm = np.isin(lab, GM_RIBBON) | ((lab >= 1000) & (lab < 3000))
    csf = np.isin(lab, VENT)
    if wm.sum() < 1000 or gm.sum() < 1000:
        raise ValueError("tissue masks too small after resampling")
    bg_all = img[air]
    bg = bg_all[bg_all > 0]
    mu = {k: float(np.mean(img[m])) for k, m in (("wm", wm), ("gm", gm), ("csf", csf))}
    sd = {k: float(np.std(img[m])) for k, m in (("wm", wm), ("gm", gm), ("csf", csf))}
    sd_air = float(np.std(bg_all))
    f = {
        "native_dtype": str(ni.get_data_dtype()), "native_max": float(img.max()),
        "n_air": int(air.sum()), "zero_frac_air": float(np.mean(bg_all == 0)),
        "sigma_rayleigh": float(np.sqrt(np.mean(bg.astype(np.float64) ** 2) / 2)) if len(bg) else np.nan,
        "sigma_mad": float(np.median(bg) / np.sqrt(2 * np.log(2))) if len(bg) else np.nan,
        "sd_air": sd_air,
        "mu_wm": mu["wm"], "mu_gm": mu["gm"], "mu_csf": mu["csf"],
        "snr_wm": mu["wm"] / sd["wm"], "snr_gm": mu["gm"] / sd["gm"],
        "snrd_wm": mu["wm"] / (DIETRICH * sd_air) if sd_air > 0 else np.nan,
        "cnr": abs(mu["gm"] - mu["wm"]) / np.sqrt(sd_air ** 2 + sd["gm"] ** 2 + sd["wm"] ** 2),
        "cjv": (sd["wm"] + sd["gm"]) / abs(mu["wm"] - mu["gm"]),
        "gm_wm_contrast": (mu["wm"] - mu["gm"]) / (mu["wm"] + mu["gm"]),
        "csf_wm_contrast": (mu["wm"] - mu["csf"]) / (mu["wm"] + mu["csf"]),
        "wm2max": float(np.median(img[wm]) / np.percentile(img[head], 99.95)),
        "fber": float(np.median(img[head] ** 2) / np.median(bg.astype(np.float64) ** 2)) if len(bg) else np.nan,
    }
    # EFC, MRIQC normalisation
    n = img.size
    efc_max = 1.0 * n * (1.0 / np.sqrt(n)) * np.log(1.0 / np.sqrt(n))
    b_max = np.sqrt((img.astype(np.float64) ** 2).sum())
    p = img[img > 0] / b_max
    f["efc"] = float((1.0 / efc_max) * np.sum(p * np.log(p)))
    f.update(dict(zip(("fwhm_x_mm", "fwhm_y_mm", "fwhm_z_mm"), fwhm_1st_diff(img, brain, vox))))
    f["fwhm_avg_mm"] = float(np.nanmean([f["fwhm_x_mm"], f["fwhm_y_mm"], f["fwhm_z_mm"]]))
    sm = masked_gauss(img, np.isin(lab, WM), [15 / v for v in vox])
    wv = sm[np.isin(lab, WM) & np.isfinite(sm)]
    f["inu_range"] = float(np.percentile(wv, 95) / np.percentile(wv, 5))
    sp, kc, rad = spectrum(img, head, vox)
    f.update(sp)
    qc = {"img": img, "lab": lab, "head": head, "air": air, "wm": wm, "gm": gm, "csf": csf, "kc": kc, "rad": rad,
          "vox": vox}
    return f, qc


def qc_row(axs, qc: dict, title: str) -> None:
    img, z = qc["img"], None
    # slice through the brain centre along the third array axis
    zz = np.nonzero(qc["wm"].any(axis=(0, 1)))[0]
    z = int(zz[len(zz) // 2])
    sl = img[:, :, z].T
    v = np.percentile(img[qc["head"]], 99.5)
    axs[0].imshow(sl, cmap="gray", vmin=0, vmax=v, origin="lower")
    for m, c in (("wm", "#2a9d8f"), ("gm", "#e9c46a"), ("csf", "#e76f51")):
        axs[0].contour(qc[m][:, :, z].T, levels=[0.5], colors=c, linewidths=0.4)
    axs[0].set_title(title, fontsize=7)
    axs[1].imshow(sl, cmap="gray", vmin=0, vmax=v * 0.05, origin="lower")  # noise window
    axs[1].contour(qc["air"][:, :, z].T, levels=[0.5], colors="#00b4d8", linewidths=0.5)
    axs[1].set_title("x20 gain; cyan = air mask edge", fontsize=7)
    axs[2].semilogy(qc["kc"], qc["rad"], lw=1)
    axs[2].set_xlabel("k / Nyquist", fontsize=7)
    axs[2].set_title("radial power spectrum", fontsize=7)
    for a in axs[:2]:
        a.axis("off")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qc", action="store_true", help="draw a QC sheet (never for restricted datasets)")
    a = p.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001
        print("could not set idle priority", flush=True)
    if (a.out / "image_features.tsv").exists():
        sys.exit("output exists; write to a new folder")
    a.out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(a.manifest, sep="\t")
    restricted = man.dataset.eq("SRPBS").any()
    if restricted and a.qc:
        sys.exit("no QC sheets for SRPBS")
    rows, qcs, n_err = [], [], 0
    t0 = time.time()
    for i, r in enumerate(man.itertuples(), 1):
        try:
            f, qc = features(Path(r.native), Path(r.labels))
            rows.append({"dataset": r.dataset, "scan_key": r.scan_key, "native_path": r.native, **f, "error": ""})
            if a.qc:
                qcs.append((f"{r.dataset} {r.scan_key}", qc))
        except Exception as e:  # noqa: BLE001 - recorded per scan, message only for non-restricted data
            n_err += 1
            msg = type(e).__name__ if r.dataset == "SRPBS" else f"{type(e).__name__}: {e}"
            rows.append({"dataset": r.dataset, "scan_key": r.scan_key, "error": msg})
        if i % 25 == 0 or i == len(man):
            el = time.time() - t0
            print(f"{i}/{len(man)} done, {n_err} errors, {el / i:.1f} s/scan, ETA {el / i * (len(man) - i) / 60:.0f} min",
                  flush=True)
            pd.DataFrame(rows).to_csv(a.out / "image_features.partial.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(a.out / "image_features.tsv", sep="\t", index=False)
    (a.out / "image_features.partial.tsv").unlink(missing_ok=True)
    if qcs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(qcs), 3, figsize=(10, 3.2 * len(qcs)))
        axs = np.atleast_2d(axs)
        for k, (t, qc) in enumerate(qcs):
            qc_row(axs[k], qc, t)
        fig.tight_layout()
        fig.savefig(a.out / "qc_sheet.png", dpi=110)
    print(f"wrote {len(rows)} rows, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
