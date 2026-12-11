"""Expanded per-scan feature set (v2) for the exploratory unified-morphometry study. Separate from the paper.

v1 (image_features.py) is kept unchanged; v2 recomputes the v1 features (same code path, same names) and adds
families that were proposed for the feature catalog (FEATURE_CATALOG.md, explore 4, 2026-12-11):

  noise       distribution shape of the background (moment ratio, effective channel count, KS to Rayleigh),
              in-tissue noise (Immerkaer Laplacian estimator), spatial non-stationarity, noise autocorrelation per axis
  contrast    boundary GM/WM contrast (global and per lobe), local contrast / CNR / ambiguous-boundary fraction
              around subcortical structures, intensity percentiles relative to WM, histogram overlap
  inu         low-order polynomial bias field fitted to log WM intensity (replaces v1 inu_range, which MRIQC did
              not validate): range, linear and quadratic terms per world axis, centre brightening, residual CoV
  sharpness   edge-spread sigma at the WM/GM interface (global and per axis) and at the head/air edge,
              per-axis spectra (high-frequency fraction, spectral cliff), k-space corner ratio, Laplacian variance
  artifacts   QI1-like artefactual background fraction, ghost bands per axis, near-head air excess,
              ventricle-edge undershoot (ringing vs blur), background spectral peak, wrap-around
  geometry    FOV coverage (neck, crown margin, border contact), defacing proxies, pose (yaw/roll/pitch),
              brain centroid distance from the scanner origin (isocentre proxy for gradient non-linearity)
  quantization unique values, integer valued, histogram comb fraction, header scaling
  segmentation  on the label's own grid: partial-volume fraction, surface/volume, fragmentation, L/R asymmetry
              per structure, Euler characteristic of cerebral WM; atrophy proxies (parenchymal fraction, sulcal
              CSF fraction, ventricle/brain, inferior-lateral-ventricle/hippocampus)
  sidecar     ImageType flags (ND = no gradient distortion correction, NORM = prescan normalise, DIS2D/DIS3D),
              TxRefAmp, receive coil elements, phase FOV, partial Fourier, acceleration, bandwidth, time of day,
              true B0 from the imaging frequency, conversion software

Every feature is computed on the native image (FastSurfer mri/orig/001.mgz when kept, else raw NIfTI) with
FastSurfer aparc.DKTatlas+aseg.deep.mgz labels. Restricted data: never run with --qc on SRPBS, and the script prints
only counts and dataset names.

usage:
    python -I image_features_v2.py --manifest manifest.tsv --out <new folder> [--qc] [--shard i/n]
manifest columns: dataset, scan_key, native, labels, sidecar (sidecar may be empty)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi
from scipy import special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_features as v1  # noqa: E402  v1 helpers and features, unchanged

# FreeSurfer LUT ids (aseg part of aparc.DKTatlas+aseg)
STRUCT = {
    "hippocampus": (17, 53), "amygdala": (18, 54), "thalamus": (10, 49), "caudate": (11, 50),
    "putamen": (12, 51), "pallidum": (13, 52), "lat_vent": (4, 43),
}
CSF_LIKE = [4, 5, 14, 15, 24, 31, 43, 44, 63, 72]
WM_IDS = (2, 41)
LOBES = {  # DKT cortical label suffixes (lh = 1000 + s, rh = 2000 + s)
    "frontal": [3, 12, 14, 17, 18, 19, 20, 24, 27, 28],
    "parietal": [8, 22, 25, 29, 31],
    "temporal": [6, 7, 9, 15, 16, 30, 34],
    "occipital": [5, 11, 13, 21],
}
SQ2PI = math.sqrt(2 * math.pi)


# ----------------------------------------------------------------------------------------------- helpers
def world_axes(aff: np.ndarray) -> tuple[list[int], list[int]]:
    """For each array axis: index of the dominant world (RAS) axis and its sign."""
    w = [int(np.argmax(np.abs(aff[:3, j]))) for j in range(3)]
    s = [int(np.sign(aff[w[j], j])) for j in range(3)]
    return w, s


def to_world(aff: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    return ijk @ aff[:3, :3].T + aff[:3, 3]


def shell_in(m: np.ndarray) -> np.ndarray:
    return m & ~ndi.binary_erosion(m)


def shell_out(m: np.ndarray) -> np.ndarray:
    return ndi.binary_dilation(m) & ~m


def chi_moment_ratio(L: np.ndarray) -> np.ndarray:
    """E[M]^2 / E[M^2] of a central chi magnitude with 2L degrees of freedom (L = 1: Rayleigh, pi/4)."""
    return np.exp(2 * (special.gammaln(L + 0.5) - special.gammaln(L))) / L


_L_GRID = np.linspace(1.0, 64.0, 2000)
_R_GRID = chi_moment_ratio(_L_GRID)


def immerkaer_sigma(img: np.ndarray, mask: np.ndarray) -> float:
    """Immerkaer (1996) Laplacian-difference noise estimator, 2D kernel applied slice-wise along array axis 2."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)[:, :, None]
    c = ndi.convolve(img, k, mode="nearest")
    inner = ndi.binary_erosion(mask, structure=np.ones((3, 3, 1), bool))
    if inner.sum() < 500:
        return np.nan
    return float(math.sqrt(math.pi / 2) / 6.0 * np.mean(np.abs(c[inner])))


def lag1_corr(img: np.ndarray, mask: np.ndarray, ax: int) -> float:
    n = img.shape[ax]
    a = img.take(range(n - 1), axis=ax)
    b = img.take(range(1, n), axis=ax)
    m = mask.take(range(n - 1), axis=ax) & mask.take(range(1, n), axis=ax)
    if m.sum() < 1000:
        return np.nan
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    sx, sy = x.std(), y.std()
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)) if sx > 0 and sy > 0 else np.nan


def legendre_design(xyz: np.ndarray, deg: int = 2) -> tuple[np.ndarray, list[str]]:
    cols, names = [np.ones(len(xyz))], ["1"]
    for a, nm in enumerate("xyz"):
        cols.append(xyz[:, a]); names.append(nm)
        if deg >= 2:
            cols.append(1.5 * xyz[:, a] ** 2 - 0.5); names.append(nm + "2")
    if deg >= 2:
        for a, b in ((0, 1), (0, 2), (1, 2)):
            cols.append(xyz[:, a] * xyz[:, b]); names.append("xyz"[a] + "xyz"[b])
    return np.stack(cols, 1), names


def parse_sidecar(path: str | float) -> dict:
    out: dict = {}
    if not isinstance(path, str) or not path or not Path(path).exists():
        return {"sc_present": 0}
    try:
        j = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"sc_present": 0}
    out["sc_present"] = 1
    it = [str(x).upper() for x in j.get("ImageType", [])] if isinstance(j.get("ImageType"), list) else []
    out["sc_has_imagetype"] = int(bool(it))
    out["sc_imgtype_ND"] = int("ND" in it) if it else np.nan  # Siemens: no distortion correction
    out["sc_imgtype_DIS"] = int(any(x in it for x in ("DIS2D", "DIS3D"))) if it else np.nan
    out["sc_imgtype_NORM"] = int("NORM" in it) if it else np.nan
    for k, nm in (("TxRefAmp", "sc_txrefamp"), ("PercentPhaseFOV", "sc_pct_phase_fov"),
                  ("PercentSampling", "sc_pct_sampling"), ("PartialFourier", "sc_partial_fourier"),
                  ("ParallelReductionFactorInPlane", "sc_accel_inplane"), ("PixelBandwidth", "sc_pixel_bw"),
                  ("DwellTime", "sc_dwell_s"), ("SAR", "sc_sar"), ("ImagingFrequency", "sc_imaging_freq_mhz"),
                  ("AcquisitionMatrixPE", "sc_acq_matrix_pe"), ("ReconMatrixPE", "sc_recon_matrix_pe")):
        v = j.get(k)
        try:
            out[nm] = float(v) if v is not None else np.nan
        except (TypeError, ValueError):
            out[nm] = np.nan
    f = out.get("sc_imaging_freq_mhz", np.nan)
    out["sc_b0_true_T"] = f / 42.577478 if np.isfinite(f) else np.nan
    a, r = out.get("sc_acq_matrix_pe", np.nan), out.get("sc_recon_matrix_pe", np.nan)
    out["sc_pe_interp_ratio"] = r / a if np.isfinite(a) and np.isfinite(r) and a > 0 else np.nan
    rc = j.get("ReceiveCoilActiveElements")
    out["sc_coil_element_groups"] = len(str(rc).split(";")) if rc else np.nan
    out["sc_coil_neck_elements_on"] = int(any(s.strip().upper().startswith(("NE", "NC", "SP"))
                                              for s in str(rc).split(";"))) if rc else np.nan
    t = j.get("AcquisitionTime")
    try:
        hh, mm, ss = str(t).split(":")[:3]
        out["sc_time_of_day_h"] = int(hh) + int(mm) / 60 + float(ss) / 3600
    except Exception:  # noqa: BLE001
        out["sc_time_of_day_h"] = np.nan
    pe = j.get("PhaseEncodingDirection") or ""
    out["sc_pe_dir"] = str(pe)
    out["sc_inplane_pe_dicom"] = str(j.get("InPlanePhaseEncodingDirectionDICOM") or "")
    out["sc_conversion_sw"] = str(j.get("ConversionSoftwareVersion") or "")
    return out


# ----------------------------------------------------------------------------------------------- v2 features
def features_v2(native: Path, labels: Path, sidecar: str | float) -> tuple[dict, dict]:
    f, qc = v1.features(native, labels)  # all v1 features (names unchanged)
    img, lab, head, air, wm_e = qc["img"], qc["lab"], qc["head"], qc["air"], qc["wm"]
    vox = qc["vox"]
    ni = nib.load(str(native))
    aff = ni.affine
    wax, wsg = world_axes(aff)
    lab_img = nib.load(str(labels))
    lab0 = np.asarray(lab_img.dataobj).astype(np.int32)  # label grid (conformed)
    lvox = float(np.prod(lab_img.header.get_zooms()[:3]))
    lz = [float(z) for z in lab_img.header.get_zooms()[:3]]

    brain = lab > 0
    wm_full = np.isin(lab, WM_IDS)
    ctx = (lab >= 1000) & (lab < 3000)
    bg_all = img[air]
    bg = bg_all[bg_all > 0].astype(np.float64)

    # ---------------- noise
    if len(bg) > 1000:
        m1, m2 = bg.mean(), np.mean(bg ** 2)
        r = m1 ** 2 / m2
        f["bg_moment_ratio"] = float(r)
        f["bg_L_eff"] = float(np.interp(r, _R_GRID, _L_GRID)) if r >= _R_GRID[0] else np.nan
        f["bg_skew"] = float(stats.skew(bg))
        f["bg_kurt"] = float(stats.kurtosis(bg))
        s = float(np.median(bg) / math.sqrt(2 * math.log(2)))
        sub = bg[:: max(1, len(bg) // 200000)]
        f["bg_ks_rayleigh"] = float(stats.kstest(sub, "rayleigh", args=(0, s)).statistic) if s > 0 else np.nan
        f["sigma_ratio_mean_median"] = f["sigma_rayleigh"] / f["sigma_mad"] if f["sigma_mad"] > 0 else np.nan
    else:
        for k in ("bg_moment_ratio", "bg_L_eff", "bg_skew", "bg_kurt", "bg_ks_rayleigh", "sigma_ratio_mean_median"):
            f[k] = np.nan
    f["sigma_immerkaer_wm"] = immerkaer_sigma(img, ndi.binary_erosion(wm_full, iterations=2))
    f["sigma_immerkaer_air"] = immerkaer_sigma(img, air & (img > 0))
    f["noise_wm_over_air"] = (f["sigma_immerkaer_wm"] / f["sigma_immerkaer_air"]
                              if f["sigma_immerkaer_air"] and f["sigma_immerkaer_air"] > 0 else np.nan)
    f["snr_wm_immerkaer"] = f["mu_wm"] / f["sigma_immerkaer_wm"] if f["sigma_immerkaer_wm"] else np.nan
    # spatial non-stationarity of background noise: 8 octants around the head centroid
    cen = np.array(ndi.center_of_mass(head))
    ii = np.indices(img.shape, sparse=True)
    sig_oct = []
    airnz = air & (img > 0)
    for o in range(8):
        m = airnz.copy()
        for a in range(3):
            side = (ii[a] >= cen[a]) if (o >> a) & 1 else (ii[a] < cen[a])
            m &= side
        if m.sum() > 2000:
            sig_oct.append(float(np.median(img[m]) / math.sqrt(2 * math.log(2))))
    f["bg_sigma_octant_cov"] = float(np.std(sig_oct) / np.mean(sig_oct)) if len(sig_oct) >= 4 else np.nan
    f["bg_octants_used"] = len(sig_oct)
    for a in range(3):
        f[f"bg_noise_corr_ax{a}"] = lag1_corr(img, airnz, a)
        f[f"wm_corr_ax{a}"] = lag1_corr(img, ndi.binary_erosion(wm_full, iterations=2), a)
    c = [f[f"bg_noise_corr_ax{a}"] for a in range(3)]
    f["bg_noise_corr_range"] = float(np.nanmax(c) - np.nanmin(c)) if np.isfinite(c).any() else np.nan

    # ---------------- contrast
    wmv = img[wm_e]
    gmv = img[ctx]
    med_wm = float(np.median(wmv))
    q = np.percentile(img[brain], [1, 5, 25, 50, 75, 95, 99]) / med_wm
    for p, v in zip((1, 5, 25, 50, 75, 95, 99), q):
        f[f"brain_p{p:02d}_rel_wm"] = float(v)
    f["brain_int_skew"] = float(stats.skew(img[brain][::7]))
    f["brain_int_kurt"] = float(stats.kurtosis(img[brain][::7]))
    f["wm_iqr_rel"] = float(np.subtract(*np.percentile(wmv, [75, 25])) / med_wm)
    f["gm_iqr_rel"] = float(np.subtract(*np.percentile(gmv, [75, 25])) / med_wm)
    f["ashman_d_gm_wm"] = float(math.sqrt(2) * abs(wmv.mean() - gmv.mean()) / math.sqrt(wmv.var() + gmv.var()))
    lo, hi = np.percentile(np.concatenate([wmv[::5], gmv[::5]]), [0.5, 99.5])
    hw, _ = np.histogram(wmv, 128, (lo, hi), density=True)
    hg, _ = np.histogram(gmv, 128, (lo, hi), density=True)
    bw = (hi - lo) / 128
    f["bhattacharyya_gm_wm"] = float(np.sum(np.sqrt(hw * hg)) * bw)
    f["csf_gm_ratio"] = f["mu_csf"] / f["mu_gm"] if f["mu_gm"] else np.nan
    # boundary GM/WM contrast (Westlye-style shells, 1 voxel either side of the WM surface)
    wm_sh = wm_full & ndi.binary_dilation(ctx)
    ctx_sh = ctx & ndi.binary_dilation(wm_full)
    def gwc(mw, mg):
        a, b = np.median(img[mw]), np.median(img[mg])
        return float((a - b) / ((a + b) / 2)) if (a + b) else np.nan
    f["gwc_boundary"] = gwc(wm_sh, ctx_sh) if wm_sh.sum() > 500 else np.nan
    for lobe, sfx in LOBES.items():
        lm = np.isin(lab, [1000 + s for s in sfx] + [2000 + s for s in sfx])
        mw = wm_sh & ndi.binary_dilation(lm, iterations=2)
        mg = ctx_sh & lm
        f[f"gwc_{lobe}"] = gwc(mw, mg) if mw.sum() > 200 and mg.sum() > 200 else np.nan
    # local contrast, boundary CNR and ambiguous-boundary fraction per structure (native grid)
    sig_t = f["sigma_immerkaer_wm"]
    for nm, ids in STRUCT.items():
        s = np.isin(lab, ids)
        if s.sum() < 50:
            for k in ("lc", "bcnr", "ambig"):
                f[f"{k}_{nm}"] = np.nan
            continue
        core = ndi.binary_erosion(s)
        core = core if core.sum() > 20 else s
        out = shell_out(s) & brain
        a, b = float(np.median(img[core])), float(np.median(img[out])) if out.sum() else np.nan
        f[f"lc_{nm}"] = (a - b) / (a + b) if (a + b) else np.nan
        f[f"bcnr_{nm}"] = abs(a - b) / sig_t if sig_t else np.nan
        sh = shell_in(s) | out
        mid, d = (a + b) / 2, abs(a - b)
        f[f"ambig_{nm}"] = float(np.mean(np.abs(img[sh] - mid) < 0.25 * d)) if d > 0 else np.nan

    # ---------------- INU: quadratic Legendre field on log WM intensity, world-mm coordinates
    idx = np.argwhere(wm_e)
    idx = idx[:: max(1, len(idx) // 150000)]
    xyz = to_world(aff, idx.astype(np.float64))
    c0, half = xyz.mean(0), np.maximum((xyz.max(0) - xyz.min(0)) / 2, 1.0)
    u = (xyz - c0) / half
    X, names = legendre_design(u, 2)
    y = np.log(np.maximum(img[tuple(idx.T)], 1e-6))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ beta
    fld = np.exp(fit - fit.mean())
    f["inu_poly_range"] = float(np.percentile(fld, 95) / np.percentile(fld, 5))
    f["inu_poly_cov"] = float(fld.std() / fld.mean())
    for nm, b in zip(names, beta):
        if nm in ("x", "y", "z", "x2", "y2", "z2"):
            f[f"inu_{nm}_RAS"] = float(b)  # log-intensity change across the WM half-extent
    resid = y - fit
    f["wm_resid_cov"] = float(np.std(np.exp(resid)))
    rr = np.sqrt(np.sum(u ** 2, 1)) / math.sqrt(3)
    yi = np.exp(y)
    ci, pi = yi[rr < 0.3], yi[rr > 0.6]
    f["inu_centre_brightening"] = float(np.median(ci) / np.median(pi)) if len(ci) > 100 and len(pi) > 100 else np.nan

    # ---------------- sharpness: edge-spread sigma from gradient at interfaces
    g = np.gradient(img, *vox)
    gmag = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
    iface = ctx & ndi.binary_dilation(wm_full)
    delta = float(np.median(img[ndi.binary_erosion(wm_full, iterations=2)]) - np.median(img[ctx]))
    if iface.sum() > 500 and delta > 0:
        gm_i = gmag[iface]
        f["edge_sigma_wmgm_mm"] = float(delta / (SQ2PI * np.median(gm_i)))
        for a in range(3):
            sel = np.abs(g[a][iface]) > 0.9 * gm_i
            f[f"edge_sigma_wmgm_ax{a}_mm"] = (float(delta / (SQ2PI * np.median(gm_i[sel])))
                                              if sel.sum() > 100 else np.nan)
    else:
        f["edge_sigma_wmgm_mm"] = np.nan
        for a in range(3):
            f[f"edge_sigma_wmgm_ax{a}_mm"] = np.nan
    e = [f[f"edge_sigma_wmgm_ax{a}_mm"] for a in range(3)]
    f["edge_sigma_aniso"] = float(np.nanmax(e) / np.nanmin(e)) if np.isfinite(e).sum() >= 2 else np.nan
    hedge = shell_in(head)
    hin = ndi.binary_erosion(head, iterations=3) & ~ndi.binary_erosion(head, iterations=6)
    near_air = ndi.binary_dilation(head, iterations=3) & ~ndi.binary_dilation(head, iterations=1)
    dh = float(np.median(img[hin]) - np.median(img[near_air]))
    f["edge_sigma_head_mm"] = float(dh / (SQ2PI * np.median(gmag[hedge]))) if dh > 0 else np.nan
    be = ndi.binary_erosion(brain, iterations=2)
    f["lap_var_rel"] = float(np.var(ndi.laplace(img)[be]) / med_wm ** 2)
    del g, gmag

    # ---------------- spectra per axis and k-space corners (same window as v1)
    w = np.ones(img.shape, np.float32)
    for a, n in enumerate(img.shape):
        sh = [1, 1, 1]; sh[a] = n
        w = w * np.hanning(n).astype(np.float32).reshape(sh)
    P = np.abs(np.fft.fftn(((img - img[head].mean()) * w).astype(np.float32))) ** 2
    del w
    kn = [np.abs(np.fft.fftfreq(n)) / 0.5 for n in img.shape]  # fraction of own-axis Nyquist
    for a in range(3):
        p1 = P.sum(axis=tuple(b for b in range(3) if b != a))
        k = kn[a]
        tot = p1[k > 0].sum()
        f[f"hf_frac_ax{a}"] = float(p1[k > 0.5].sum() / tot) if tot > 0 else np.nan
        top, mid = p1[k >= 0.9], p1[(k >= 0.6) & (k <= 0.8)]
        f[f"spec_cliff_ax{a}"] = float(np.median(top) / np.median(mid)) if len(top) and np.median(mid) > 0 else np.nan
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ka = kn[a].reshape([-1 if d == a else 1 for d in range(3)])
        kb = kn[b].reshape([-1 if d == b else 1 for d in range(3)])
        r2 = np.broadcast_to(ka ** 2 + kb ** 2, P.shape)
        corner, ring = r2 > 1.04, (r2 > 0.72) & (r2 < 0.96)
        f[f"kcorner_ratio_ax{a}{b}"] = float(P[corner].mean() / P[ring].mean()) if corner.any() else np.nan
    del P
    f["fwhm_aniso"] = float(np.nanmax([f["fwhm_x_mm"], f["fwhm_y_mm"], f["fwhm_z_mm"]]) /
                            np.nanmin([f["fwhm_x_mm"], f["fwhm_y_mm"], f["fwhm_z_mm"]]))

    # ---------------- artifacts
    smad = f["sigma_mad"] if np.isfinite(f["sigma_mad"]) and f["sigma_mad"] > 0 else np.nan
    if np.isfinite(smad) and air.sum() > 0:
        art = ndi.binary_opening(air & (img > 3.0 * smad))
        f["qi1_like"] = float(art.sum() / air.sum())
    else:
        f["qi1_like"] = np.nan
    hd = ~air  # dilated head
    bands = np.zeros_like(air)
    gh = []
    far_mean = None
    for a in range(3):
        proj = hd.any(axis=a)
        band = np.broadcast_to(np.expand_dims(proj, a), img.shape) & air
        bands |= band
        gh.append(float(img[band].mean()) if band.sum() > 1000 else np.nan)
    off = air & ~bands
    far_mean = float(img[off].mean()) if off.sum() > 1000 else np.nan
    for a in range(3):
        f[f"ghost_band_ax{a}"] = gh[a] / smad if np.isfinite(smad) else np.nan
        f[f"ghost_band_ax{a}_over_off"] = gh[a] / far_mean if far_mean and far_mean > 0 else np.nan
    f["ghost_band_aniso"] = float(np.nanmax(gh) / np.nanmin(gh)) if np.isfinite(gh).sum() >= 2 and np.nanmin(gh) > 0 else np.nan
    shell1 = ndi.binary_dilation(head, iterations=max(1, int(round(5 / min(vox))))) & ~head
    far = air & ~ndi.binary_dilation(head, iterations=max(1, int(round(20 / min(vox)))))
    f["near_air_excess"] = (float(img[shell1].mean() / img[far].mean())
                            if far.sum() > 1000 and img[far].mean() > 0 else np.nan)
    vent = np.isin(lab, STRUCT["lat_vent"])
    vcore = ndi.binary_erosion(vent, iterations=2)
    vadj = vent & ndi.binary_dilation(wm_full)
    dv = f["mu_wm"] - (float(img[vcore].mean()) if vcore.sum() > 100 else np.nan)
    f["vent_edge_undershoot"] = (float((img[vcore].mean() - img[vadj].mean()) / dv)
                                 if vcore.sum() > 100 and vadj.sum() > 100 and dv > 0 else np.nan)
    if airnz.sum() > 10000:
        B = np.abs(np.fft.fftn(np.where(airnz, img - img[airnz].mean(), 0).astype(np.float32))) ** 2
        kr = np.sqrt(sum(np.meshgrid(*[k ** 2 for k in kn], indexing="ij", sparse=True)) / 3)
        sel = np.broadcast_to(kr > 0.1, B.shape)
        f["bg_spectral_peak"] = float(B[sel].max() / np.median(B[sel]))
        del B
    else:
        f["bg_spectral_peak"] = np.nan

    # ---------------- geometry, FOV, pose, defacing (world RAS; stride 2 for speed)
    st = 2
    hs, ims, ls = head[::st, ::st, ::st], img[::st, ::st, ::st], lab[::st, ::st, ::st]
    ijk = np.argwhere(np.ones(hs.shape, bool)).astype(np.float64) * st
    W = to_world(aff, ijk).reshape(hs.shape + (3,))
    hw = W[hs]
    bw_ = W[ls > 0]
    for a, nm in enumerate("xyz"):
        f[f"head_extent_{nm}_mm"] = float(hw[:, a].max() - hw[:, a].min())
    f["neck_coverage_mm"] = float(bw_[:, 2].min() - hw[:, 2].min())
    fov_top = float(W[..., 2].max())
    f["crown_margin_mm"] = float(fov_top - hw[:, 2].max())
    touch = []
    for a in range(3):
        n = head.shape[a]
        touch += [head.take(0, axis=a).mean(), head.take(n - 1, axis=a).mean()]
    f["head_border_contact"] = float(np.max(touch))
    f["wrap_suspect"] = int(min(head.take(0, axis=int(np.argmax(touch) // 2)).mean(),
                                head.take(head.shape[int(np.argmax(touch) // 2)] - 1,
                                          axis=int(np.argmax(touch) // 2)).mean()) > 0.002)
    f["head_volume_ml"] = float(head.sum() * np.prod(vox) / 1000)
    f["head_fov_fraction"] = float(head.mean())
    bmin, bmax = bw_.min(0), bw_.max(0)
    H = bmax[2] - bmin[2]
    def box_stats(y0, y1):
        m = ((W[..., 0] > bmin[0]) & (W[..., 0] < bmax[0]) & (W[..., 1] > y0) & (W[..., 1] < y1)
             & (W[..., 2] > bmin[2]) & (W[..., 2] < bmin[2] + 0.45 * H))
        if m.sum() < 200:
            return np.nan, np.nan
        return float(np.mean(ims[m] == 0)), float(np.mean(hs[m]))
    f["face_zero_frac"], f["face_tissue_frac"] = box_stats(bmax[1] - 10, bmax[1] + 30)
    f["back_zero_frac"], f["back_tissue_frac"] = box_stats(bmin[1] - 30, bmin[1] + 10)
    f["deface_index"] = (f["back_tissue_frac"] - f["face_tissue_frac"]
                         if np.isfinite(f["face_tissue_frac"]) and np.isfinite(f["back_tissue_frac"]) else np.nan)
    def cen_w(ids):
        m = np.isin(lab, ids)
        return to_world(aff, np.array(ndi.center_of_mass(m))[None])[0] if m.sum() > 100 else None
    lh = cen_w(list(range(1000, 1036))); rh = cen_w(list(range(2000, 2036)))
    fr = cen_w([1000 + s for s in LOBES["frontal"]] + [2000 + s for s in LOBES["frontal"]])
    oc = cen_w([1000 + s for s in LOBES["occipital"]] + [2000 + s for s in LOBES["occipital"]])
    if lh is not None and rh is not None:
        v = rh - lh  # RAS: right hemisphere at +x
        f["pose_yaw_deg"] = float(np.degrees(np.arctan2(v[1], v[0])))
        f["pose_roll_deg"] = float(np.degrees(np.arctan2(v[2], v[0])))
    else:
        f["pose_yaw_deg"] = f["pose_roll_deg"] = np.nan
    f["pose_pitch_deg"] = float(np.degrees(np.arctan2((fr - oc)[2], (fr - oc)[1]))) if fr is not None and oc is not None else np.nan
    bc = to_world(aff, np.array(ndi.center_of_mass(brain))[None])[0]
    for a, nm in enumerate("xyz"):
        f[f"brain_centroid_{nm}_mm"] = float(bc[a])
    f["brain_centroid_dist_mm"] = float(np.linalg.norm(bc))
    f["slice_axis_world"] = "xyz"[wax[int(np.argmax(vox))]] if max(vox) / min(vox) > 1.2 else "iso"
    del W, ijk

    # ---------------- quantization / file history
    hv = img[head]
    u_vals = np.unique(hv[:: max(1, len(hv) // 2_000_000)])
    f["n_unique_head"] = int(len(u_vals))
    f["is_integer_valued"] = int(np.all(np.mod(u_vals[:: max(1, len(u_vals) // 5000)], 1) == 0))
    p1, p99 = np.percentile(hv, [1, 99])
    if f["is_integer_valued"] and 50 < p99 - p1 < 2_000_000:
        nb = int(min(p99 - p1, 65536))
        h_, _ = np.histogram(hv, nb, (p1, p99))
        f["hist_comb_frac"] = float(np.mean(h_ == 0))
    else:
        h_, _ = np.histogram(hv, 4096, (p1, p99))
        f["hist_comb_frac"] = float(np.mean(h_ == 0))
    sl, inter = ni.header.get_slope_inter() if hasattr(ni.header, "get_slope_inter") else (None, None)
    f["hdr_scl_slope"] = float(sl) if sl is not None else np.nan
    f["native_is_mgz"] = int(str(native).endswith(".mgz"))

    # ---------------- segmentation-derived (label grid)
    face_area = [lz[1] * lz[2], lz[0] * lz[2], lz[0] * lz[1]]
    vols = {}
    for nm, (li, ri) in STRUCT.items():
        ml, mr = lab0 == li, lab0 == ri
        vl, vr = ml.sum() * lvox, mr.sum() * lvox
        vols[nm] = vl + vr
        f[f"asym_{nm}"] = float((vl - vr) / ((vl + vr) / 2)) if vl + vr > 0 else np.nan
        s = ml | mr
        if s.sum() == 0:
            for k in ("pvf", "sv", "frag", "smallcomp"):
                f[f"{k}_{nm}"] = np.nan
            continue
        f[f"pvf_{nm}"] = float(shell_in(s).sum() / s.sum())
        area = sum(np.count_nonzero(np.diff(s.astype(np.int8), axis=a)) * face_area[a] for a in range(3))
        f[f"sv_{nm}"] = float(area / (s.sum() * lvox))
        nf, small = 0, 0.0
        for m in (ml, mr):
            labc, n = ndi.label(m)
            if n:
                sz = np.bincount(labc.ravel())[1:]
                nf += n - 1
                small += float(1 - sz.max() / sz.sum())
        f[f"frag_{nm}"] = nf
        f[f"smallcomp_{nm}"] = small / 2
    for nm, ids in (("cortex", None), ("wm", WM_IDS)):
        s = ((lab0 >= 1000) & (lab0 < 3000)) if ids is None else np.isin(lab0, ids)
        f[f"pvf_{nm}"] = float(shell_in(s).sum() / max(s.sum(), 1))
        area = sum(np.count_nonzero(np.diff(s.astype(np.int8), axis=a)) * face_area[a] for a in range(3))
        f[f"sv_{nm}"] = float(area / max(s.sum() * lvox, 1))
    try:
        from skimage.measure import euler_number
        for side, i in (("lh", 2), ("rh", 41)):
            f[f"euler_wm_{side}"] = int(euler_number(lab0 == i, connectivity=3))
    except Exception:  # noqa: BLE001
        f["euler_wm_lh"] = f["euler_wm_rh"] = np.nan
    f["wm_hypo_frac"] = float(np.sum(lab0 == 77) / max(np.isin(lab0, WM_IDS).sum(), 1))
    # atrophy proxies
    tissue = (lab0 > 0) & ~np.isin(lab0, CSF_LIKE)
    hull = ndi.binary_fill_holes(ndi.binary_closing(lab0 > 0, iterations=5))
    f["icv_hull_ml"] = float(hull.sum() * lvox / 1000)
    f["bpf_hull"] = float(tissue.sum() / max(hull.sum(), 1))
    f["sulcal_csf_frac"] = float(np.sum(hull & (lab0 == 0)) / max(hull.sum(), 1))
    f["vent_brain_ratio"] = float(vols["lat_vent"] / max(tissue.sum() * lvox, 1))
    ilv = np.isin(lab0, (5, 44)).sum() * lvox
    f["ilv_hippo_ratio"] = float(ilv / vols["hippocampus"]) if vols["hippocampus"] > 0 else np.nan
    f["third_vent_ml"] = float(np.sum(lab0 == 14) * lvox / 1000)
    ctxv = ((lab0 >= 1000) & (lab0 < 3000)).sum()
    f["cortex_wm_ratio"] = float(ctxv / max(np.isin(lab0, WM_IDS).sum(), 1))
    f["brain_head_ratio"] = float(tissue.sum() * lvox / 1000 / f["head_volume_ml"]) if f["head_volume_ml"] else np.nan

    # ---------------- sidecar
    f.update(parse_sidecar(sidecar))
    f.update(features_lit(img, lab, head, air, f, native, sidecar))
    qc.update({"aff": aff})
    return f, qc


# ----------------------------------------------------------------------------------------------- literature additions
# Added in explore 6 (2026-12-11) after Kate's OK on the 12 literature candidates (K239). Parameters fixed here are
# frozen for the preregistration: AES p1-p99 normalisation in the brain mask; local SNR box 3x3x3 and threshold 2;
# Haar HHH wavelet MAD on the head mask; dipy unringing on 9 axial slices through the brain centre; N4 on a 4x shrunk
# image with a 100 mm B-spline distance (Boyes2008: 50-100 mm best at 3T), 4 x 50 iterations.
N4_SPLINE_MM = 100.0
N4_SHRINK = 4
LOCAL_SNR_THR = 2.0
UNRING_SLICES = 9
MP2RAGE_RE = r"MP2RAGE|(?<![A-Z])UNI(?![A-Z])|UNI[-_]DEN|UNI_IMAGES"


def aes_brain(img: np.ndarray, brain: np.ndarray) -> float:
    """Average edge strength: mean gradient magnitude at Canny edges inside the brain mask (dilated by 2 voxels),
    after p1-p99 normalisation within the brain mask, averaged over axial (array axis 2) slices."""
    from skimage.feature import canny
    m = ndi.binary_dilation(brain, iterations=2)
    lo, hi = np.percentile(img[brain], [1, 99])
    if hi <= lo:
        return np.nan
    x = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)
    vals = []
    for z in range(x.shape[2]):
        mz = m[:, :, z]
        if mz.sum() < 500:
            continue
        sl = x[:, :, z]
        e = canny(sl, sigma=1.0, mask=mz)
        if e.sum() < 20:
            continue
        g = np.hypot(ndi.sobel(sl, 0), ndi.sobel(sl, 1))
        vals.append(float(g[e].mean()))
    return float(np.mean(vals)) if vals else np.nan


def haar_hhh_sigma(img: np.ndarray, obj: np.ndarray) -> float:
    """Object-based noise sigma: median |HHH| of a one-level 3D Haar transform over 2x2x2 blocks fully inside the
    object, / 0.6745 (wavelet MAD, Coupe2010-style without the Rician correction)."""
    s = [d - d % 2 for d in img.shape]
    x = img[: s[0], : s[1], : s[2]].astype(np.float64)
    o = obj[: s[0], : s[1], : s[2]]
    d = np.zeros([n // 2 for n in s])
    ob = np.ones_like(d, bool)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                d += (-1) ** (i + j + k) * x[i::2, j::2, k::2]
                ob &= o[i::2, j::2, k::2]
    d /= 2 * math.sqrt(2)
    return float(np.median(np.abs(d[ob])) / 0.6745) if ob.sum() > 1000 else np.nan


def unring_energy(img: np.ndarray, brain: np.ndarray) -> float:
    """Kellner2016 subvoxel-shift unringing (dipy) on UNRING_SLICES axial slices through the brain centre:
    sum of squared change inside the brain / sum of squared demeaned brain intensity."""
    from dipy.denoise.gibbs import gibbs_removal
    zz = np.nonzero(brain.any(axis=(0, 1)))[0]
    if len(zz) < UNRING_SLICES:
        return np.nan
    c = int(zz[len(zz) // 2])
    z0 = max(0, c - UNRING_SLICES // 2)
    # float32 in: dipy then runs its 180 FFTs per slice in complex64 (1.3-3x faster); explore 7 check on 5 smoke
    # scans (one per dataset) gave the same energy as float64 to 5-6 significant digits. Sums stay in float64.
    sub = img[:, :, z0:z0 + UNRING_SLICES].astype(np.float32)
    b = brain[:, :, z0:z0 + UNRING_SLICES]
    u = gibbs_removal(sub.copy(), slice_axis=2, num_processes=1).astype(np.float64)
    sub = sub.astype(np.float64)
    den = float(np.sum((sub[b] - sub[b].mean()) ** 2))
    return float(np.sum((sub[b] - u[b]) ** 2) / den) if den > 0 else np.nan


def n4_log_bias_range(native: Path, img: np.ndarray, brain: np.ndarray) -> tuple[float, float]:
    """N4 (SimpleITK) on a N4_SHRINK-times shrunk image, head-independent brain mask, fixed B-spline distance.
    Returns (p99 - p1 of the log bias field inside the brain, SD of the log bias inside the brain)."""
    import SimpleITK as sitk
    zooms = nib.load(str(native)).header.get_zooms()[:3]
    im = sitk.GetImageFromArray(np.transpose(img.astype(np.float32), (2, 1, 0)))
    im.SetSpacing([float(z) for z in zooms])
    mk = sitk.GetImageFromArray(np.transpose(brain.astype(np.uint8), (2, 1, 0)))
    mk.CopyInformation(im)
    ims, mks = sitk.Shrink(im, [N4_SHRINK] * 3), sitk.Shrink(mk, [N4_SHRINK] * 3)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([50] * 4)
    ext = [sz * sp for sz, sp in zip(ims.GetSize(), ims.GetSpacing())]
    n4.SetNumberOfControlPoints([max(4, int(round(e / N4_SPLINE_MM)) + 3) for e in ext])  # order 3 -> +3
    n4.Execute(ims + 1e-3, mks)
    lb = sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(im))
    lb = np.transpose(lb, (2, 1, 0))[brain]
    lo, hi = np.percentile(lb, [1, 99])
    return float(hi - lo), float(lb.std())


def t2w_partner(native: Path) -> Path | None:
    """Same-subject T2w next to a raw BIDS T1w (only ds004332 has one in this study): prefer pmcoff, then run-01."""
    if native.suffix not in (".nii", ".gz") or native.parent.name != "anat":
        return None
    c = sorted(native.parent.glob("*_T2w.nii*"))
    if not c:
        return None
    c.sort(key=lambda p: ("pmcoff" not in p.name, "run-01" not in p.name, p.name))
    return c[0]


def t1w_t2w_ratio(native: Path, img: np.ndarray, lab: np.ndarray) -> tuple[float, float]:
    """Median T1w/T2w in cortex and its ratio to cerebral WM (scale-free). T2w resampled to the T1w grid through the
    scanner (world) coordinates, no registration: valid only when the head did not move between the two series."""
    p = t2w_partner(native)
    if p is None:
        return np.nan, np.nan
    t2 = nib.load(str(p))
    t1 = nib.load(str(native))
    r = np.asarray(resample_from_to(t2, (img.shape, t1.affine), order=1).dataobj).astype(np.float64)
    ctx = (lab >= 1000) & (lab < 3000) & (r > 0)
    wm = np.isin(lab, WM_IDS) & (r > 0)
    if ctx.sum() < 1000 or wm.sum() < 1000:
        return np.nan, np.nan
    g = np.median(img[ctx] / r[ctx])
    w = np.median(img[wm] / r[wm])
    return float(g), float(g / w) if w > 0 else np.nan


def sidecar_lit(sidecar: str | float) -> dict:
    out = {"is_mp2rage": np.nan, "sc_device_id": ""}
    if not isinstance(sidecar, str) or not sidecar or not Path(sidecar).exists():
        return out
    try:
        j = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return out
    txt = " ".join(str(j.get(k, "")) for k in ("SeriesDescription", "ProtocolName", "SequenceName",
                                                 "PulseSequenceDetails", "ImageType")).upper()
    import re
    out["is_mp2rage"] = int(bool(re.search(MP2RAGE_RE, txt)))
    sn = j.get("DeviceSerialNumber")
    if sn:  # one-way token, never the raw serial: enough for a random effect, keeps serials out of outputs
        import hashlib
        out["sc_device_id"] = hashlib.sha256(f"{j.get('Manufacturer', '')}|{sn}".encode()).hexdigest()[:12]
    return out


def features_lit(img, lab, head, air, f: dict, native: Path, sidecar) -> dict:
    out: dict = {}
    brain = lab > 0

    def safe(name, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001  feature-level failure is recorded, not hidden
            out[f"err_{name}"] = type(e).__name__
            return np.nan

    out["aes_brain"] = safe("aes", lambda: aes_brain(img, brain))
    sig = f.get("sigma_mad", np.nan)
    if sig and np.isfinite(sig) and sig > 0:
        loc = ndi.uniform_filter(img.astype(np.float32), 3)
        out["low_snr_frac"] = float(np.mean(loc[brain] / sig < LOCAL_SNR_THR))
    else:
        out["low_snr_frac"] = np.nan
    so = safe("wavelet", lambda: haar_hhh_sigma(img, ndi.binary_erosion(head, iterations=2)))
    out["sigma_wavelet_obj"] = so
    out["snr_bg_vs_object"] = float(so / sig) if so and np.isfinite(so) and sig and sig > 0 else np.nan
    out["gibbs_unring_energy"] = safe("unring", lambda: unring_energy(img, brain))
    rng = safe("n4", lambda: n4_log_bias_range(native, img, brain))
    out["n4_log_bias_range"], out["n4_log_bias_sd"] = rng if isinstance(rng, tuple) else (np.nan, np.nan)
    tt = safe("t1t2", lambda: t1w_t2w_ratio(native, img, lab))
    out["t1w_t2w_ratio_gm"], out["t1w_t2w_gm_over_wm"] = tt if isinstance(tt, tuple) else (np.nan, np.nan)
    out.update(sidecar_lit(sidecar))
    return out


def thin_qc(qc: dict) -> dict:
    """Keep only the slices the QC sheet draws (full volumes would exhaust memory over many scans)."""
    zz = np.nonzero(qc["wm"].any(axis=(0, 1)))[0]
    z = int(zz[len(zz) // 2])
    t = {k: qc[k][:, :, z:z + 1] for k in ("img", "head", "air", "wm", "gm", "csf")}
    t["head"] = t["head"].copy()
    t["head_pct"] = float(np.percentile(qc["img"][qc["head"]], 99.5))
    x = int(np.nonzero(qc["head"].any(axis=(1, 2)))[0].mean())
    t["sag_img"], t["sag_head"] = qc["img"][x].copy(), qc["head"][x].copy()
    t.update(kc=qc["kc"], rad=qc["rad"], vox=qc["vox"])
    return t


def qc_row2(axs, qc: dict, title: str, f: dict) -> None:
    v1.qc_row(axs[:3], qc, title)
    # slice through the head centre along array axis 0, for FOV / defacing / neck coverage
    axs[3].imshow(qc["sag_img"].T, cmap="gray", vmin=0, vmax=qc["head_pct"], origin="lower")
    axs[3].contour(qc["sag_head"].T, levels=[0.5], colors="#00b4d8", linewidths=0.4)
    axs[3].set_title(f"axis-0 slice; deface_idx {f.get('deface_index', np.nan):.2f} "
                     f"neck {f.get('neck_coverage_mm', np.nan):.0f} mm", fontsize=6)
    axs[3].axis("off")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qc", action="store_true")
    p.add_argument("--shard", default="0/1", help="i/n: process rows with index % n == i")
    p.add_argument("--lit-only", action="store_true",
                   help="compute only the explore-6 literature additions (v1 masks + features_lit), no QC sheets")
    a = p.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001
        print("could not set idle priority", flush=True)
    si, sn = (int(x) for x in a.shard.split("/"))
    out_tsv = a.out / f"features_v2_shard{si}of{sn}.tsv"
    if out_tsv.exists():
        sys.exit("output exists; write to a new folder")
    a.out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(a.manifest, sep="\t", keep_default_na=False)
    man = man.iloc[[i for i in range(len(man)) if i % sn == si]]
    if man.dataset.eq("SRPBS").any() and a.qc:
        sys.exit("no QC sheets for SRPBS")
    rows, qcs, n_err, t0 = [], [], 0, time.time()
    for i, r in enumerate(man.itertuples(), 1):
        t1 = time.time()
        try:
            if a.lit_only:
                f, qc = v1.features(Path(r.native), Path(r.labels))
                f = {k: f[k] for k in ("sigma_mad", "mu_wm")} | features_lit(
                    qc["img"], qc["lab"], qc["head"], qc["air"], f, Path(r.native), getattr(r, "sidecar", ""))
            else:
                f, qc = features_v2(Path(r.native), Path(r.labels), getattr(r, "sidecar", ""))
            f["sec"] = round(time.time() - t1, 1)
            rows.append({"dataset": r.dataset, "scan_key": r.scan_key, **f, "error": ""})
            if a.qc and not a.lit_only:
                qcs.append((f"{r.dataset} {r.scan_key}", thin_qc(qc), f))
        except Exception as e:  # noqa: BLE001
            n_err += 1
            msg = type(e).__name__ if r.dataset == "SRPBS" else f"{type(e).__name__}: {e}"
            rows.append({"dataset": r.dataset, "scan_key": r.scan_key, "error": msg})
        el = time.time() - t0
        print(f"[shard {si}] {i}/{len(man)} done, {n_err} errors, {el / i:.0f} s/scan, "
              f"ETA {el / i * (len(man) - i) / 60:.0f} min", flush=True)
        pd.DataFrame(rows).to_csv(a.out / f"partial_shard{si}of{sn}.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(out_tsv, sep="\t", index=False)
    (a.out / f"partial_shard{si}of{sn}.tsv").unlink(missing_ok=True)
    if qcs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for start in range(0, len(qcs), 8):
            chunk = qcs[start:start + 8]
            fig, axs = plt.subplots(len(chunk), 4, figsize=(13, 3.2 * len(chunk)))
            axs = np.atleast_2d(axs)
            for k, (t, qc, f) in enumerate(chunk):
                qc_row2(axs[k], qc, t, f)
            fig.tight_layout()
            fig.savefig(a.out / f"qc_shard{si}_{start // 8:02d}.png", dpi=90)
            plt.close(fig)
    print(f"[shard {si}] wrote {len(rows)} rows, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
