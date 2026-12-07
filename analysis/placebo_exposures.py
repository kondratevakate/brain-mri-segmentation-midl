"""Negative-control ("placebo") exposures for the error budget: lunar phase, geomagnetic activity, time of day.

Design frozen in chat 2026-12-03 before any exposure was joined to a volume:
  outcome   100 * log(volume), runs averaged within a session; primary = bilateral hippocampus
  model     outcome ~ C(device group) + years + hour of day + exposure   (per dataset, OLS)
  exposures lunar illuminated fraction at 18:00 UTC of the scan date (0 new, 1 full);
            max Kp in the 24 h before the scan (contrast reported for 5 Kp units);
            hour of day (positive control, contrast reported for 8 h)
  pooling   inverse-variance fixed effect over SIMON and MyConnectome
  test      TOST against +/-1.2 % (primary) and +/-0.6 % (secondary), alpha 0.05; plain two-sided p with
            Benjamini-Hochberg over all structure x exposure tests as the secondary reading

usage:
  python -I placebo_exposures.py qc   <SIMON bids subject dir> <SIMON bone_vs_brain_all.tsv> <SIMON fastsurfer files dir>
                                      <MyConnectome raw sub-01 dir> <MyConnectome bone_vs_brain.tsv> <out dir>
  python -I placebo_exposures.py test <out dir> <GFZ Kp_ap_Ap_SN_F107_since_1932.txt>
All paths are explicit arguments; nothing has a default.
"""
import glob
import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

STRUCTS = ["hippocampus", "amygdala", "thalamus", "cortex", "white_matter", "lateral_ventricles"]
MARGINS = (1.2, 0.6)

# Time zone per SIMON site. From the InstitutionAddress in the sidecars where present; entries marked
# ASSUMED have no address in the data (location taken from the institution name).
SITE_TZ = {
    "Montreal Neuro": "America/Toronto", "Mc Gill University": "America/Toronto",
    "Mc Connell Brain Imaging Centre": "America/Toronto", "McConnell Brain Imaging Center": "America/Toronto",
    "Hospital Douglas": "America/Toronto", "IUGM": "America/Toronto", "CHUM": "America/Toronto",
    "CHUM Campus Notre-Dame": "America/Toronto", "Concordia University Perform Ctr": "America/Toronto",  # ASSUMED Montreal
    "IRM Quebec - Mailloux": "America/Toronto", "Chus Fleurimont": "America/Toronto",
    "Sunnybrook Research Institute": "America/Toronto", "The Hospital for Sick Children": "America/Toronto",
    "York MRI Facility": "America/Toronto", "St. Michael`s Hospital": "America/Toronto",
    "CAMH": "America/Toronto", "St J oseph Hamilton": "America/Toronto",  # ASSUMED Toronto, Hamilton
    "The Ottawa Hospital Civic": "America/Toronto", "Queens University": "America/Toronto",
    "Robarts Research Institute": "America/Toronto",
    "Foothills Hospital": "America/Edmonton",  # ASSUMED Calgary
    "Peter S. Allen MR Research Centre": "America/Edmonton", "Royal University Hospital": "America/Regina",
    "UBC": "America/Vancouver", "UBC MRI Research Centre": "America/Vancouver",  # ASSUMED Vancouver
    "WCMI Uptown": "America/Vancouver",  # ASSUMED (location not in the data)
    "Cuba": "America/Havana", "Hospital Sud Rennes": "Europe/Paris",
    "Anlagenzentrum": "Europe/Berlin", "Siemens Manufacture": "Europe/Berlin",
    "Philips Manufacture": "Europe/Amsterdam",  # ASSUMED
    "GE Manufacture": "America/Chicago",  # ASSUMED
}


def moon_illum(dt):
    """Illuminated fraction, Meeus ch. 48 low-precision series (checked against NASA GSFC phase tables)."""
    jd = dt.astimezone(timezone.utc).timestamp() / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    D = 297.8501921 + 445267.1114034 * T
    M = 357.5291092 + 35999.0502909 * T
    Mp = 134.9633964 + 477198.8675055 * T
    r = math.radians
    i = (180 - D - 6.289 * math.sin(r(Mp)) + 2.100 * math.sin(r(M)) - 1.274 * math.sin(r(2 * D - Mp))
         - 0.658 * math.sin(r(2 * D)) - 0.214 * math.sin(r(2 * Mp)) - 0.110 * math.sin(r(D)))
    return (1 + math.cos(r(i))) / 2


def anon(s):
    return hashlib.sha1(str(s).encode()).hexdigest()[:6]


def hour_of(t):
    h, m = str(t).split(":")[:2]
    return int(h) + int(m) / 60.0


# ------------------------------------------------------------------ qc
def build_simon(bids, table):
    s = pd.read_csv(table, sep="\t")
    rows = []
    for _, r in s.iterrows():
        ses = r.key.split("_")[0]
        js = sorted(glob.glob(str(Path(bids) / ses / "anat" / f"*_{r.key}_T1w.json")))
        if len(js) != 1:  # run not recorded in the key: same session and device, first T1w sidecar
            if "_" in r.key:
                raise SystemExit(f"sidecar not found or not unique for {r.key}: {len(js)}")
            js = sorted(glob.glob(str(Path(bids) / ses / "anat" / "*_T1w.json")))
        d = json.load(open(js[0], encoding="utf-8"))
        dev = d.get("DeviceSerialNumber") or d.get("StationName")
        site = str(r.site).strip()
        if site not in SITE_TZ:
            raise SystemExit(f"no time zone for site {site!r}")
        rows.append(dict(dataset="SIMON", key=r.key, session=ses, date=d.get("AcquisitionDate") or r.date,
                         time=d.get("AcquisitionTime"), site=site, tz=SITE_TZ[site], scanner=r.scanner,
                         device="S" + anon(dev if dev else site + r.scanner), voxel_mm=r.voxel_mm,
                         software=str(d.get("SoftwareVersions")),
                         **{k: r[f"{k}_ml"] for k in STRUCTS}))
    return pd.DataFrame(rows)


def build_myc(raw, table):
    s = pd.read_csv(table, sep="\t")
    ses_tab = pd.read_csv(Path(raw) / "sub-01_sessions.tsv", sep="\t", usecols=["sescode", "date"])
    dates = dict(zip(ses_tab.sescode.astype(str), ses_tab.date.astype(str)))
    rows = []
    for _, r in s.iterrows():
        ses = r.key.split("_")[1]
        js = glob.glob(str(Path(raw) / ses / "anat" / "*T1w.json"))
        d = json.load(open(js[0], encoding="utf-8")) if js else {}
        rows.append(dict(dataset="MyConnectome", key=ses, session=ses, date=dates.get(ses), time=d.get("AcquisitionTime"),
                         site=str(d.get("InstitutionName")), tz="America/Chicago", scanner=str(d.get("ManufacturersModelName")),
                         device="M" + anon(d.get("StationName")), voxel_mm=r.voxel_mm,
                         software=str(d.get("SoftwareVersions")), **{k: r[f"{k}_ml"] for k in STRUCTS}))
    return pd.DataFrame(rows)


def sessions(df):
    """Average runs within a session, add time variables and the device group; keep groups with >= 2 sessions."""
    df = df.copy()
    df["date"] = pd.concat([pd.to_datetime(g.date, errors="coerce") for _, g in df.groupby("dataset")]).reindex(df.index)
    empty = (df[STRUCTS] <= 0).any(axis=1)
    if empty.any():
        print("dropped scans with an empty structure:", df.key[empty].tolist())
        df = df[~empty].copy()
    df["hour"] = [hour_of(t) if isinstance(t, str) and ":" in t else np.nan for t in df.time]
    df["group"] = df.device + "|" + df.voxel_mm.round(2).astype(str) + "|" + df.software.map(anon)  # QC 2026-12-03: software epoch
    for k in STRUCTS:
        df[k] = 100 * np.log(df[k])
    agg = {k: "mean" for k in STRUCTS}
    agg.update(date="first", hour="mean", tz="first", site="first", scanner="first", dataset="first", n_runs="size")
    df["n_runs"] = 1
    m = df.groupby(["dataset", "session", "group"], as_index=False).agg({k: v for k, v in agg.items() if k != "dataset"})
    m["years"] = (m.date - pd.Timestamp("2010-01-01")).dt.days / 365.25
    return m


def residuals(m, k, extra=()):
    import statsmodels.formula.api as smf
    f = smf.ols(f"{k} ~ C(group) + years" + "".join(f" + {e}" for e in extra), data=m).fit()
    return f


def cmd_qc(bids, simon_tab, simon_files, myc_raw, myc_tab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scans = pd.concat([build_simon(bids, simon_tab), build_myc(myc_raw, myc_tab)], ignore_index=True)
    scans.to_csv(out / "scans.tsv", sep="\t", index=False)
    m = sessions(scans)
    print("sessions per dataset:", m.groupby("dataset").size().to_dict(),
          "| missing date", int(m.date.isna().sum()), "| missing hour", int(m.hour.isna().sum()))
    keep = m.groupby("group").session.transform("size") >= 2
    print("sessions in device groups with >= 2 sessions:", m[keep].groupby("dataset").size().to_dict(),
          "| groups", m[keep].groupby("dataset").group.nunique().to_dict())
    mm = m[keep & m.date.notna()].copy()
    fit = residuals(mm, "hippocampus")
    mm["resid"] = fit.resid
    mm.to_csv(out / "sessions_qc.tsv", sep="\t", index=False)
    for ds, g in mm.groupby("dataset"):
        print(f"{ds}: hippocampus residual SD {g.resid.std(ddof=0) * math.sqrt(len(mm) / fit.df_resid):.2f}% (n {len(g)});"
              f" min {g.resid.min():.1f}, max {g.resid.max():.1f}")
    # figure 1: residuals over time by device group
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for ds, a in zip(["SIMON", "MyConnectome"], ax):
        g = mm[mm.dataset == ds]
        for i, (grp, h) in enumerate(g.groupby("group")):
            a.plot(h.date, h.resid, "o", ms=5, color=plt.cm.tab20(i % 20))
        a.axhline(0, color="k", lw=0.5)
        a.set_title(f"{ds}: hippocampus, residual after device group and years (%), n = {len(g)}")
        a.set_ylabel("residual, %")
    fig.tight_layout()
    fig.savefig(out / "qc_residuals.png", dpi=110)
    # figure 2: overlays, SIMON: 3 lowest, 3 highest, 2 nearest zero residual (fixed rule, not chosen by eye)
    g = mm[mm.dataset == "SIMON"].sort_values("resid")
    mid = g.iloc[(g.resid.abs()).argsort()[:2]]
    pick = pd.concat([g.head(3), mid, g.tail(3)])
    fig, ax = plt.subplots(2, 8, figsize=(22, 6))
    for j, (_, r) in enumerate(pick.iterrows()):
        key = scans[(scans.session == r.session) & (scans.dataset == "SIMON")].key.iloc[0]
        stem = f"{key}_T1w" if "_" in key else key
        img = nib.load(str(Path(simon_files) / f"{stem}_orig.mgz"))
        seg = nib.load(str(Path(simon_files) / f"{stem}_aparcDKT+aseg.mgz"))
        a, s = np.asarray(img.dataobj), np.asarray(seg.dataobj)
        hip = np.isin(s, (17, 53))
        c = np.round(np.argwhere(hip).mean(0)).astype(int)
        for row, (axis, name) in enumerate([(2, "coronal"), (0, "sagittal")]):
            sl = [slice(None)] * 3
            idx = c[axis] if axis == 2 else int(np.argwhere(s == 17)[:, 0].mean())
            sl[axis] = idx
            A, H, L = a[tuple(sl)], hip[tuple(sl)], s[tuple(sl)]
            other = [c[i] for i in range(3) if i != axis]
            lo = [max(0, o - 55) for o in other]
            A, H = A[lo[0]:lo[0] + 110, lo[1]:lo[1] + 110], H[lo[0]:lo[0] + 110, lo[1]:lo[1] + 110]
            ax[row, j].imshow(np.rot90(A.T, 2) if axis == 2 else A.T, cmap="gray", vmax=np.percentile(a, 99.5))
            ax[row, j].contour(np.rot90(H.T, 2) if axis == 2 else H.T, levels=[0.5], colors="yellow", linewidths=0.8)
            ax[row, j].axis("off")
        ax[0, j].set_title(f"{r.session} {r.scanner}\nresidual {r.resid:+.1f}%, {r.n_runs} run(s)", fontsize=9)
    fig.suptitle("SIMON hippocampus (FastSurfer, yellow): 3 lowest, 2 typical, 3 highest residuals; top coronal, bottom sagittal (left hippocampus)")
    fig.tight_layout()
    fig.savefig(out / "qc_overlays.png", dpi=100)
    print("written:", out / "qc_residuals.png", out / "qc_overlays.png")


# ------------------------------------------------------------------ test
def read_kp(path):
    """GFZ file: one row per day, columns YYYY MM DD days days_m Bsr dB Kp1..Kp8 ap1..ap8 Ap SN F10.7obs F10.7adj D."""
    rows = []
    for line in open(path, encoding="ascii", errors="replace"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        day = datetime(int(f[0]), int(f[1]), int(f[2]), tzinfo=timezone.utc)
        for i in range(8):
            rows.append((day + timedelta(hours=3 * i), float(f[7 + i])))
    kp = pd.DataFrame(rows, columns=["start", "kp"]).set_index("start").kp
    if (kp < 0).any():
        kp = kp[kp >= 0]
    return kp


def tost(b, se, margin, df):
    from scipy.stats import t
    p_lo = 1 - t.cdf((b + margin) / se, df)
    p_hi = t.cdf((b - margin) / se, df)
    return max(p_lo, p_hi)


def cmd_test(out, kp_path):
    import statsmodels.formula.api as smf
    from scipy.stats import norm
    out = Path(out)
    scans = pd.read_csv(out / "scans.tsv", sep="\t")
    excl_path = out / "exclude_keys.txt"
    if not excl_path.exists():
        raise SystemExit("exclude_keys.txt missing: write the QC decision first (may be empty)")
    excl = {x.strip() for x in excl_path.read_text().splitlines() if x.strip() and not x.startswith("#")}
    scans = scans[~scans.key.isin(excl)]
    m = sessions(scans)
    m = m[m.date.notna() & m.hour.notna()].copy()
    kp = read_kp(kp_path)
    illum, kp24, kpday = [], [], []
    for _, r in m.iterrows():
        d = r.date.to_pydatetime()
        illum.append(moon_illum(d.replace(hour=18, tzinfo=timezone.utc)))
        local = (d + timedelta(hours=float(r.hour))).replace(tzinfo=ZoneInfo(r.tz))
        t1 = pd.Timestamp(local.astimezone(timezone.utc))
        w = kp[(kp.index > t1 - pd.Timedelta(hours=27)) & (kp.index <= t1)]  # 3-h bins overlapping the last 24 h
        if len(w) < 8:
            raise SystemExit(f"Kp window incomplete for {r.session}")
        kp24.append(w.max())
        day0 = pd.Timestamp(d.replace(tzinfo=timezone.utc))
        kpday.append(kp[(kp.index >= day0) & (kp.index < day0 + pd.Timedelta(days=1))].max())
    m["moon"], m["kp24"], m["kpday"] = illum, kp24, kpday
    m = m[m.groupby("group").session.transform("size") >= 2].copy()
    m.to_csv(out / "sessions_with_exposures.tsv", sep="\t", index=False)
    print("exposure coverage per dataset (n, moon mean/sd, kp24 mean/sd/max, hour mean/sd):")
    for ds, g in m.groupby("dataset"):
        print(f"  {ds}: n {len(g)}, groups {g.group.nunique()}, moon {g.moon.mean():.2f}/{g.moon.std():.2f},"
              f" kp24 {g.kp24.mean():.2f}/{g.kp24.std():.2f}/{g.kp24.max():.2f}, hour {g.hour.mean():.1f}/{g.hour.std():.1f},"
              f" sessions with kp24 >= 5: {(g.kp24 >= 5).sum()}")
    scale = {"moon": 1.0, "kp24": 5.0, "kpday": 5.0, "hour": 8.0}
    res = []
    for k in STRUCTS:
        for e in ["moon", "kp24", "kpday", "hour"]:
            covs = "years + hour" + ("" if e == "hour" else f" + {e}")
            parts = []
            for ds, g in m.groupby("dataset"):
                gt = "C(group) + " if g.group.nunique() > 1 else ""
                f = smf.ols(f"{k} ~ {gt}{covs}", data=g).fit()
                parts.append((ds, f.params[e] * scale[e], f.bse[e] * scale[e], f.df_resid, math.sqrt(f.scale)))
            w = np.array([1 / p[2] ** 2 for p in parts])
            b = float((w * np.array([p[1] for p in parts])).sum() / w.sum())
            se = float(1 / math.sqrt(w.sum()))
            df = sum(p[3] for p in parts)
            row = dict(structure=k, exposure=e, effect_pct=b, se=se, df=df, lo90=b - 1.6449 * se * 1.0, hi90=b + 1.6449 * se,
                       p_diff=2 * (1 - norm.cdf(abs(b) / se)))
            for mg in MARGINS:
                row[f"p_tost_{mg}"] = tost(b, se, mg, df)
            for p in parts:
                row[f"{p[0]}_effect"], row[f"{p[0]}_se"], row[f"{p[0]}_resid_sd"] = p[1], p[2], p[4]
            res.append(row)
    res = pd.DataFrame(res)
    main = res[res.exposure != "kpday"].copy()
    order = main.p_diff.rank(method="first")
    main["q_bh"] = (main.p_diff * len(main) / order).clip(upper=1)
    main = main.sort_values("p_diff")
    main["q_bh"] = main.q_bh[::-1].cummin()[::-1]
    res = res.merge(main[["structure", "exposure", "q_bh"]], how="left", on=["structure", "exposure"])
    res.to_csv(out / "placebo_results.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res[["structure", "exposure", "effect_pct", "se", "lo90", "hi90", "p_diff", "q_bh", "p_tost_1.2", "p_tost_0.6",
               "SIMON_effect", "SIMON_se", "MyConnectome_effect", "MyConnectome_se"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 8 and sys.argv[1] == "qc":
        cmd_qc(*sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "test":
        cmd_test(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
