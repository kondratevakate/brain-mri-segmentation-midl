"""Three follow-up checks for the error budget (exploratory, design written 2026-12-03 before the runs).

position  SIMON. Does the distance of the hippocampus from the scanner coordinate origin explain session-to-session
          volume differences inside one device group?  Position = centroid of labels 17 + 53 in scanner RAS, read
          from the FastSurfer aparcDKT+aseg (conformed images keep the scanner world coordinates).
          Model: 100 * log(volume) ~ C(group) + years + r2, r2 = squared distance in units of (10 mm)^2
          (gradient-nonlinearity displacement is about cubic in radius, so the volume factor is about quadratic).
          ASSUMPTION: the scanner coordinate origin is the magnet isocentre. Not verified per vendor.
software  SIMON. Inside one physical device (serial + voxel size), does a software version change shift volumes?
          F test of C(device) + years against C(device x software) + years, and the step per device.
state     MyConnectome. Residual volume (after device group, years, hour) against the day state recorded in
          sub-01_sessions.tsv. Spearman, Benjamini-Hochberg over all variable x structure pairs. Descriptive.

usage:
  python -I -X utf8 budget_followups.py position <placebo out dir with scans.tsv> <SIMON fastsurfer files dir> <out dir>
  python -I -X utf8 budget_followups.py software <placebo out dir with scans.tsv> <out dir>
  python -I -X utf8 budget_followups.py software_null <placebo out dir with scans.tsv> <out dir>
  python -I -X utf8 budget_followups.py state    <placebo out dir with scans.tsv> <MyConnectome raw sub-01 dir> <out dir>
All paths are explicit arguments; nothing has a default.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placebo_exposures import STRUCTS, anon, hour_of  # noqa: E402

STATE_VARS = ["afterscan:systolic", "afterscan:diastolic", "afterscan:pulse", "morning:Sleepquality", "weight",
              "prevevening:Alcohol", "weather:temphi", "zeo:totalZ", "blood:hgb", "tuesday"]
STATE_STRUCTS = ["hippocampus", "lateral_ventricles"]


def load_scans(placebo_out, dataset):
    s = pd.read_csv(Path(placebo_out) / "scans.tsv", sep="\t")
    s = s[s.dataset == dataset].copy()
    s = s[(s[STRUCTS] > 0).all(axis=1)]
    s["date"] = pd.to_datetime(s.date, errors="coerce")
    s["hour"] = [hour_of(t) if isinstance(t, str) and ":" in t else np.nan for t in s.time]
    s["years"] = (s.date - pd.Timestamp("2010-01-01")).dt.days / 365.25
    s["dev"] = s.device + "|" + s.voxel_mm.round(2).astype(str)
    s["group"] = s.dev + "|" + s.software.map(anon)
    for k in STRUCTS:
        s[k] = 100 * np.log(s[k])
    return s


def per_session(s, extra=()):
    cols = STRUCTS + ["years", "hour"] + list(extra)
    m = s.groupby(["session", "dev", "group"], as_index=False)[cols].mean()
    return m[m.years.notna()]


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def cmd_position(placebo_out, files, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import statsmodels.formula.api as smf
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = load_scans(placebo_out, "SIMON")
    pos = []
    for key in s.key:
        stem = f"{key}_T1w" if "_" in key else key
        seg = nib.load(str(Path(files) / f"{stem}_aparcDKT+aseg.mgz"))
        lab = np.asarray(seg.dataobj)
        hip = nib.affines.apply_affine(seg.affine, np.argwhere(np.isin(lab, (17, 53)))).mean(0)
        brain = nib.affines.apply_affine(seg.affine, np.argwhere(lab > 0)).mean(0)
        pos.append(dict(key=key, hip_x=hip[0], hip_y=hip[1], hip_z=hip[2], hip_r=float(np.linalg.norm(hip)),
                        brain_x=brain[0], brain_y=brain[1], brain_z=brain[2], brain_r=float(np.linalg.norm(brain))))
    s = s.merge(pd.DataFrame(pos), on="key")
    s["r2"] = (s.hip_r / 10.0) ** 2
    s["br2"] = (s.brain_r / 10.0) ** 2
    extra = ["hip_x", "hip_y", "hip_z", "hip_r", "brain_r", "r2", "br2"]
    m = per_session(s, extra)
    m = m[m.groupby("group").session.transform("size") >= 2].copy()
    print(f"SIMON sessions {len(m)} in {m.group.nunique()} device groups")
    print("hippocampus centroid, distance from scanner origin (mm): "
          f"median {m.hip_r.median():.0f}, range {m.hip_r.min():.0f} to {m.hip_r.max():.0f}")
    print("per axis median (range), mm: " + "; ".join(
        f"{a} {m['hip_' + a].median():.0f} ({m['hip_' + a].min():.0f} to {m['hip_' + a].max():.0f})" for a in "xyz"))
    within = m.hip_r - m.groupby("group").hip_r.transform("mean")
    print(f"within-group SD of the distance: {within.std():.1f} mm; max |deviation| {within.abs().max():.1f} mm")
    rows = []
    for k in STRUCTS:
        pred = "br2" if k in ("cortex", "white_matter") else "r2"
        f = smf.ols(f"{k} ~ C(group) + years + {pred}", data=m).fit()
        # contrast: the within-group interquartile range of the predictor
        d = m[pred] - m.groupby("group")[pred].transform("mean")
        iqr = float(d.quantile(0.75) - d.quantile(0.25))
        rows.append(dict(structure=k, predictor=pred, slope_pct_per_100mm2=f.params[pred], se=f.bse[pred],
                         p=f.pvalues[pred], within_iqr_100mm2=iqr, effect_over_iqr_pct=f.params[pred] * iqr,
                         df=int(f.df_resid)))
    r = pd.DataFrame(rows)
    r["q_bh"] = bh(r.p)
    r.to_csv(out / "position_results.tsv", sep="\t", index=False)
    print(r.round(3).to_string(index=False))
    m.to_csv(out / "position_sessions.tsv", sep="\t", index=False)
    # figure: within-group deviation of r2 against within-group residual of hippocampus
    f0 = smf.ols("hippocampus ~ C(group) + years", data=m).fit()
    d = m.r2 - m.groupby("group").r2.transform("mean")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].hist(m.hip_r, bins=20, color="0.5")
    ax[0].set_xlabel("distance of the hippocampus centroid from the scanner origin, mm")
    ax[0].set_ylabel("sessions")
    ax[0].set_title(f"SIMON, {len(m)} sessions")
    ax[1].scatter(d, f0.resid, s=22, color="k")
    ax[1].axhline(0, color="0.6", lw=0.6)
    ax[1].set_xlabel("squared distance minus the device-group mean, (10 mm)^2")
    ax[1].set_ylabel("hippocampal volume residual, %")
    ax[1].set_title("same device group: position against volume")
    fig.tight_layout()
    fig.savefig(out / "position_scatter.png", dpi=110)


def cmd_software(placebo_out, out):
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = load_scans(placebo_out, "SIMON")
    m = per_session(s)
    m = m.merge(s.groupby("session", as_index=False).agg(scanner=("scanner", "first"), software=("software", "first"),
                                                         date=("date", "first")), on="session")
    nver = m.groupby("dev").group.nunique()
    multi = m[m.dev.isin(nver[nver >= 2].index)].copy()
    print(f"devices with >= 2 software versions: {multi.dev.nunique()}, sessions {len(multi)}")
    steps = []
    for dev, g in multi.groupby("dev"):
        g = g.sort_values("date")
        epochs = [(grp, h) for grp, h in g.groupby("group", sort=False)]
        for (ga, a), (gb, b) in zip(epochs[:-1], epochs[1:]):
            row = dict(device=dev, scanner=a.scanner.iloc[0], from_version=a.software.iloc[0],
                       to_version=b.software.iloc[0], n_before=len(a), n_after=len(b),
                       years_between=float(b.years.mean() - a.years.mean()))
            for k in STRUCTS:
                row[k] = float(b[k].mean() - a[k].mean())
            steps.append(row)
    st = pd.DataFrame(steps)
    st.to_csv(out / "software_steps.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(st.round(2).to_string(index=False))
    # F test on all sessions of devices with >= 2 sessions
    mm = m[m.groupby("dev").session.transform("size") >= 2].copy()
    rows = []
    for k in STRUCTS:
        f0 = smf.ols(f"{k} ~ C(dev) + years", data=mm).fit()
        f1 = smf.ols(f"{k} ~ C(group) + years", data=mm).fit()
        a = anova_lm(f0, f1)
        rows.append(dict(structure=k, n=len(mm), resid_sd_device=np.sqrt(f0.mse_resid), resid_sd_device_software=np.sqrt(f1.mse_resid),
                         df_added=int(a.df_diff.iloc[1]), F=a.F.iloc[1], p=a["Pr(>F)"].iloc[1]))
    r = pd.DataFrame(rows)
    r["q_bh"] = bh(r.p)
    r.to_csv(out / "software_ftest.tsv", sep="\t", index=False)
    print(r.round(4).to_string(index=False))
    # sensitivity 1: leave out the device with the most software versions
    top = nver.idxmax()
    m1 = mm[mm.dev != top]
    a = anova_lm(smf.ols("hippocampus ~ C(dev) + years", data=m1).fit(), smf.ols("hippocampus ~ C(group) + years", data=m1).fit())
    print(f"hippocampus without the device with {nver.max()} versions: n {len(m1)}, df added {int(a.df_diff.iloc[1])}, "
          f"F {a.F.iloc[1]:.2f}, p {a['Pr(>F)'].iloc[1]:.3f}")
    # sensitivity 2 (rival: any split in time lowers the residual). Devices with ONE software version and >= 4
    # sessions are split at their median date; the same F test is run on that placebo split.
    one = m[m.dev.isin(nver[nver == 1].index)].copy()
    one = one[one.groupby("dev").session.transform("size") >= 4].copy()
    one["half"] = one.dev + (one.date > one.groupby("dev").date.transform("median")).astype(str)
    a = anova_lm(smf.ols("hippocampus ~ C(dev) + years", data=one).fit(), smf.ols("hippocampus ~ C(half) + years", data=one).fit())
    print(f"placebo time split, devices with one version: devices {one.dev.nunique()}, n {len(one)}, "
          f"df added {int(a.df_diff.iloc[1])}, F {a.F.iloc[1]:.2f}, p {a['Pr(>F)'].iloc[1]:.3f}")


def cmd_state(placebo_out, raw, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = load_scans(placebo_out, "MyConnectome")
    m = per_session(s)
    t = pd.read_csv(Path(raw) / "sub-01_sessions.tsv", sep="\t", na_values=["n/a", "."])
    t["tuesday"] = t.day_of_week.map(lambda d: np.nan if pd.isna(d) else float(str(d).strip().lower() in ("2", "tuesday", "tue")))
    print("day_of_week values:", t.day_of_week.dropna().unique().tolist())
    m = m.merge(t[["sescode"] + STATE_VARS], left_on="session", right_on="sescode", how="left")
    m = m[(m.groupby("group").session.transform("size") >= 2) & m.hour.notna()].copy()
    print(f"MyConnectome sessions {len(m)} in {m.group.nunique()} device groups")
    rows = []
    for k in STATE_STRUCTS:
        m["res_" + k] = smf.ols(f"{k} ~ C(group) + years + hour", data=m).fit().resid
        for v in STATE_VARS:
            ok = m[v].notna()
            if ok.sum() < 8 or m.loc[ok, v].nunique() < 2:
                rows.append(dict(structure=k, variable=v, n=int(ok.sum()), rho=np.nan, p=np.nan))
                continue
            rho, p = spearmanr(m.loc[ok, v], m.loc[ok, "res_" + k])
            rows.append(dict(structure=k, variable=v, n=int(ok.sum()), rho=rho, p=p))
    r = pd.DataFrame(rows)
    ok = r.p.notna()
    r.loc[ok, "q_bh"] = bh(r.p[ok])
    r.to_csv(out / "state_results.tsv", sep="\t", index=False)
    print(r.round(3).to_string(index=False))
    fig, ax = plt.subplots(2, len(STATE_VARS), figsize=(2.6 * len(STATE_VARS), 5.4), sharey="row")
    for i, k in enumerate(STATE_STRUCTS):
        for j, v in enumerate(STATE_VARS):
            ax[i, j].scatter(m[v], m["res_" + k], s=14, color="k")
            ax[i, j].axhline(0, color="0.6", lw=0.5)
            if i == 1:
                ax[i, j].set_xlabel(v.replace(":", "\n"), fontsize=8)
        ax[i, 0].set_ylabel(f"{k.replace('_', ' ')}\nresidual, %", fontsize=9)
    fig.suptitle(f"MyConnectome, {len(m)} sessions: volume residual (device group, years, hour removed) against day state")
    fig.tight_layout()
    fig.savefig(out / "state_scatter.png", dpi=100)


def cmd_software_null(placebo_out, out):
    """Rival check for the software test: are the software boundaries better than arbitrary cuts by date?"""
    import itertools
    import statsmodels.formula.api as smf
    out = Path(out)
    s = load_scans(placebo_out, "SIMON")
    m = per_session(s).merge(s.groupby("session", as_index=False).agg(date=("date", "first")), on="session")
    mm = m[m.groupby("dev").session.transform("size") >= 2].copy()

    def F(d, col):
        f0 = smf.ols("hippocampus ~ C(dev) + years", data=d).fit()
        f1 = smf.ols(f"hippocampus ~ C({col}) + years", data=d).fit()
        return ((f0.ssr - f1.ssr) / (f0.df_resid - f1.df_resid)) / (f1.ssr / f1.df_resid)

    obs = F(mm, "group")
    nver = mm.groupby("dev").group.nunique()
    top = nver.idxmax()
    a = mm[mm.dev == top].sort_values("date")
    n, k = len(a), a.group.nunique()
    rest = mm[mm.dev != top].copy()
    rest["g2"] = rest.group
    fs = []
    for cuts in itertools.combinations(range(1, n), k - 1):
        lab = np.zeros(n, int)
        for c in cuts:
            lab[c:] += 1
        aa = a.copy()
        aa["g2"] = [f"T{x}" for x in lab]
        fs.append(F(pd.concat([rest, aa]), "g2"))
    fs = np.array(fs)
    print(f"observed F {obs:.2f}; device with most versions: {n} sessions, {k} versions; {len(fs)} cuts by date; "
          f"share with F >= observed {np.mean(fs >= obs - 1e-9):.3f}; median F {np.median(fs):.2f}")
    rows = []
    for dev, g in mm.groupby("dev"):
        for (_, x), (_, y) in itertools.combinations(g.iterrows(), 2):
            rows.append(dict(top_device=dev == top, abs_diff_pct=abs(x.hippocampus - y.hippocampus),
                             gap_years=abs(x.years - y.years), same_version=x.group == y.group))
    pr = pd.DataFrame(rows)
    pr["interval"] = pd.cut(pr.gap_years, [-1, 0.25, 1, 2, 50], labels=["<3 mo", "3-12 mo", "1-2 yr", ">2 yr"])
    pr.to_csv(out / "software_pairs.tsv", sep="	", index=False)
    for name, q in [("all devices", pr), ("without the top device", pr[~pr.top_device])]:
        print(name)
        print(q.groupby(["interval", "same_version"], observed=True).abs_diff_pct.agg(["size", "median"]).round(2).to_string())


if __name__ == "__main__":
    cmds = {"position": (cmd_position, 3), "software": (cmd_software, 2), "software_null": (cmd_software_null, 2),
            "state": (cmd_state, 3)}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds or len(sys.argv) != 2 + cmds[sys.argv[1]][1]:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]][0](*sys.argv[2:])
