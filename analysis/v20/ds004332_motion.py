"""ds004332 (OpenNeuro v1.3.0): head-motion volume change, computed as the MR-ART motion SD of the paper.

MR-ART quantity matched (analysis/mrart_motion_volumes.py + analysis/budget_sources_v2.py):
- volumes: bilateral sums of Volume_mm3 from FastSurfer stats/aseg+DKT.VINN.stats, read with the SAME function
  (mrart_motion_volumes.read_stats; cortex = sum of the ctx- rows 1000-2999, "Cerebral cortex (DKT sum)");
- change_pct = 100 * (V_motion - V_still) / V_still, against the same person's still scan;
- drawn number = SD (ddof=1) of the signed change_pct over the scans of a group; mean and median |change| beside it.
The paper text writes a difference as 100 ln(V/V_ref); the MR-ART code uses the simple percent above. Both are
written here (sd_pct = MR-ART code, sd_log = paper formula, finite values only).

Cells: motion (nod = run-02, shake = run-03) x PMC (off, on) x rec (wore = without, wre = with selective
reacquisition). Baseline: the still scan (run-01) of the same person and the same PMC setting. ds004332 has a still
scan only as rec-wore (no reacquisition was run without motion), so wre cells also use the rec-wore still.
Repeat noise: there is no same-condition repeat; the closest pair is still PMC-on vs still PMC-off (change of the
on scan from the off scan), which also holds any PMC effect on a still head.

Variants (every one is written; none is chosen here):
- a_all: every scan with pipeline status DONE, every segmentation as produced (zero volumes enter as -100%);
  scans with status FAILED are missing (never zero) and counted in n_missing.
- b_failed_as_failure: as a_all, plus FAILED scans entered with the volumes of their own stats file (written by the
  segmentation step before the pipeline stopped); a collapsed segmentation then enters as -100%.
- c_without_flagged: as a_all, without the scans given in --flagged and without FAILED scans.
- d_without_screen: as a_all, without every scan caught by the gross-failure screen (see below), the --flagged
  scans and FAILED scans.
Gross-failure screen (post hoc, not fixed in advance): hippocampus + amygdala + thalamus summed below 50% of the
same person's still scan. Also reported: the MR-ART screen (amygdala more than 20% below the still scan).

Usage:
    python -I ds004332_motion.py --volumes-csv CSV --out-root DIR --flagged SID [SID ...] --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrart_motion_volumes as mmv  # noqa: E402  (same volume reader as MR-ART)

STATS_NAME = "aseg+DKT.VINN.stats"
NAMES = list(mmv.STRUCTS) + [mmv.CORTEX_NAME]
SHORT = {"Hippocampus": "hippocampus", "Amygdala": "amygdala", "Thalamus": "thalamus",
         mmv.CORTEX_NAME: "cortex", "Cerebral white matter": "white_matter", "Lateral ventricles": "lateral_ventricles"}
# CSV columns used to anchor the stats reader against the volume table (mm3, left + right)
ANCHOR = {"Hippocampus": ("Left-Hippocampus", "Right-Hippocampus"), "Amygdala": ("Left-Amygdala", "Right-Amygdala"),
          "Thalamus": ("Left-Thalamus", "Right-Thalamus")}
# not anchored: MR-ART "Lateral ventricles" also sums the inferior lateral ventricles (labels 5, 44), the CSV does not
RUN_COND = {"01": "still", "02": "nod", "03": "shake"}
COLLAPSE_FRACTION = 0.5
MRART_SCREEN_PCT = -20.0
VARIANTS = ("a_all", "b_failed_as_failure", "c_without_flagged", "d_without_screen")


def need(path: Path, kind: str) -> Path:
    ok = path.is_dir() if kind == "dir" else path.is_file()
    if not ok:
        raise SystemExit(f"missing input {kind}: {path}")
    return path


def change_pct(v, ref):
    return 100.0 * (v - ref) / ref


def change_log(v: float, ref: float) -> float:
    """100 ln(V/V_ref); NaN (not -inf, not 0) when V is missing or 0."""
    return 100.0 * float(np.log(v / ref)) if np.isfinite(v) and v > 0 else float("nan")


def load(volumes_csv: Path, out_root: Path) -> pd.DataFrame:
    tab = pd.read_csv(volumes_csv, dtype={"sub": str, "run": str})
    for col in ("sid", "sub", "acq", "rec", "run", "condition", "pmc", "status"):
        if col not in tab:
            raise SystemExit(f"column {col} missing in {volumes_csv}")
    if tab.sid.duplicated().any():
        raise SystemExit("duplicate sid in volume table")
    bad = tab[[RUN_COND.get(r) != c for r, c in zip(tab.run, tab.condition)]]
    if len(bad):
        raise SystemExit(f"run/condition mismatch: {bad.sid.tolist()}")
    rows = []
    for r in tab.itertuples():
        st = out_root / r.sid / "stats" / STATS_NAME
        rec = {"sid": r.sid, "sub": r.sub, "condition": r.condition, "pmc": r.pmc, "rec": r.rec, "status": r.status}
        if st.is_file():
            vols = mmv.read_stats(st)
            rec.update({n: vols[n] for n in NAMES})
            rec["stats_file"] = True
        else:
            if r.status == "DONE":
                raise SystemExit(f"status DONE but no stats file: {st}")
            rec.update({n: np.nan for n in NAMES})
            rec["stats_file"] = False
        if r.status == "DONE":  # anchor: stats reader must reproduce the volume table
            for n, cols in ANCHOR.items():
                csv_ml = tab.loc[r.Index, list(cols)].sum() / 1000
                if not np.isclose(csv_ml, rec[n], atol=1e-5):
                    raise SystemExit(f"anchor failed {r.sid} {n}: csv {csv_ml} vs stats {rec[n]}")
        elif r.status != "FAILED":
            raise SystemExit(f"unknown status {r.status} for {r.sid}")
        rows.append(rec)
    return pd.DataFrame(rows)


def changes(wide: pd.DataFrame, flagged: set[str]) -> pd.DataFrame:
    still = wide[wide.condition == "still"]
    if (still.status != "DONE").any() or still.duplicated(["sub", "pmc"]).any():
        raise SystemExit("still scans must be DONE and unique per person x PMC")
    still = still.set_index(["sub", "pmc"])
    long = []
    for _, r in wide[wide.condition != "still"].iterrows():
        s = still.loc[(r["sub"], r.pmc)]
        hat = sum(r[n] for n in ("Hippocampus", "Amygdala", "Thalamus"))
        hat_ref = s.Hippocampus + s.Amygdala + s.Thalamus
        collapsed = bool(hat < COLLAPSE_FRACTION * hat_ref) if np.isfinite(hat) else False
        mr_screen = bool(change_pct(r.Amygdala, s.Amygdala) < MRART_SCREEN_PCT) if np.isfinite(r.Amygdala) else False
        for n in NAMES:
            v = r[n]
            long.append({"sid": r.sid, "sub": r["sub"], "condition": r.condition, "pmc": r.pmc, "rec": r.rec,
                         "status": r.status, "flagged": r.sid in flagged, "screen_collapsed": collapsed,
                         "screen_mrart_amygdala": mr_screen, "structure": n, "still_sid": s.sid, "still_ml": s[n],
                         "motion_ml": v, "change_pct": change_pct(v, s[n]),
                         "change_log": change_log(v, s[n])})
    return pd.DataFrame(long)


def variant_mask(long: pd.DataFrame, variant: str) -> pd.Series:
    failed = long.status == "FAILED"
    if variant == "a_all":
        return ~failed
    if variant == "b_failed_as_failure":
        return pd.Series(True, index=long.index)
    if variant == "c_without_flagged":
        return ~failed & ~long.flagged
    if variant == "d_without_screen":
        return ~failed & ~long.flagged & ~long.screen_collapsed
    raise ValueError(variant)


def summarise(long: pd.DataFrame) -> pd.DataFrame:
    out = []
    for variant in VARIANTS:
        use = long[variant_mask(long, variant)]
        for (cond, pmc, rec, n), g_all in long.groupby(["condition", "pmc", "rec", "structure"], sort=True):
            g = use[(use.condition == cond) & (use.pmc == pmc) & (use.rec == rec) & (use.structure == n)]
            x = g.change_pct.to_numpy(float)
            if np.isnan(x).any():
                raise SystemExit(f"NaN change inside variant {variant}: {g[g.change_pct.isna()].sid.tolist()}")
            lg = g.change_log.to_numpy(float)
            lg = lg[np.isfinite(lg)]
            gross = g_all.flagged | g_all.screen_collapsed | (g_all.status == "FAILED")
            out.append({"variant": variant, "condition": cond, "pmc": pmc, "rec": rec, "structure": n,
                        "short": SHORT.get(n, ""), "n_scans_in_cell": len(g_all), "n_used": len(x),
                        "n_people": g["sub"].nunique(), "n_missing": 0 if variant == "b_failed_as_failure"
                        else int((g_all.status == "FAILED").sum()),
                        "sd_pct": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
                        "mean_pct": float(np.mean(x)) if len(x) else np.nan,
                        "median_abs_pct": float(np.median(np.abs(x))) if len(x) else np.nan,
                        "sd_log": float(np.std(lg, ddof=1)) if len(lg) > 1 else np.nan, "n_log_finite": len(lg),
                        "n_gross_failed": int(gross.sum()), "frac_gross_failed": float(gross.mean()),
                        "n_flagged": int(g_all.flagged.sum()), "n_failed_status": int((g_all.status == "FAILED").sum()),
                        "n_screen_collapsed": int(g_all.screen_collapsed.sum()),
                        "n_screen_mrart_amygdala": int(g_all.screen_mrart_amygdala.sum())})
    return pd.DataFrame(out)


def repeat_noise(wide: pd.DataFrame) -> pd.DataFrame:
    s = wide[wide.condition == "still"].pivot(index="sub", columns="pmc", values=NAMES)
    out = []
    for n in NAMES:
        on, off = s[(n, "on")].to_numpy(float), s[(n, "off")].to_numpy(float)
        c = change_pct(on, off)
        lg = 100 * np.log(on / off)
        out.append({"structure": n, "short": SHORT.get(n, ""), "pair": "still PMC-on vs still PMC-off (rec-wore)",
                    "n_people": len(c), "sd_pct": float(np.std(c, ddof=1)), "mean_pct": float(np.mean(c)),
                    "median_abs_pct": float(np.median(np.abs(c))), "sd_log": float(np.std(lg, ddof=1)),
                    "within_person_sd_log": float(np.sqrt(np.mean(lg ** 2) / 2))})
    return pd.DataFrame(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volumes-csv", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True, help="FastSurfer subjects dir (one folder per sid)")
    p.add_argument("--flagged", nargs="+", required=True, help="scan ids flagged as gross failures by visual QC")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    need(a.volumes_csv, "file")
    need(a.out_root, "dir")
    if a.out.exists():
        raise SystemExit(f"output exists (old results stay untouched): {a.out}")
    wide = load(a.volumes_csv, a.out_root)
    unknown = set(a.flagged) - set(wide.sid)
    if unknown:
        raise SystemExit(f"flagged scan ids not in the table: {sorted(unknown)}")
    long = changes(wide, set(a.flagged))
    summ = summarise(long)
    rep = repeat_noise(wide)
    a.out.mkdir(parents=True)
    wide.to_csv(a.out / "volumes_wide.tsv", sep="\t", index=False, float_format="%.4f")
    long.to_csv(a.out / "change_long.tsv", sep="\t", index=False, float_format="%.4f")
    summ.to_csv(a.out / "motion_by_cell.tsv", sep="\t", index=False, float_format="%.4f")
    rep.to_csv(a.out / "repeat_noise_still_on_vs_off.tsv", sep="\t", index=False, float_format="%.4f")
    gross = long[long.structure == "Hippocampus"]
    gross = gross[gross.flagged | gross.screen_collapsed | (gross.status == "FAILED") | gross.screen_mrart_amygdala]
    gross[["sid", "condition", "pmc", "rec", "status", "flagged", "screen_collapsed", "screen_mrart_amygdala"]].to_csv(
        a.out / "gross_failures.tsv", sep="\t", index=False)
    cfg = {"script": "analysis/v20/ds004332_motion.py", "run_utc": datetime.now(timezone.utc).isoformat(),
           "volumes_csv": str(a.volumes_csv), "out_root": str(a.out_root), "stats_file": STATS_NAME,
           "flagged": sorted(a.flagged), "variants": list(VARIANTS), "collapse_fraction": COLLAPSE_FRACTION,
           "mrart_screen_pct": MRART_SCREEN_PCT,
           "change_definition": "100*(V_motion - V_still)/V_still (as mrart_motion_volumes.py); sd ddof=1",
           "baseline": "run-01 still, rec-wore, same person and same PMC setting (no wre still exists)",
           "n_scans": len(wide), "n_failed_status": int((wide.status == "FAILED").sum())}
    (a.out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"scans {len(wide)}, motion scans {long.sid.nunique()}, gross-failure list {len(gross)} -> {a.out}")


if __name__ == "__main__":
    main()
