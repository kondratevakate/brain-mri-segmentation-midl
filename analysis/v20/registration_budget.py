"""Registration part of the skull-measure SD per dataset (2026-12-10). Read-only on all inputs; nothing is refitted.

For each dataset: number of skull fits, number flagged (unstable 3-seed fit or skull-brain mismatch, the flags of
registration_failures.py), number repaired, SD before and after, and

    registration part = sqrt(SD_before^2 - SD_after^2)   (NaN when SD_after > SD_before; never forced to 0)

"After" means one of three things, written in the column `after_is`:
  repaired             the flagged fits were refitted and the refit replaces them (THP: v2 run of all 48 fits with the
                       repaired estimator; M4Raw: the 2 failed rigid fits rerun without the rigid step);
  excluded_not_repaired  no repair run exists; the flagged fits are dropped (ON-Harmony, SRPBS). Dropping fits also
                       drops real data, so this is an upper bound on what a repair would remove, not a measured repair;
  nothing_flagged      0 flagged fits; before = after (Maclaren, SIMON).

SD definitions are those of registration_failures.py (imported, not copied): scanner SD of person-centred site
means for THP, SRPBS and ON-Harmony; pooled within-person SD for M4Raw; the all-fits values are cross-checked
against registration_failures.tsv and the run summaries, and the script stops on any disagreement > 0.001.

Usage (all arguments required; the output folder must not exist):
  python -I registration_budget.py --failures-dir DIR --thp-v1 DIR --thp-v2 DIR --m4raw-full DIR
      --m4raw-rerun DIR --onharmony-all TSV --srpbs DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import registration_failures as rf  # noqa: E402

TOL = 1e-3
# dataset labels as written by registration_failures.py; one primary row per dataset (SRPBS YC1 and MR-ART are not
# skull-fit datasets of the budget: YC1 = same scans with another reference, MR-ART = motion pairs without a 3-seed flag)
LABELS = {"THP": "THP v1", "M4Raw": "M4Raw", "ON-Harmony": "ON-Harmony", "SRPBS": "SRPBS ref ATTd1 (primary)",
          "Maclaren": "Maclaren", "SIMON": "SIMON (54 skull-ok scans only)"}


def need(path: Path, kind: str) -> Path:
    if kind == "dir" and not path.is_dir() or kind == "file" and not path.is_file():
        raise SystemExit(f"missing input {kind}: {path}")
    return path


def check(name: str, got: float, want: float) -> None:
    if not np.isclose(got, want, atol=TOL, rtol=0):
        raise SystemExit(f"{name}: computed {got:.4f} vs file {want:.4f}")


def reg_part(before: float, after: float) -> float:
    return float(np.sqrt(before ** 2 - after ** 2)) if before >= after else float("nan")


def summary_scanner_sd(folder: Path) -> float:
    s = pd.read_csv(need(folder / "summary_stats.tsv", "file"), sep="\t")
    v = s[s["statistic"].str.startswith("scanner (site) SD, ON-Harmony") & (s["scans"] == "all")]["sd_pct"]
    if len(v) != 1:
        raise SystemExit(f"{folder}/summary_stats.tsv: expected one all-scans scanner SD row, got {len(v)}")
    return float(v.iloc[0])


def thp(v1: Path, v2: Path, frow: pd.Series) -> dict:
    fits1, a1, fn, _ = rf.run_folder_dataset("THP v1", v1, "sub-*/bone_vs_brain.tsv", "thp", float(frow["sd_all"]),
                                             None)
    fits2, a2, _, _ = rf.run_folder_dataset("THP v2", v2, "sub-*/bone_vs_brain.tsv", "thp", summary_scanner_sd(v2),
                                            None)
    if sorted(fits1["key"]) != sorted(fits2["key"]):
        raise SystemExit("THP v1 and v2 do not hold the same fits")
    flag1 = fits1["unstable"] | fits1["mismatch"]
    flag2 = fits2["unstable"] | fits2["mismatch"]
    saved = rf.boolcol(fits2["skull_brain_mismatch"])
    if not saved.equals(fits2["mismatch"].astype(bool)):
        raise SystemExit("THP v2: saved skull_brain_mismatch differs from the recomputed mismatch flag")
    before, after = fn(a1), fn(a2)
    check("THP before vs v1 summary_stats.tsv", before, summary_scanner_sd(v1))
    check("THP after vs v2 summary_stats.tsv", after, summary_scanner_sd(v2))
    still = set(fits2.loc[flag2, "key"])
    return dict(n_fits=len(fits1), n_flagged=int(flag1.sum()),
                n_repaired=int(sum(k not in still for k in fits1.loc[flag1, "key"])), n_flagged_after=len(still),
                sd_before=before, sd_after=after, after_is="repaired",
                note=f"all {len(fits2)} fits refitted with the v2 estimator ({v2.name}); nothing excluded")


def m4raw(full_dir: Path, rerun_dir: Path, frow: pd.Series) -> dict:
    full = rf.flag(rf.load_glob(full_dir, "m4raw*/skull_fit.tsv"), None)
    rer = rf.flag(rf.load_glob(rerun_dir, "*_norigid/skull_fit.tsv"), None)
    a = rf.with_refs(full)
    a["person"] = a["key"].str.split("_").str[0]
    a["y"] = rf.y_of(a["skull_cap_scale"])
    bad = sorted(full.loc[full["unstable"], "key"])
    rer = rer[rer["key"].isin(bad)]
    if sorted(rer["key"]) != bad:
        raise SystemExit(f"M4Raw: reruns {sorted(rer['key'])} do not cover the flagged fits {bad}")
    if rer["unstable"].any():
        raise SystemExit("M4Raw: a rerun is itself unstable")
    rer = rer.assign(person=rer["key"].str.split("_").str[0], y=rf.y_of(rer["skull_cap_scale"]), is_ref=False)
    after_rows = pd.concat([a[~a["key"].isin(bad)], rer], ignore_index=True)
    before, after = rf.pooled_sd(a), rf.pooled_sd(after_rows)
    check("M4Raw before vs registration_failures sd_all", before, float(frow["sd_all"]))
    check("M4Raw after vs registration_failures reported_sd", after, float(frow["reported_sd"]))
    return dict(n_fits=len(full), n_flagged=len(bad), n_repaired=len(rer), n_flagged_after=0, sd_before=before,
                sd_after=after, after_is="repaired",
                note=f"failed rigid fits rerun without the rigid step: {', '.join(bad)}; no mismatch flag (no brain column)")


def _oh_flags(oh: pd.DataFrame) -> pd.DataFrame:
    oh["unstable"] = rf.boolcol(oh["unstable"])
    oh["mismatch"] = ((oh["skull_cap_scale_volume_pct"].astype(float) - oh["brain_labels_pct"].astype(float)).abs()
                      > rf.MISMATCH_PCT) & ~oh["is_ref"]
    oh["y"] = 100 * np.log(oh["skull_cap"].astype(float))
    return oh


def _oh_replace(oh: pd.DataFrame, rep: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """ON-Harmony table with the v1 rows of `keys` replaced by the refits in `rep` (same reference required)."""
    new = oh.set_index("key").copy()
    for k in keys:
        r = rep.loc[k]
        if r["reference"] != new.loc[k, "reference"]:
            raise SystemExit(f"ON-Harmony repair {k}: reference {r['reference']} differs from v1 {new.loc[k, 'reference']}")
        for c in ("skull_cap_scale", "scale_range_3_seeds", "unstable", "skull_cap_scale_volume_pct", "brain_labels_pct"):
            new.loc[k, c] = r[c]
        new.loc[k, "skull_cap"] = float(r["skull_cap_scale"]) ** 3
    new = new.reset_index()
    new["unstable"] = new["unstable"].astype(str)
    return _oh_flags(new)


def onharmony(tsv: Path, frow: pd.Series, repair_dir: Path | None, repair_keys: list[str]) -> dict:
    oh = pd.read_csv(tsv, sep="\t")
    oh["is_ref"] = oh["key"] == oh["reference"]
    oh = _oh_flags(oh)
    flagged = oh["unstable"] | oh["mismatch"]
    before = rf.scanner_sd(oh)
    check("ON-Harmony before vs registration_failures sd_all", before, float(frow["sd_all"]))
    if repair_dir is None:
        after = rf.scanner_sd(oh[~flagged])
        return dict(n_fits=int((~oh["is_ref"]).sum()), n_flagged=int(flagged.sum()), n_repaired=0, n_flagged_after=np.nan,
                    sd_before=before, sd_after=after, after_is="excluded_not_repaired",
                    note=f"no repair run; {int(oh['unstable'].sum())} unstable + {int((oh['mismatch'] & ~oh['unstable']).sum())}"
                         f" mismatch-only fits dropped; without the unstable only: {rf.scanner_sd(oh[~oh['unstable']]):.4f}")
    rep = rf.load_glob(repair_dir, "*/bone_vs_brain.tsv").set_index("key")
    if (rep["script"] != "v2").any():
        raise SystemExit("ON-Harmony repair: not every refit was made with the v2 estimator")
    unknown = [k for k in repair_keys if k not in rep.index or k not in set(oh["key"])]
    if unknown:
        raise SystemExit(f"ON-Harmony repair keys missing from the repair folder or the v1 table: {unknown}")
    new = _oh_replace(oh, rep, repair_keys)
    after = rf.scanner_sd(new)
    flag_after = new["unstable"] | new["mismatch"]
    still = set(new.loc[flag_after, "key"])
    v1_flagged = set(oh.loc[flagged, "key"])
    extra = sorted(set(rep.index) - set(repair_keys))
    note = (f"refitted with the v2 estimator ({repair_dir.name}) and replacing the v1 fits: {', '.join(repair_keys)}; "
            f"the other {len(v1_flagged - set(repair_keys))} v1-flagged fits kept as fitted in v1 (not refitted); "
            f"nothing excluded; SD with every flagged fit dropped instead: {rf.scanner_sd(new[~flag_after]):.4f}")
    if extra:
        note += (f"; sensitivity, also replacing {', '.join(extra)} (refitted, not flagged in v1): "
                 f"{rf.scanner_sd(_oh_replace(oh, rep, repair_keys + extra)):.4f}")
    return dict(n_fits=int((~oh["is_ref"]).sum()), n_flagged=int(flagged.sum()),
                n_repaired=int(sum(k in v1_flagged and k not in still for k in repair_keys)),
                n_flagged_after=len(still), sd_before=before, sd_after=after, after_is="repaired", note=note)


def srpbs(folder: Path, frow: pd.Series) -> dict:
    fits, a, fn, _ = rf.run_folder_dataset("SRPBS", folder, "sub-*/bone_vs_brain.tsv", "srpbs", float(frow["sd_all"]),
                                           None)
    drop = a["unstable"].astype(bool) | a["mismatch"].fillna(False).astype(bool)
    before, after = fn(a), fn(a[~drop])
    check("SRPBS before vs registration_failures sd_all", before, float(frow["sd_all"]))
    mis = a["mismatch"].fillna(False).astype(bool)
    return dict(n_fits=len(fits), n_flagged=int((fits["unstable"] | fits["mismatch"]).sum()), n_repaired=0,
                n_flagged_after=np.nan, sd_before=before, sd_after=after, after_is="excluded_not_repaired",
                note=f"no repair run; all flagged fits dropped; without the mismatch fits only: {fn(a[~mis]):.4f}; "
                     f"without the unstable only: {fn(a[~a['unstable'].astype(bool)]):.4f}")


def unflagged(name: str, frow: pd.Series) -> dict:
    if int(frow["n_unstable_or_mismatch"]) != 0:
        raise SystemExit(f"{name}: expected 0 flagged fits in registration_failures.tsv")
    sd = float(frow["sd_all"])
    return dict(n_fits=int(frow["n_fits"]), n_flagged=0, n_repaired=0, n_flagged_after=0, sd_before=sd, sd_after=sd,
                after_is="nothing_flagged", note="0 flagged fits; SD read from registration_failures.tsv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("failures-dir", "thp-v1", "thp-v2", "m4raw-full", "m4raw-rerun", "onharmony-all", "srpbs", "out"):
        p.add_argument(f"--{k}", required=True, type=Path)
    p.add_argument("--onharmony-repair", required=True, type=Path,
                   help="folder of v2 refits (<key>/bone_vs_brain.tsv) or 'none'")
    p.add_argument("--onharmony-repair-keys", required=True,
                   help="comma-separated keys whose v1 fit the refit replaces, or 'none'")
    a = p.parse_args()
    for k in ("failures_dir", "thp_v1", "thp_v2", "m4raw_full", "m4raw_rerun", "srpbs"):
        need(getattr(a, k), "dir")
    need(a.onharmony_all, "file")
    # explicit either way (no silent default): 'none' = no ON-Harmony repair run, flagged fits are excluded
    if (str(a.onharmony_repair) == "none") != (a.onharmony_repair_keys == "none"):
        raise SystemExit("--onharmony-repair and --onharmony-repair-keys must both be 'none' or both be given")
    oh_rep = None if str(a.onharmony_repair) == "none" else need(a.onharmony_repair, "dir")
    oh_keys = [] if oh_rep is None else [k for k in a.onharmony_repair_keys.split(",") if k]
    if oh_rep is not None and not oh_keys:
        raise SystemExit("--onharmony-repair-keys is empty")
    if a.out.exists():
        raise SystemExit(f"output folder exists, refusing to overwrite: {a.out}")
    fails = pd.read_csv(need(a.failures_dir / "registration_failures.tsv", "file"), sep="\t").set_index("dataset")
    missing = [v for v in LABELS.values() if v not in fails.index]
    if missing:
        raise SystemExit(f"registration_failures.tsv lacks rows {missing}")
    f = {k: fails.loc[v] for k, v in LABELS.items()}
    res = {"THP": thp(a.thp_v1, a.thp_v2, f["THP"]), "M4Raw": m4raw(a.m4raw_full, a.m4raw_rerun, f["M4Raw"]),
           "ON-Harmony": onharmony(a.onharmony_all, f["ON-Harmony"], oh_rep, oh_keys), "SRPBS": srpbs(a.srpbs, f["SRPBS"]),
           "Maclaren": unflagged("Maclaren", f["Maclaren"]), "SIMON": unflagged("SIMON", f["SIMON"])}
    rows = []
    for k, r in res.items():
        # flag counts come from registration_failures.tsv; the recount from the run files must agree
        if (r["n_fits"], r["n_flagged"]) != (int(f[k]["n_fits"]), int(f[k]["n_unstable_or_mismatch"])):
            raise SystemExit(f"{k}: recount {r['n_fits']} fits / {r['n_flagged']} flagged vs registration_failures.tsv "
                             f"{int(f[k]['n_fits'])} / {int(f[k]['n_unstable_or_mismatch'])}")
        rows.append(dict(dataset=k, measure="skull", n_fits=r["n_fits"], n_flagged=r["n_flagged"],
                         n_repaired=r["n_repaired"], n_flagged_after=r["n_flagged_after"], sd_before_pct=r["sd_before"],
                         sd_after_pct=r["sd_after"], registration_part_pct=reg_part(r["sd_before"], r["sd_after"]),
                         after_is=r["after_is"], note=r["note"]))
    out = pd.DataFrame(rows)
    a.out.mkdir(parents=True)
    out.to_csv(a.out / "registration_budget.tsv", sep="\t", index=False, float_format="%.4f")
    (a.out / "run_config.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(a).items()}, "script": str(Path(__file__).resolve()),
         "total_fits": int(out["n_fits"].sum()), "total_flagged": int(out["n_flagged"].sum())}, indent=2))
    print(out.drop(columns=["note"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"total: {int(out['n_flagged'].sum())} flagged of {int(out['n_fits'].sum())} fits")


if __name__ == "__main__":
    main()
