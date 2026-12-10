"""A-thpsites (v20): THP site -> scanner table from the saved T1w sidecar table (no image is opened).

Joins thp_t1w_sidecar_table.tsv (one row per T1w sidecar: Manufacturer, ManufacturersModelName,
MagneticFieldStrength, RepetitionTime, EchoTime, FlipAngle, voxel size) with manifest.tsv (site code = group,
include flag of the RQ5 set) and writes one row per site code: scanner(s), acquisition parameters, scans in the RQ5
set and excluded (0.6 mm), people, person-site pairs with repeats. It also checks whether a site code ever maps to
more than one scanner model (the paper says "a site is one scanner").

InstitutionName, DeviceSerialNumber, StationName, SoftwareVersions and InversionTime are empty in every sidecar
(counted and written to the output), so the site codes cannot be mapped to institutions or to individual devices
from the sidecars.

    python -I thp_site_scanner_table.py --sidecars TSV --manifest TSV --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

EMPTY_CHECK = ["InstitutionName", "DeviceSerialNumber", "StationName", "SoftwareVersions", "InversionTime"]


def fmt(x: pd.Series) -> str:
    u = sorted(set(x.dropna().astype(str)))
    return "; ".join(u) if u else "not stated"


def main() -> None:
    p = argparse.ArgumentParser()
    for a in ("--sidecars", "--manifest", "--out"):
        p.add_argument(a, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    s = pd.read_csv(a.sidecars, sep="\t")
    m = pd.read_csv(a.manifest, sep="\t")
    s["scan"] = "sub-" + s["sub"] + "_ses-" + s["ses"] + "_run-" + s["run"].map("{:02d}".format)
    j = m.merge(s, on="scan", how="left", validate="one_to_one")
    if j["Manufacturer"].isna().any():
        raise SystemExit(f"{int(j['Manufacturer'].isna().sum())} manifest scans have no sidecar row")
    empty = {c: int(s[c].notna().sum()) for c in EMPTY_CHECK}
    rows = []
    for g, d in j.groupby("group"):
        inc = d[d["include"]]
        reps = inc.groupby(["person", "session"]).size()
        rows.append(dict(site_code=g, manufacturer=fmt(d["Manufacturer"]), model=fmt(d["ManufacturersModelName"]),
                         field_T=fmt(d["MagneticFieldStrength"]), n_models=d["ManufacturersModelName"].nunique(),
                         TR_s=fmt(inc["RepetitionTime"].round(5)), TE_s=fmt(inc["EchoTime"].round(5)),
                         flip_deg=fmt(inc["FlipAngle"]), voxel_mm_rq5=fmt(inc["vox"]),
                         n_scans_rq5=len(inc), n_scans_excluded=int((~d["include"]).sum()),
                         n_people_rq5=inc["person"].nunique(), sessions_per_person=fmt(
                             inc.groupby("person")["session"].nunique()),
                         person_session_pairs_with_repeats=int((reps > 1).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "thp_site_scanner_table.tsv", sep="\t", index=False)
    print(t.to_string(index=False))
    print("non-empty counts of identifying fields:", empty)
    (a.out / "run_config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(a).items()},
                                                       "nonempty_fields": empty,
                                                       "n_sidecars": len(s), "n_manifest": len(m)}, indent=2))


if __name__ == "__main__":
    main()
