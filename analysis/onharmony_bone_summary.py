"""Skull-cap repeat SD and scanner-offset SD in ON-Harmony, with the budget-table formulas.

Skull-cap volume of a scan = similarity scale ** 3 relative to the person's reference scan (reference = 1).
The table formulas work on y = 100 * ln(volume); before any skull number they must reproduce all brain
values of the table from contrast_volumes.tsv, otherwise the script stops.

  repeat SD  = SD of y inside each (person x scanner) cell with >= 2 scans; median over the 9 cells
  scanner SD = y minus the person's mean over all scans; mean per scanner (>= 2 scans); SD of those means
               (as contrast_offset_multi.py, column offset_sd_raw)

A second definition (budget_covariance.onharmony_sets: percent from the mean, scanner offsets from cell
means) is printed as a sensitivity check; it does not reproduce the table's scanner values.

Usage:
  python -I onharmony_bone_summary.py check <contrast_volumes.tsv>
  python -I onharmony_bone_summary.py summary <contrast_volumes.tsv> <bone_full_dir> <new_out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_covariance as bc  # noqa: E402

GE_MR750 = bc.GE_MR750
TABLE_REPEAT = [0.90, 1.46, 0.84, 0.64, 0.48, 1.44]    # order of bc.STRUCTURES
TABLE_SCANNER = [2.91, 3.17, 1.59, 1.58, 2.03, 3.11]
TABLE_SCANNER_NO_MR750 = [0.82, 0.97, 1.01, 1.46, 1.13, 1.65]
N_FITS = 145


def repeat_sd_per_cell(d, columns):
    cell = d["person"] + "|" + d["group"]
    many = cell.map(cell.value_counts()) >= 2
    return (100 * np.log(d.loc[many, columns])).groupby(cell[many]).std(ddof=1)


def scanner_means(d, columns):
    y = 100 * np.log(d[columns])
    y = y - y.groupby(d["person"]).transform("mean")
    big = d["group"].value_counts()
    return y.groupby(d["group"]).mean().loc[sorted(big[big >= 2].index)]


def spreads(d, columns):
    cells = repeat_sd_per_cell(d, columns)
    return pd.DataFrame({
        "repeat SD, median over cells": cells.median(),
        "scanner SD, all scanners": scanner_means(d, columns).std(ddof=1),
        "scanner SD, without GE MR750": scanner_means(d[d["group"] != GE_MR750], columns).std(ddof=1),
    })


def spreads_alternative(d, columns):
    bc.STRUCTURES = columns
    sets = bc.onharmony_sets(d)
    rep = sets["ON-Harmony repeats (same scanner)"].groupby("cell")[columns].std(ddof=1).median()
    scan = {tag: sets[f"ON-Harmony scanner offsets, {tag}"].groupby("group")[columns].mean().std(ddof=1)
            for tag in ("all 8 scanners", "without GE MR750")}
    return pd.DataFrame({"repeat SD, median over cells": rep, "scanner SD, all scanners": scan["all 8 scanners"],
                         "scanner SD, without GE MR750": scan["without GE MR750"]})


def check(contrast_tsv):
    columns = list(bc.STRUCTURES)
    d = bc.load_contrast_volumes(Path(contrast_tsv))
    table = spreads(d, columns)
    n_cells = len(repeat_sd_per_cell(d, columns))
    print(table.round(3).to_string())
    print(f"repeat cells: {n_cells}")
    want = np.array([TABLE_REPEAT, TABLE_SCANNER, TABLE_SCANNER_NO_MR750]).T
    if not (n_cells == 9 and np.array_equal(table.to_numpy().round(2), want)):
        raise SystemExit("table NOT reproduced")
    print("table reproduced: all 18 values")


def load_bone(bone_dir):
    files = sorted(Path(bone_dir).glob("sub-*/bone_vs_brain.tsv"))
    fits = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    if len(fits) != N_FITS or fits["key"].duplicated().any():
        raise SystemExit(f"expected {N_FITS} unique fits, found {len(fits)} ({fits['key'].nunique()} unique)")
    refs = pd.DataFrame({"key": fits["reference"].unique()})
    refs["reference"], refs["skull_cap_scale"], refs["scale_range_3_seeds"], refs["unstable"] = refs["key"], 1.0, 0.0, False
    d = pd.concat([fits, refs], ignore_index=True)
    parts = d["key"].str.extract(r"^(?P<person>sub-\d+)_ses-(?P<group>[A-Z0-9]{7})(?P<rep>\d{3})$")
    if parts.isna().any().any():
        raise SystemExit("unparsed scan key")
    d = pd.concat([d, parts], axis=1)
    d["skull_cap"] = d["skull_cap_scale"] ** 3
    return d


def summary(contrast_tsv, bone_dir, out_dir):
    check(contrast_tsv)
    d = load_bone(bone_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    unstable = d[d["unstable"].astype(bool)]
    print(f"\n{len(d)} scans, {d['person'].nunique()} people; unstable fits (seed range > 0.002): {len(unstable)}")
    cols = ["skull_cap"]
    variants = [("table formulas", "all", spreads(d, cols)), ("budget_covariance", "all", spreads_alternative(d, cols))]
    if len(unstable):
        print(unstable[["key", "skull_cap_scale", "scale_range_3_seeds"]].to_string(index=False))
        variants.append(("table formulas", "without unstable", spreads(d[~d["unstable"].astype(bool)], cols)))
    table = pd.concat([t.assign(definition=a, scans=b) for a, b, t in variants])
    cell_sd = repeat_sd_per_cell(d, cols)
    print("\nskull cap, percent:")
    print(table.to_string())
    print("\nrepeat SD per cell:")
    print(cell_sd.to_string())
    for tag, keep in [("all_scanners", d), ("without_GE_MR750", d[d["group"] != GE_MR750])]:
        means = scanner_means(keep, cols).assign(n_scans=keep["group"].value_counts())
        print(f"\nscanner mean offsets, {tag}:")
        print(means.to_string())
        means.to_csv(out_dir / f"scanner_means_{tag}.tsv", sep="\t")
    table.to_csv(out_dir / "skull_cap_spreads.tsv", sep="\t")
    cell_sd.to_csv(out_dir / "repeat_sd_per_cell.tsv", sep="\t")
    d.to_csv(out_dir / "skull_cap_all_scans.tsv", sep="\t", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "summary":
        summary(*sys.argv[2:])
    else:
        sys.exit(__doc__)
