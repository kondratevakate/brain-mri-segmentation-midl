"""ds004332 skull-reference fits for the Fig 1 motion cell (nod / PMC off / wore), 2026-12-10. Post hoc.

Fig 1 drew the ds004332 skull cell as "n.m." because no skull reference had been fitted on ds004332. This script
fits it with the v2 estimator (analysis/skull_bone_vs_brain_v2.py, unchanged: three v1 starts plus the brain-mask
start, lowest shell metric wins, scale = median of three similarity fits with different sampling seeds), i.e. the
estimator of the THP v2 run and the ON-Harmony repair.

Cell definition (same as the MR-ART skull cells of budget_sources_v2.py and the ds004332 brain cells of
v20/ds004332_motion.py): each person's nod scan (run-02, acq-mpragepmcoff, rec-wore) is fitted against the same
person's still scan (run-01, acq-mpragepmcoff, rec-wore); skull change = skull_cap_scale_volume_pct =
100 (scale^3 - 1) (simple percent); the drawn number is the SD (ddof=1) over the 22 people.

QC flags (those of v20/registration_budget.py / registration_failures.py; QC flags, not exclusion rules):
  unstable  = range of the three seed scales > 0.002 (written by the fit script);
  mismatch  = |skull change - brain label volume change| > 5 percentage points (recomputed and checked against the
              saved skull_brain_mismatch column).

Steps (all settings are required arguments):
  pairs      --change-long TSV --out-tsv TSV          (cell pairs from ds004332_motion's change_long.tsv)
  run        --pairs TSV --fs-out DIR --avatar-src DIR --fit-script PY --fits-dir DIR --lanes N --itk-threads N
             [--only sub-XX ...]                      (one fit-script call per person, own folder, never overwritten)
  summarize  --pairs TSV --fits-dir DIR --out DIR     (cell SD, flags, QC sheets)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CELL = dict(condition="nod", pmc="off", rec="wore")
N_PEOPLE = 22
UNSTABLE_RANGE = 0.002
MISMATCH_PCT = 5.0


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_pairs(change_long: pd.DataFrame, n_people: int = N_PEOPLE) -> pd.DataFrame:
    """One row per person: motion sid, still sid, for the nod / PMC off / wore cell."""
    c = change_long
    sel = c[(c["condition"] == CELL["condition"]) & (c["pmc"] == CELL["pmc"]) & (c["rec"] == CELL["rec"])]
    p = sel[["sub", "sid", "still_sid", "status"]].drop_duplicates().copy()
    p["sub"] = p["sub"].astype(str).str.zfill(2)
    if p["sub"].duplicated().any():
        raise SystemExit("more than one scan per person in the cell")
    if len(p) != n_people:
        raise SystemExit(f"cell has {len(p)} people, expected {n_people}")
    for _, r in p.iterrows():
        if not (r["sid"].startswith(f"sub-{r['sub']}_acq-mpragepmcoff_rec-wore_run-02")
                and r["still_sid"] == f"sub-{r['sub']}_acq-mpragepmcoff_rec-wore_run-01"):
            raise SystemExit(f"unexpected pair {r['sid']} / {r['still_sid']}")
    return p.rename(columns={"sid": "motion_sid"}).sort_values("sub").reset_index(drop=True)


def cmd_pairs(a) -> None:
    p = make_pairs(pd.read_csv(a.change_long, sep="\t", dtype={"sub": str}))
    a.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    if a.out_tsv.exists():
        raise SystemExit(f"exists, not overwritten: {a.out_tsv}")
    p.to_csv(a.out_tsv, sep="\t", index=False)
    print(f"{len(p)} pairs -> {a.out_tsv}")


def cmd_run(a) -> None:
    pairs = pd.read_csv(a.pairs, sep="\t", dtype={"sub": str})
    if a.only:
        pairs = pairs[pairs["sub"].map(lambda s: f"sub-{s}").isin(a.only)]
        if len(pairs) != len(a.only):
            raise SystemExit(f"--only {a.only}: {len(pairs)} found")
    todo = [r for _, r in pairs.iterrows() if not (a.fits_dir / f"sub-{r['sub']}").exists()]
    skipped = len(pairs) - len(todo)
    a.fits_dir.mkdir(parents=True, exist_ok=True)
    log = a.fits_dir.parent / "progress.log"
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(a.itk_threads), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0, done = time.time(), []

    def one(r):
        name = f"sub-{r['sub']}"
        s = time.time()
        with open(a.fits_dir / f"{name}.log", "w") as fh:
            rc = subprocess.run([sys.executable, "-I", "-u", str(a.fit_script), str(a.fs_out), str(a.avatar_src),
                                 str(a.fits_dir / name), "yes", r["still_sid"], r["motion_sid"]],
                                stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        done.append(time.time() - s)
        el = time.time() - t0
        eta = el / len(done) * (len(todo) - len(done))
        line = f"{now()} {name} exit {rc} seconds {time.time() - s:.0f} done {len(done)}/{len(todo)} eta_min {eta / 60:.1f}"
        with open(log, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)
        return rc

    with open(log, "a") as fh:
        fh.write(f"{now()} start {len(todo)} fits ({skipped} already present, skipped) lanes {a.lanes} "
                 f"itk_threads {a.itk_threads}\n")
    with ThreadPoolExecutor(a.lanes) as ex:
        codes = list(ex.map(one, todo))
    bad = sum(c != 0 for c in codes)
    with open(log, "a") as fh:
        fh.write(f"{now()} end, {bad} non-zero exits\n")
    if bad:
        raise SystemExit(f"{bad} fits failed; see {log}")


def flag(fits: pd.DataFrame) -> pd.DataFrame:
    f = fits.copy()
    f["unstable"] = f["unstable"].astype(str).str.lower().map({"true": True, "false": False})
    if f["unstable"].isna().any():
        raise SystemExit("unstable column is not boolean")
    if not f["unstable"].equals(f["scale_range_3_seeds"].astype(float) > UNSTABLE_RANGE):
        raise SystemExit("saved unstable flag differs from the seed-range rule")
    f["mismatch"] = (f["skull_cap_scale_volume_pct"].astype(float) - f["brain_labels_pct"].astype(float)).abs() > MISMATCH_PCT
    saved = f["skull_brain_mismatch"].astype(str).str.lower() == "true"
    if not saved.equals(f["mismatch"]):
        raise SystemExit("saved skull_brain_mismatch differs from the recomputed flag")
    f["flagged"] = f["unstable"] | f["mismatch"]
    return f


def cell_sd(fits: pd.DataFrame) -> dict:
    x = fits["skull_cap_scale_volume_pct"].astype(float).to_numpy()
    y = fits.loc[~fits["flagged"], "skull_cap_scale_volume_pct"].astype(float).to_numpy()
    return dict(sd_pct=float(np.std(x, ddof=1)), n=len(x), mean_pct=float(x.mean()),
                median_abs_pct=float(np.median(np.abs(x))),
                sd_log=float(np.std(300 * np.log(fits["skull_cap_scale"].astype(float)), ddof=1)),
                n_flagged=int(fits["flagged"].sum()), n_unstable=int(fits["unstable"].sum()),
                n_mismatch=int(fits["mismatch"].sum()),
                sd_pct_unflagged=float(np.std(y, ddof=1)) if len(y) > 1 else float("nan"), n_unflagged=len(y))


def qc_sheets(fits: pd.DataFrame, fits_dir: Path, out: Path, per_sheet: int = 6) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    rows = fits.sort_values(["flagged", "sub"], ascending=[False, True]).to_dict("records")
    for i in range(0, len(rows), per_sheet):
        chunk = rows[i:i + per_sheet]
        fig, axes = plt.subplots(len(chunk), 1, figsize=(13, 4.3 * len(chunk)), squeeze=False)
        for ax, r in zip(axes[:, 0], chunk):
            ax.imshow(plt.imread(fits_dir / f"sub-{r['sub']}" / "qc_bone_alignment.png"))
            ax.axis("off")
            tag = ("FLAGGED " + ("unstable " if r["unstable"] else "") + ("mismatch" if r["mismatch"] else "")) \
                if r["flagged"] else "not flagged"
            ax.set_title(f"sub-{r['sub']} nod vs still (PMC off, wore): skull {r['skull_cap_scale_volume_pct']:+.2f}%, "
                         f"brain {r['brain_labels_pct']:+.2f}%, seed range {r['scale_range_3_seeds']:.4f}, "
                         f"start {r['registration_start']} -- {tag}", fontsize=10,
                         color="#b00020" if r["flagged"] else "black", loc="left")
        fig.tight_layout()
        p = out / f"qc_sheet_{i // per_sheet + 1}.png"
        fig.savefig(p, dpi=80)
        plt.close(fig)
        paths.append(p)
    return paths


def cmd_summarize(a) -> None:
    pairs = pd.read_csv(a.pairs, sep="\t", dtype={"sub": str})
    rows = []
    for _, r in pairs.iterrows():
        t = pd.read_csv(a.fits_dir / f"sub-{r['sub']}" / "bone_vs_brain.tsv", sep="\t")
        if len(t) != 1 or t["key"].iloc[0] != r["motion_sid"] or t["reference"].iloc[0] != r["still_sid"]:
            raise SystemExit(f"sub-{r['sub']}: fit file does not match the pair")
        t.insert(0, "sub", r["sub"])
        rows.append(t)
    fits = flag(pd.concat(rows, ignore_index=True))
    a.out.mkdir(parents=True, exist_ok=False)
    fits.to_csv(a.out / "fits_flagged.tsv", sep="\t", index=False, float_format="%.5f")
    s = cell_sd(fits)
    s.update(cell="ds004332 nod / PMC off / wore", definition="SD (ddof=1) of skull_cap_scale_volume_pct = "
             "100 (scale^3 - 1) vs the same person's still scan (as MR-ART skull cells, budget_sources_v2.py)",
             estimator="skull_bone_vs_brain_v2.py", flagged_keys=list(fits.loc[fits["flagged"], "key"]))
    pd.DataFrame([{k: v for k, v in s.items() if k != "flagged_keys"}]).to_csv(
        a.out / "skull_cell.tsv", sep="\t", index=False, float_format="%.4f")
    sheets = qc_sheets(fits, a.fits_dir, a.out)
    s["qc_sheets"] = [str(p) for p in sheets]
    s["run_utc"] = now()
    (a.out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--change-long", type=Path, required=True)
    p.add_argument("--out-tsv", type=Path, required=True)
    p = sub.add_parser("run")
    for k in ("pairs", "fs-out", "avatar-src", "fit-script", "fits-dir"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--lanes", type=int, required=True)
    p.add_argument("--itk-threads", type=int, required=True)
    p.add_argument("--only", nargs="+")
    p = sub.add_parser("summarize")
    for k in ("pairs", "fits-dir", "out"):
        p.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    {"pairs": cmd_pairs, "run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
