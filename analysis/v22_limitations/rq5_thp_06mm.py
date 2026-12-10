"""THP 0.6 mm scans: protocol contrast and an exploratory RQ5 variant (Limitations item 1).

Preregistration (PREREGISTRATION_extension.md, section 2.3, v0.13): "The 12 scans of the 0.6 mm protocol at one site
(4 people) are excluded from the primary test and reported separately as a protocol contrast (RQ2b)."

Steps (all settings are required arguments):

  contrast  Per person with 0.6 mm scans (DART site only): offset = mean over the 0.6 mm runs of 100 ln V minus 100 ln V
            of the same person's 1.1 mm DART run (same session). Mean, SD over people, and the within-person SD of the
            0.6 mm repeats (pooled). This is the pre-specified protocol contrast (RQ2b).
  rq5       Exploratory, post hoc: the RQ5 fit of thp_person_by_scanner.fit (REML person + site + person:site +
            residual on 100 ln V, observed SD sqrt(site + ps + residual), percentile bootstrap over the 5 people) on
            the scan set given by --variant, against the same ON-Harmony predictions:
              add_as_site   all 65 scans; the 0.6 mm DART runs form their own acquisition setting (9 settings)
              replace_dart  the 0.6 mm runs replace the 1.1 mm DART run of the 4 people who have them (61 scans)
            Bootstrap draws reproduce the primary stream exactly: one generator seeded with --seed, n_boot draws per
            structure in STRUCTURES order, people in the order of first appearance (same as the primary fit). The
            structures are fitted in parallel (--workers).
            Anchor: the point estimate of the primary scan set (53 scans, saved volumes) must reproduce the saved
            primary observed SD; 0.6 mm volumes are read with thp_person_by_scanner.load_seg / the same labels, and the
            loader must reproduce the saved volume of every 1.1 mm DART scan.

    python -I rq5_thp_06mm.py contrast|rq5 --manifest TSV --fs-out DIR --primary-volumes TSV --primary-verdict TSV
        --onh-components TSV --repo CHECKOUT --prereg-tag prereg-v0.14 --out DIR
        [rq5: --variant add_as_site|replace_dart --n-boot 2000 --seed 20261209 --workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "thp_rq5"))
sys.path.insert(0, str(HERE.parent))
import thp_person_by_scanner as thp  # noqa: E402
import budget_covariance as bc  # noqa: E402

STRUCTURES = thp.STRUCTURES
FINE_GROUP = "DART06"


def fine_volumes(man: pd.DataFrame, fs_out: Path) -> pd.DataFrame:
    fine = man[~man["include"].astype(bool)].copy()
    if len(fine) != 12 or set(fine["group"]) != {"DART"}:
        raise SystemExit(f"expected 12 excluded DART scans, got {len(fine)} in {sorted(set(fine['group']))}")
    v = thp.volumes(fine, fs_out)
    v["voxel_mm"] = fine["voxel_mm"].to_numpy()
    return v


def check_loader(man: pd.DataFrame, fs_out: Path, primary: pd.DataFrame) -> None:
    dart = man[man["include"].astype(bool) & (man["group"] == "DART")]
    v = thp.volumes(dart, fs_out).set_index("scan")
    p = primary.set_index("scan").loc[v.index, STRUCTURES]
    diff = float((v[STRUCTURES] - p).abs().to_numpy().max())
    if diff > 1e-9:
        raise SystemExit(f"anchor: loader differs from saved primary volumes by {diff}")


def protocol_contrast(primary: pd.DataFrame, fine: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for person, f in fine.groupby("person"):
        ref = primary[(primary["person"] == person) & (primary["group"] == "DART")]
        if len(ref) != 1:
            raise SystemExit(f"{person}: expected one 1.1 mm DART scan, got {len(ref)}")
        for s in STRUCTURES:
            lf = 100 * np.log(f[s].to_numpy(float))
            rows.append(dict(person=person, structure=s, n_fine=len(f),
                             offset_pct=float(lf.mean() - 100 * np.log(float(ref[s].iloc[0]))),
                             fine_repeat_ss=float(((lf - lf.mean()) ** 2).sum()), fine_repeat_df=len(f) - 1))
    per = pd.DataFrame(rows)
    summ = []
    for s, g in per.groupby("structure", sort=False):
        summ.append(dict(structure=s, n_people=len(g), mean_offset_pct=g.offset_pct.mean(),
                         sd_offset_pct=g.offset_pct.std(ddof=1), min_offset_pct=g.offset_pct.min(),
                         max_offset_pct=g.offset_pct.max(),
                         fine_repeat_sd_pct=float(np.sqrt(g.fine_repeat_ss.sum() / g.fine_repeat_df.sum()))))
    return per.drop(columns=["fine_repeat_ss", "fine_repeat_df"]), pd.DataFrame(summ)


def variant_data(primary: pd.DataFrame, fine: pd.DataFrame, variant: str) -> pd.DataFrame:
    f = fine[["scan", "person", "group", "session", "run"] + STRUCTURES].copy()
    if variant == "add_as_site":
        f["group"] = FINE_GROUP
        d = pd.concat([primary, f])
    elif variant == "replace_dart":
        drop = (primary["group"] == "DART") & primary["person"].isin(f["person"].unique())
        d = pd.concat([primary[~drop], f])
    else:
        raise SystemExit(f"unknown variant {variant}")
    order = {p: k for k, p in enumerate(primary["person"].unique())}
    return d.sort_values("person", key=lambda x: x.map(order), kind="stable").reset_index(drop=True)


def boot_structure(args):
    d, s, picks = args
    out = []
    for pick in picks:
        bd = pd.concat([d[d["person"] == q].assign(person=f"b{k}") for k, q in enumerate(pick)])
        c, _ = bc.fit_vc(bd, s, True)
        out.append([c["person"], c["scanner"], c["ps"], c["residual"]])
    return s, out


def rq5(d: pd.DataFrame, comp: pd.DataFrame, n_boot: int, seed: int, workers: int) -> pd.DataFrame:
    from multiprocessing import Pool
    people = d["person"].unique()
    rng = np.random.default_rng(seed)
    picks = {s: [rng.choice(people, len(people), replace=True) for _ in range(n_boot)] for s in STRUCTURES}
    t0 = time.time()
    with Pool(workers) as pool:
        boots = dict(pool.map(boot_structure, [(d, s, picks[s]) for s in STRUCTURES]))
    print(f"bootstrap {n_boot} x {len(STRUCTURES)} in {time.time() - t0:.0f} s", flush=True)
    rows = []
    for s in STRUCTURES:
        c, _ = bc.fit_vc(d, s, True)
        obs = [thp.observed_sd(dict(zip(("person", "scanner", "ps", "residual"), b))) for b in boots[s]]
        for r in thp.verdict_rows(s, thp.observed_sd(c), obs, comp):
            r.update(site_sd=float(np.sqrt(max(c["scanner"], 0))), ps_sd=float(np.sqrt(max(c["ps"], 0))),
                     residual_sd=float(np.sqrt(max(c["residual"], 0))), n_scans=len(d), n_boot=n_boot, seed=seed)
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("step", choices=["contrast", "rq5"])
    for k in ("--manifest", "--fs-out", "--primary-volumes", "--primary-verdict", "--onh-components", "--repo", "--out"):
        a.add_argument(k, required=True, type=Path)
    a.add_argument("--prereg-tag", required=True)
    a.add_argument("--variant", choices=["add_as_site", "replace_dart"])
    a.add_argument("--n-boot", type=int)
    a.add_argument("--seed", type=int)
    a.add_argument("--workers", type=int)
    x = a.parse_args()
    if x.step == "rq5" and None in (x.variant, x.n_boot, x.seed, x.workers):
        raise SystemExit("rq5 needs --variant, --n-boot, --seed and --workers")
    thp.require_frozen(x.repo, x.prereg_tag)
    man = pd.read_csv(x.manifest, sep="\t")
    primary = pd.read_csv(x.primary_volumes, sep="\t")
    pver = pd.read_csv(x.primary_verdict, sep="\t")
    comp = pd.read_csv(x.onh_components, sep="\t")
    for s in STRUCTURES:                                         # anchor: primary point estimate
        c, _ = bc.fit_vc(primary, s, True)
        saved = float(pver.loc[pver["structure"] == s, "observed_sd_pct"].iloc[0])
        if abs(thp.observed_sd(c) - saved) > 1e-9:
            raise SystemExit(f"anchor: primary observed SD {s} {thp.observed_sd(c)} != saved {saved}")
    check_loader(man, x.fs_out, primary)
    fine = fine_volumes(man, x.fs_out)
    x.out.mkdir(parents=True, exist_ok=False)
    fine.to_csv(x.out / "thp_volumes_06mm.tsv", sep="\t", index=False)
    if x.step == "contrast":
        per, summ = protocol_contrast(primary, fine)
        per.to_csv(x.out / "protocol_contrast_per_person.tsv", sep="\t", index=False, float_format="%.4f")
        summ.to_csv(x.out / "protocol_contrast_summary.tsv", sep="\t", index=False, float_format="%.4f")
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        label = "pre-specified protocol contrast (RQ2b), preregistration section 2.3; run 2026-12-10"
    else:
        d = variant_data(primary, fine, x.variant)
        res = rq5(d, comp, x.n_boot, x.seed, x.workers)
        res.to_csv(x.out / f"rq5_{x.variant}.tsv", sep="\t", index=False, float_format="%.4f")
        print(res[res.role == "primary"][["structure", "predicted_sd_pct", "observed_sd_pct", "ci_lo", "ci_hi", "result"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        label = "exploratory, post hoc: RQ5 rule on a scan set the preregistration excludes"
    (x.out / "provenance.json").write_text(json.dumps({"argv": sys.argv, "label": label}, indent=2))


if __name__ == "__main__":
    main()
