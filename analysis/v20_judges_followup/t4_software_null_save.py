"""Task 4 (v20 judges follow-up): save the software-version placebo ("75% of the ways to cut by date") to files.

Source of the paper number (midl27.tex line 266): analysis/budget_followups.py cmd_software_null at 72c8bd0, which
prints the result to stdout only. This script (1) runs that function unchanged, writing its own software_pairs.tsv
into OUT/software_null_original/ and its stdout to OUT/t4_software_null_stdout.txt, and (2) recomputes the same
F statistics with the same code (load_scans, per_session, same models and cut enumeration) to save every date cut
(t4_software_null_cuts.tsv) and a one-row summary (t4_software_null_summary.tsv). The run fails if (2) does not
reproduce the numbers printed by (1).

    python -I -X utf8 t4_software_null_save.py --analysis DIR --placebo-out DIR --out DIR
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("analysis", "placebo-out", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.analysis))
    import statsmodels.formula.api as smf
    from budget_followups import cmd_software_null, load_scans, per_session

    orig = a.out / "software_null_original"
    if orig.exists() or (a.out / "t4_software_null_summary.tsv").exists():
        raise SystemExit("outputs exist; results are never overwritten")
    orig.mkdir(parents=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cmd_software_null(str(a.placebo_out), str(orig))
    txt = buf.getvalue()
    (a.out / "t4_software_null_stdout.txt").write_text(txt, encoding="utf-8")
    m_ = re.search(r"observed F ([\d.]+); device with most versions: (\d+) sessions, (\d+) versions; (\d+) cuts by "
                   r"date; share with F >= observed ([\d.]+); median F ([\d.]+)", txt)
    if not m_:
        raise SystemExit("could not parse cmd_software_null output")

    s = load_scans(str(a.placebo_out), "SIMON")
    m = per_session(s).merge(s.groupby("session", as_index=False).agg(date=("date", "first")), on="session")
    mm = m[m.groupby("dev").session.transform("size") >= 2].copy()

    def F(d, col):
        f0 = smf.ols("hippocampus ~ C(dev) + years", data=d).fit()
        f1 = smf.ols(f"hippocampus ~ C({col}) + years", data=d).fit()
        return ((f0.ssr - f1.ssr) / (f0.df_resid - f1.df_resid)) / (f1.ssr / f1.df_resid)

    obs = F(mm, "group")
    nver = mm.groupby("dev").group.nunique()
    top = nver.idxmax()
    dd = mm[mm.dev == top].sort_values("date")
    n, k = len(dd), dd.group.nunique()
    rest = mm[mm.dev != top].copy()
    rest["g2"] = rest.group
    # the version boundaries themselves, as cut positions in date order
    lab_true = pd.factorize(dd.group)[0]
    true_cuts = tuple(i for i in range(1, n) if lab_true[i] != lab_true[i - 1])
    rows = []
    for cuts in itertools.combinations(range(1, n), k - 1):
        lab = np.zeros(n, int)
        for c in cuts:
            lab[c:] += 1
        aa = dd.copy()
        aa["g2"] = [f"T{x}" for x in lab]
        rows.append(dict(cuts=" ".join(map(str, cuts)), F=F(pd.concat([rest, aa]), "g2"),
                         is_version_cut=cuts == true_cuts))
    cuts_df = pd.DataFrame(rows)
    fs = cuts_df.F.to_numpy()
    summ = dict(observed_F=obs, n_sessions_top_device=n, n_versions_top_device=k, n_cuts=len(fs),
                share_F_ge_observed=float(np.mean(fs >= obs - 1e-9)), median_F=float(np.median(fs)),
                n_sessions_model=len(mm), n_devices=mm.dev.nunique(),
                version_cuts_monotone_in_date=bool(len(true_cuts) == k - 1),
                source="analysis/budget_followups.py cmd_software_null (72c8bd0), placebo_exposures_v1/scans.tsv")
    chk = [(float(m_.group(1)), round(obs, 2)), (int(m_.group(2)), n), (int(m_.group(3)), k),
           (int(m_.group(4)), len(fs)), (float(m_.group(5)), round(summ["share_F_ge_observed"], 3)),
           (float(m_.group(6)), round(summ["median_F"], 2))]
    for printed, mine in chk:
        if abs(printed - mine) > 1e-9:
            raise SystemExit(f"recomputation differs from cmd_software_null: {printed} vs {mine}")
    cuts_df.to_csv(a.out / "t4_software_null_cuts.tsv", sep="\t", index=False, float_format="%.5f")
    pd.DataFrame([summ]).to_csv(a.out / "t4_software_null_summary.tsv", sep="\t", index=False, float_format="%.4f")
    print(txt.splitlines()[0])
    print(summ)


if __name__ == "__main__":
    main()
