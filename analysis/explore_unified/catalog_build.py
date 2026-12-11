"""Render the feature catalog table from catalog_spec.py and the smoke review outputs (explore 4).

Decision rules (applied in this order; the reason is written into the table):
  1. manual override in the spec: drop_invalid, drop_coverage, redundant, keep_meta, candidate;
  2. smoke coverage < 0.30 (non-M4Raw smoke scans)            -> drop (coverage);
  3. fewer than 2 distinct values                               -> drop (constant);
  4. |Spearman| >= 0.95 with an earlier kept feature            -> drop (duplicate of X);
  5. otherwise keep.
Source keys resolve to the verified reference table (--refs, columns key, citation, doi); an unverified key is shown
as 'physics reasoning (literature not verified)' so no unverified citation reaches the file.
usage: python -I catalog_build.py --review <smoke review dir> --refs <refs tsv> --out <markdown fragment>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder from sys.path
from catalog_spec import S, STRUCTS, TABLE_STRUCTS  # noqa: E402


def expand() -> list[dict]:
    out = []
    for e in S:
        if "<s>" in e["pattern"]:
            out += [{**e, "feature": e["pattern"].replace("<s>", s)} for s in STRUCTS]
        elif "<t>" in e["pattern"]:
            out += [{**e, "feature": e["pattern"].replace("<t>", s)} for s in TABLE_STRUCTS]
        else:
            out.append({**e, "feature": e["pattern"]})
    return out


def fmt(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.3g}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra", type=Path, nargs="*", default=[],
                   help="per-scan tsv(s) with extra columns computed on the same smoke scans (joined on scan_key)")
    a = p.parse_args()
    summ = pd.read_csv(a.review / "smoke_feature_summary.tsv", sep="\t").set_index("feature")
    sc = pd.read_csv(a.review / "mrart_features_vs_score.tsv", sep="\t").set_index("feature")
    m = pd.read_csv(a.review / "smoke_features_merged.tsv", sep="\t", low_memory=False)
    m = m[m.dataset != "M4Raw"]
    if "flag_not_volumetric_t1" in m.columns:  # e.g. 2D thick-slice T1: excluded from every analysis, so from the rules too
        m = m[m.flag_not_volumetric_t1.astype(str).str.lower() != "true"]
    for x in a.extra:
        e = pd.read_csv(x, sep="\t")
        e = e[[c for c in e.columns if c not in m.columns or c == "scan_key"]]
        m = m.merge(e, on="scan_key", how="left")
    print(f"rules applied on {len(m)} smoke scans")
    refs = pd.read_csv(a.refs, sep="\t").set_index("key")
    entries = expand()
    kept: list[str] = []
    rows = []
    for e in entries:
        f = e["feature"]
        ov = e["override"]
        in_m = f in m.columns
        cov = float(m[f].notna().mean()) if in_m else 0.0
        nun = int(m[f].nunique()) if in_m else 0
        numeric = in_m and pd.api.types.is_numeric_dtype(m[f])
        if ov == "drop_invalid":
            dec = "drop (not validated)"
        elif ov == "drop_coverage":
            dec = f"drop (coverage {cov:.2f})"
        elif ov == "redundant":
            dec = "drop (redundant by construction)"
        elif ov == "candidate":
            dec = "candidate (not computed; add to the extractor before the full run only with Kate's OK)"
        elif ov == "keep_meta":
            dec = "keep (stratifier / metadata)"
        elif cov < 0.30:
            dec = f"drop (coverage {cov:.2f} on smoke)" if in_m else "drop (not computed on smoke)"
        elif nun < 2:
            dec = "drop (constant on smoke)"
        else:
            dup = None
            if numeric:
                for k in kept:
                    if k in m.columns and pd.api.types.is_numeric_dtype(m[k]):
                        pair = m[[f, k]].dropna()
                        if len(pair) > 10 and abs(pair[f].rank().corr(pair[k].rank())) >= 0.95:
                            dup = k
                            break
            dec = f"drop (duplicate of {dup}, |rho| >= 0.95)" if dup else "keep"
            if not dup:
                kept.append(f)
        src = e["source"]
        if src in ("physics", "design"):
            src_txt = {"physics": "physics reasoning", "design": "study design"}[src]
        elif src in refs.index:
            src_txt = f"[{src}]({refs.loc[src, 'doi']})" if isinstance(refs.loc[src, "doi"], str) else src
        elif src == "verified table":
            src_txt = "verified introduction-year table"
        else:
            src_txt = "physics reasoning (literature not verified)"
        smoke = "-"
        if f in summ.index:
            r = summ.loc[f]
            smoke = (f"cov {r.coverage:.2f}; med {fmt(r['median'])} [IQR {fmt(r.iqr)}]; "
                     f"B/W {fmt(r.between_over_within_var)}")
        if f in sc.index:
            smoke += f"; MR-ART score rho {fmt(sc.loc[f, 'rho_score'])}, within-subj {fmt(sc.loc[f, 'rho_score_within_subject'])}"
        rows.append(dict(family=e["family"], feature=f, definition=e["definition"], rationale=e["rationale"],
                         source=src_txt, smoke=smoke, decision=dec))
    df = pd.DataFrame(rows)
    df.to_csv(a.out.with_suffix(".tsv"), sep="\t", index=False)
    lines = []
    for fam, g in df.groupby("family", sort=False):
        lines += [f"\n### {fam} ({len(g)} features, {int((g.decision.str.startswith('keep')).sum())} kept)\n",
                  "| feature | definition | rationale | source | smoke behaviour | decision |", "|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| `{r.feature}` | {r.definition} | {r.rationale} | {r.source} | {r.smoke} | {r.decision} |")
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.decision.str.split(" ").str[0].value_counts().to_dict(), len(df))


if __name__ == "__main__":
    main()
