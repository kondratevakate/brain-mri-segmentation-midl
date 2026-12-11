"""Case list for the RQ4 segmenter run on SRPBS travelling subjects (local only, nothing leaves the machine).

Selection rule (rq4_costing.md, the cells of rq4_confound_plots.load_srpbs): the 10 sites of SRPBS_SITES
(ATV stands for ATR; the ATT cycles are the same image as ATV and are not used), one T1w per person and site,
and the duplicate cells of sub-02/sub-03 at YC2 and UTO dropped. 10 x 9 - 4 = 86 scans. sub-07 SWA stays in
the case list although its FreeSurfer 8 stats file is empty; the analysis drops cells a tool lacks.

usage: python -I make_cases.py <raw sourcedata dir> <wsl prefix for C:/> <out dir>
  e.g. <wsl prefix> = /mnt/c  (the Windows path C:/x/y becomes /mnt/c/x/y)
Writes <out>/cases.tsv (case_id, WSL input path; no header, the format of segextra/cases.sh) and
<out>/cases_summary.json (counts only). Case ids carry subject ids: the files stay in the local, restricted
output folder and are never printed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v23_rq4"))
import rq4_confound_plots as rp  # noqa: E402

EXPECTED = 86


def select(paths: list[Path]) -> list[tuple[str, str, str, Path]]:
    """paths: T1w NIfTI files sub-XX/ses-siteSSS/anat/*.nii.gz. Returns (case_id, person, site, path)."""
    cells: dict[tuple[str, str], list[Path]] = {}
    for p in paths:
        subj = p.parts[-4]
        ses = p.parts[-3]
        if not (subj.startswith("sub-") and ses.startswith("ses-site")):
            raise ValueError(f"unexpected layout: {p.parts[-4:]}")
        site = ses[len("ses-site"):len("ses-site") + 3]
        if site not in rp.SRPBS_SITES:
            continue
        person = "p" + subj.split("-")[1]
        if (person, site) in rp.SRPBS_DUPLICATE_CELLS:
            continue
        cells.setdefault((person, site), []).append(p)
    out = []
    for (person, site), ps in sorted(cells.items()):
        if len(ps) != 1:
            raise ValueError(f"{len(ps)} T1w images for one person-site cell (site {site})")
        p = ps[0]
        out.append((f"{p.parts[-4]}_{p.parts[-3]}", person, site, p))
    return out


def to_wsl(p: Path, prefix: str) -> str:
    # Git Bash rewrites a bare /mnt/c argument into "C:/Program Files/Git/mnt/c" (seen 2026-12-10); refuse it.
    if not prefix.startswith("/") or ":" in prefix:
        raise ValueError(f"WSL prefix must be a POSIX path such as /mnt/c, got {prefix!r} "
                         "(under Git Bash set MSYS_NO_PATHCONV=1)")
    s = str(p.resolve()).replace("\\", "/")
    if len(s) < 2 or s[1] != ":":
        raise ValueError("expected a Windows drive path")
    return f"{prefix.rstrip('/')}/{s[3:]}" if s[0].lower() == "c" else f"/mnt/{s[0].lower()}/{s[3:]}"


def main(raw: str, prefix: str, out: str) -> None:
    raw_p, out_p = Path(raw), Path(out)
    rows = select(sorted(raw_p.glob("sub-*/ses-site*/anat/*_T1w.nii.gz")))
    if len(rows) != EXPECTED:
        raise SystemExit(f"{len(rows)} cases, expected {EXPECTED}")
    out_p.mkdir(parents=True, exist_ok=True)
    if (out_p / "cases.tsv").exists():
        raise SystemExit("cases.tsv exists; not overwritten")
    # newline="\n": a Windows CRLF ends every WSL path with \r and no tool finds its input (seen 2026-12-10)
    with open(out_p / "cases.tsv", "w", newline="\n") as f:
        f.write("".join(f"{c} {to_wsl(p, prefix)}\n" for c, _, _, p in rows))
    sites = sorted({s for _, _, s, _ in rows})
    summary = {"n_cases": len(rows), "n_people": len({p for _, p, _, _ in rows}), "n_sites": len(sites),
               "sites": sites, "per_site": {s: sum(1 for r in rows if r[2] == s) for s in sites},
               "rule": "10 sites (ATV for ATR), one T1w per person-site, sub-02/03 YC2+UTO duplicates dropped"}
    (out_p / "cases_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
