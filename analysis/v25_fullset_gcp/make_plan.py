"""Job plans for the RQ4 full-set GCP run (2026-12-11): FreeSurfer 8 and FS 7.4 cross + classical longitudinal on
ON-Harmony, SAMSEG and FS 7.4 cross + longitudinal on SRPBS.

usage: python -I make_plan.py <out dir (restricted, local)>

Writes per VM role <out>/<role>/cases.tsv and <out>/<role>/jobs.tsv, plus <out>/plan_summary.json (counts only).
  cases.tsv: case_id <TAB> person <TAB> source (ONH: OpenNeuro relative path; SRPBS: tar member) <TAB> sha256
  jobs.tsv:  job_no <TAB> stage <TAB> priority <TAB> threads <TAB> person <TAB> case_or_tps <TAB> deps (job_no list)
SRPBS case ids carry subject ids: the files stay in the restricted output folder and the VM; nothing is printed.

Roles: onh-a / onh-b / onh-c (ON-Harmony people split in three groups, sized to the VMs), srpbs.
Stage priority follows Kate's order (2026-12-11): FS 8 > SAMSEG > FS 7.4 cross > FS 7.4 base > FS 7.4 long.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v24_rq4_srpbs"))
import make_cases as srpbs_cases  # noqa: E402

ONH_CASES = HERE.parent / "v24_rq4_onh" / "vm" / "cases.tsv"
SRPBS_MANIFEST = Path(r"C:\Projects\data\datasets\neuroimaging\srpbs-traveling-subjects\version-unverified"
                      r"\metadata\sha256_manifest_t1w.json")
# ON-Harmony people per VM: the smallest people (fewest scans) go to the small VMs so that every VM finishes
# FS 8 + FS 7.4 cross well inside its budget. onh-c c2d-standard-8: 1 person; onh-b c2d-standard-16: 2 people;
# onh-a n2-standard-96: the rest.
ONH_SMALL = {"onh-c": 1, "onh-b": 2}
PRIO = {"fs8": 1, "samseg": 2, "fs74x": 3, "fs74base": 4, "fs74long": 5}
# small ON-H VMs have slots for all their FS 8 and FS 7.4 cross jobs within ~13 h either way; starting the cross
# runs first lets the longitudinal chain (cross 7.2 h -> base 5.7 h -> long 3.8 h) finish inside the budget.
PRIO_SMALL = {"fs74x": 1, "fs8": 2, "samseg": 2, "fs74base": 3, "fs74long": 4}
THREADS = {"fs8": 1, "samseg": 4, "fs74x": 1, "fs74base": 2, "fs74long": 1}


def onh_cases() -> list[tuple[str, str, str, str]]:
    rows = []
    for line in ONH_CASES.read_text().splitlines():
        cid, rel, sha = line.split()
        rows.append((cid, cid.split("_")[0], rel, sha))
    if len(rows) != 165:
        raise SystemExit(f"ON-Harmony: {len(rows)} cases, expected 165")
    return rows


def srpbs_rows() -> list[tuple[str, str, str, str]]:
    man = json.loads(SRPBS_MANIFEST.read_text())
    paths = [PurePosixPath(k) for k in man if k.endswith("_T1w.nii.gz") and "/sourcedata/" in k]
    sel = srpbs_cases.select(paths)
    if len(sel) != srpbs_cases.EXPECTED:
        raise SystemExit(f"SRPBS: {len(sel)} cases, expected {srpbs_cases.EXPECTED}")
    return [(cid, person, str(p), man[str(p)]["sha256"]) for cid, person, _site, p in sel]


def split_people(rows) -> dict[str, list]:
    people: dict[str, list] = {}
    for r in rows:
        people.setdefault(r[1], []).append(r)
    order = sorted(people, key=lambda p: (len(people[p]), p))
    out, i = {}, 0
    for role, n in ONH_SMALL.items():
        out[role] = [r for p in order[i:i + n] for r in people[p]]
        i += n
    out["onh-a"] = [r for p in sorted(order[i:]) for r in people[p]]
    return out


def jobs_for(rows, stages: list[str], prio: dict[str, int] = PRIO) -> list[tuple]:
    jobs, n = [], 0
    cross_of: dict[str, list[int]] = {}

    def add(stage, person, what, deps=()):
        nonlocal n
        n += 1
        jobs.append((n, stage, prio[stage], THREADS[stage], person, what, ",".join(map(str, deps)) or "-"))
        return n

    for stage in ("fs8", "samseg", "fs74x"):
        if stage in stages:
            for cid, person, _, _ in rows:
                j = add(stage, person, cid)
                if stage == "fs74x":
                    cross_of.setdefault(person, []).append(j)
    if "fs74long" in stages:
        by_person: dict[str, list[str]] = {}
        for cid, person, _, _ in rows:
            by_person.setdefault(person, []).append(cid)
        for person, cids in sorted(by_person.items()):
            if len(cids) < 2:
                continue  # no template with one time point
            b = add("fs74base", person, ",".join(cids), cross_of[person])
            for cid in cids:
                add("fs74long", person, cid, [b])
    return jobs


def write(out: Path, role: str, rows, jobs) -> dict:
    d = out / role
    d.mkdir(parents=True, exist_ok=True)
    for name in ("cases.tsv", "jobs.tsv"):
        if (d / name).exists():
            raise SystemExit(f"{d / name} exists; not overwritten")
    with open(d / "cases.tsv", "w", newline="\n") as f:
        f.write("".join("\t".join(r) + "\n" for r in rows))
    with open(d / "jobs.tsv", "w", newline="\n") as f:
        f.write("".join("\t".join(map(str, j)) + "\n" for j in jobs))
    st: dict[str, int] = {}
    for j in jobs:
        st[j[1]] = st.get(j[1], 0) + 1
    return {"n_cases": len(rows), "n_people": len({r[1] for r in rows}), "jobs_per_stage": st}


def main(out: str) -> None:
    out_p = Path(out)
    summary = {}
    groups = split_people(onh_cases())
    for role, rows in groups.items():
        summary[role] = write(out_p, role, rows, jobs_for(rows, ["fs8", "fs74x", "fs74long"],
                                                         PRIO_SMALL if role in ONH_SMALL else PRIO))
    rows = srpbs_rows()
    summary["srpbs"] = write(out_p, "srpbs", rows, jobs_for(rows, ["samseg", "fs74x", "fs74long"]))
    (out_p / "plan_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
