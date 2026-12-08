"""Write a run_fs.sh list (sid, WSL input path, tag) for ds004332 MPRAGE scans.

Usage: python -I make_list.py <raw_root (Windows path)> <out.tsv> smoke|all
smoke = three scans spanning best, typical and worst motion seen on the 2026-12-07 QC sheet:
  sub-05 still / PMC off (clean), sub-01 nod / PMC off (mild), sub-05 shake / PMC off / no reacquisition (worst).
all = every MPRAGE (22 people x 10 conditions).
"""
import glob
import os
import sys

SMOKE = [
    "sub-05_acq-mpragepmcoff_rec-wore_run-01_T1w",
    "sub-01_acq-mpragepmcoff_rec-wore_run-02_T1w",
    "sub-05_acq-mpragepmcoff_rec-wore_run-03_T1w",
]


def to_wsl(path: str) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    if len(p) < 2 or p[1] != ":":
        raise ValueError(f"expected a Windows drive path, got {path}")
    return f"/mnt/{p[0].lower()}{p[2:]}"


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[3] not in {"smoke", "all"}:
        print(__doc__, file=sys.stderr)
        return 2
    root, out, mode = sys.argv[1:]
    files = sorted(glob.glob(os.path.join(root, "sub-*", "anat", "sub-*_acq-mprage*_T1w.nii")))
    stems = {os.path.basename(f)[: -len(".nii")]: f for f in files}
    names = SMOKE if mode == "smoke" else sorted(stems)
    missing = [n for n in names if n not in stems]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    with open(out, "w", newline="\n") as fh:
        for n in names:
            fh.write(f"{n}\t{to_wsl(stems[n])}\tmprage\n")
    print(out, len(names), "scans")
    return 0


if __name__ == "__main__":
    sys.exit(main())
