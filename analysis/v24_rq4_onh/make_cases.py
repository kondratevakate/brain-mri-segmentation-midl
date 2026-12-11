"""Write the ON-Harmony case list for the RQ4 segmenter run: one line per T1w, "<case_id> <relative path> <sha256>".

usage: python -I make_cases.py <dataset version root> <out.tsv>
The relative path is the BIDS path under the OpenNeuro ds004712 root (the VM fetches it from the public S3 bucket and
checks the sha256 from the local manifest metadata/sha256_manifest_t1w.json). case_id = sub-X_ses-Y (same as the
FastSurfer run folder names). Refuses to overwrite.
"""
import json
import sys
from pathlib import Path


def main(root: str, out: str) -> None:
    root, out = Path(root), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    man = json.loads((root / "metadata" / "sha256_manifest_t1w.json").read_text(encoding="utf-8"))
    rows = []
    for rel, rec in sorted(man.items()):
        if not rel.endswith("_T1w.nii.gz"):
            continue
        cid = Path(rel).name.replace("_T1w.nii.gz", "")
        rows.append(f"{cid} {rel} {rec['sha256']}")
    if len(rows) != 165:
        raise SystemExit(f"expected 165 T1w, found {len(rows)}")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} cases -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
