"""Coronal hippocampus overlays for the SRPBS RQ4 segmenters (local QC; PNGs stay in the restricted folder).

usage:
  python -I qc_overlays.py case  --seg-root <folder> --case-index <i> --out <png>      one case, 4 tools (smoke)
  python -I qc_overlays.py picks --seg-root <folder> --volumes <volumes_long.tsv> --out-dir <new dir>
`picks`: per tool, the typical, best and worst case by the hippocampal deviation of that tool from the median
of all segmenters in the volumes table on the same scan (|100 ln(v / median)|: median, smallest, largest), one PNG per tool.
Panels name the site and the deviation, never the subject. The image is resampled into the grid of each
segmentation (linear), and the slice is the coronal slice through the centre of the hippocampus label.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rq4_srpbs as rs  # noqa: E402

TOOLS = rs.NEW4


def hippo_ids(tool: str, seg_root: Path) -> list[int]:
    if tool in ("synthseg", "tigerbx"):
        return [17, 53]
    m = tool.split("_")[1]
    labels = json.loads((seg_root / "labels" / f"brainchop_{m}_colormap.json").read_text())["labels"]
    want = {"mindmap": ["Hippocampus"], "mindsnap": ["Left-Hippocampus", "Right-Hippocampus"]}[m]
    return [labels.index(n) for n in want]


def seg_file(tool: str, d: Path) -> Path:
    pat = {"synthseg": "synthseg.nii.gz", "tigerbx": "*_tseg.nii.gz", "brainchop_mindmap": "mindmap.nii.gz",
           "brainchop_mindsnap": "mindsnap.nii.gz"}[tool]
    hits = sorted(d.glob(pat))
    if len(hits) != 1:
        raise FileNotFoundError(f"{len(hits)} files for {tool}")
    return hits[0]


def win_path(wsl: str) -> Path:
    if not wsl.startswith("/mnt/"):
        raise ValueError("expected a /mnt/<drive>/ path")
    drive = wsl[5]
    return Path(f"{drive.upper()}:/{wsl[7:]}")


def coronal(img_path: Path, seg_path: Path, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    seg = nib.as_closest_canonical(nib.load(str(seg_path)))
    img = nib.load(str(img_path))
    if img.ndim > 3:
        img = img.slicer[..., 0]
    img_r = resample_from_to(img, (seg.shape[:3], seg.affine), order=1)
    lab = np.asarray(seg.dataobj).astype(np.int32)
    mask = np.isin(lab, ids)
    if not mask.any():
        raise ValueError("no hippocampus voxels")
    j = int(round(np.argwhere(mask)[:, 1].mean()))          # RAS: axis 1 = anterior-posterior (coronal slice)
    im = np.asarray(img_r.dataobj)[:, j, :].T[::-1]
    mk = mask[:, j, :].T[::-1]
    return im, mk


def panel(ax, im, mk, title):
    lo, hi = np.percentile(im[im > 0], [1, 99.5]) if (im > 0).any() else (0, 1)
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
    ax.contour(mk.astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=0.8)
    ys, xs = np.nonzero(mk)
    if len(xs):
        cx, cy = xs.mean(), ys.mean()
        ax.set_xlim(cx - 60, cx + 60)
        ax.set_ylim(cy + 45, cy - 45)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def cases(seg_root: Path) -> list[tuple[str, str]]:
    return [tuple(ln.split(" ", 1)) for ln in (seg_root / "cases.tsv").read_text().splitlines() if ln.strip()]


def cmd_case(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cid, wsl = cases(a.seg_root)[a.case_index]
    _, site = rs.parse_case(cid)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, t in zip(axs, TOOLS):
        im, mk = coronal(win_path(wsl), seg_file(t, a.seg_root / t / cid), hippo_ids(t, a.seg_root))
        panel(ax, im, mk, f"{rs.LABEL[t]} (site {site})")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


def picks(vol: pd.DataFrame, tools: list) -> pd.DataFrame:
    """Per new tool in `tools`: typical / best / worst person-site cell by |deviation from the median of all
    tools in `vol` on that cell| (log %)."""
    h = vol[vol.structure == "hippocampus"].pivot_table(index=["person", "scanner"], columns="tool", values="ml")
    h = h.dropna()
    med = np.exp(np.log(h).median(axis=1))
    rows = []
    for t in tools:
        dev = 100 * np.log(h[t] / med)
        a = dev.abs().sort_values()
        for kind, idx in (("best", a.index[0]), ("typical", a.index[len(a) // 2]), ("worst", a.index[-1])):
            rows.append({"tool": t, "kind": kind, "person": idx[0], "scanner": idx[1], "dev_logpct": dev[idx]})
    return pd.DataFrame(rows)


def cmd_picks(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if a.out_dir.exists():
        raise SystemExit(f"{a.out_dir} exists")
    vol = pd.read_csv(a.volumes, sep="\t", dtype={"scanner": str})
    tools = a.tools.split(",")
    if any(t not in TOOLS or t not in set(vol.tool) for t in tools):
        raise SystemExit(f"--tools must be new tools present in {a.volumes}")
    k = vol.tool.nunique()
    pk = picks(vol, tools)
    lut = {rs.parse_case(c): (c, w) for c, w in cases(a.seg_root)}
    a.out_dir.mkdir(parents=True)
    pk.to_csv(a.out_dir / "picks_private.tsv", sep="\t", index=False, float_format="%.2f")   # local only
    for t in tools:
        q = pk[pk.tool == t]
        fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.4))
        for ax, (_, r) in zip(axs, q.iterrows()):
            cid, wsl = lut[(r.person, r.scanner)]
            im, mk = coronal(win_path(wsl), seg_file(t, a.seg_root / t / cid), hippo_ids(t, a.seg_root))
            panel(ax, im, mk, f"{r.kind}: site {r.scanner}, {r.dev_logpct:+.1f}% vs {k}-tool median")
        fig.suptitle(f"{rs.LABEL[t]}: hippocampus (red), coronal", fontsize=9)
        fig.tight_layout()
        fig.savefig(a.out_dir / f"qc_hippocampus_{t}.png", dpi=150)
        plt.close(fig)
    print(pk.drop(columns=["person"]).round(2).to_string(index=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("case")
    c.add_argument("--seg-root", required=True, type=Path)
    c.add_argument("--case-index", required=True, type=int)
    c.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("picks")
    p.add_argument("--seg-root", required=True, type=Path)
    p.add_argument("--volumes", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--tools", required=True, help="comma list of new tools to show")
    a = ap.parse_args(argv)
    (cmd_case if a.cmd == "case" else cmd_picks)(a)


if __name__ == "__main__":
    main()
