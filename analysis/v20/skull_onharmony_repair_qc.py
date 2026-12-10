"""QC sheet of the ON-Harmony skull-reference repair (2026-12-10): for each refitted scan, the v1 render (bone_full_v1)
above the v2 render (skull_onharmony_repair_v1_20261210). Same row layout as skull_reg_qc_flagged_sheet.py, whose
functions are reused. Read-only on all inputs; nothing is refitted.

Usage (all arguments required; the output file must not exist):
  python -I skull_onharmony_repair_qc.py <ON-Harmony bone_full_v1 dir> <repair dir> <out png> <key> [<key> ...]
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import skull_reg_qc_flagged_sheet as qs  # noqa: E402


def main(v1_dir, rep_dir, out_png, keys):
    out_png = Path(out_png)
    if out_png.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {out_png}")
    rows, n = [], 0
    for key in keys:
        sub = key.split("_ses-")[0]
        v1 = qs.bvb_record("ON-Harmony", "bone_full_v1 (v1 estimator)", Path(v1_dir) / sub / "bone_vs_brain.tsv", key)
        v2 = qs.bvb_record("ON-Harmony", "repair v2 (brain-mask start)", Path(rep_dir) / key / "bone_vs_brain.tsv", key)
        for rec, tag in ((v1, "v1"), (v2, "v2")):
            n += 1
            rec |= {"flag_v1": v1["flag_now"], "group": "flagged" if v1["flag_now"] != "none" else "reference",
                    "dataset": f"ON-Harmony {tag}"}
            img = qs.crop_bvb(rec).resize((823, 409))
            row = Image.new("RGB", (qs.LABEL_W + 823 + 10, 409 + 6), "#888888")
            row.paste(qs.label(rec, n), (0, 3)); row.paste(img, (qs.LABEL_W + 5, 3))
            rows.append(row)
    head_h = 60
    sheet = Image.new("RGB", (rows[0].width, head_h + sum(r.height for r in rows)), "white")
    ImageDraw.Draw(sheet).text((12, 12), "ON-Harmony skull-reference repair: each scan v1 (above) and v2 (below). "
                               "Left image: moving scan after the rigid shell alignment, blue = reference skin outline. "
                               "Right: difference.", fill="black", font=qs.font(18))
    y = head_h
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(out_png)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
