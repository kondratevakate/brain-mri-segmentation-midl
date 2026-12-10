"""Visual QC sheet of flagged skull-reference registration fits (read-only on all inputs).

Crops existing QC renders (qc_bone_alignment.png: one row per fit, 3 panels; qc_skull_fit.png for M4Raw)
into one sheet, one row per fit, with a label column. No registration is rerun.

Usage:
  python -I skull_reg_qc_flagged_sheet.py <D project dir> <ON-Harmony bone_full_v1 dir> <out dir>
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROWS_PER_SHEET = 17
LABEL_W = 560
SEED_RANGE_LIMIT = 0.002
MISMATCH_PCT = 5.0


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("no TrueType font found")


def read_bvb(path):
    d = pd.read_csv(path, sep="\t")
    d["row_index"] = range(len(d))
    d["src_png"] = str(Path(path).parent / "qc_bone_alignment.png")
    d["n_rows"] = len(d)
    return d


def bvb_record(dataset, run, path, key, note=""):
    d = read_bvb(path)
    r = d.loc[d["key"] == key]
    if len(r) != 1:
        raise KeyError(f"{key} not found once in {path}")
    r = r.iloc[0]
    skull, brain, rng = float(r["skull_cap_scale_volume_pct"]), float(r["brain_labels_pct"]), float(r["scale_range_3_seeds"])
    reasons = []
    if rng > SEED_RANGE_LIMIT:
        reasons.append("unstable")
    if abs(skull - brain) > MISMATCH_PCT:
        reasons.append("mismatch")
    return dict(dataset=dataset, run=run, scan=key, reference=r["reference"], skull_pct=skull, brain_pct=brain,
                seed_range=rng, flag_now=" + ".join(reasons) or "none", note=note, kind="bvb",
                src_png=r["src_png"], src_row=int(r["row_index"]), src_n_rows=int(r["n_rows"]))


def m4raw_record(run, folder, note=""):
    d = pd.read_csv(Path(folder) / "skull_fit.tsv", sep="\t").iloc[0]
    rng = float(d["scale_range_3_seeds"])
    return dict(dataset="M4Raw", run=run, scan=d["key"], reference=d["reference"],
                skull_pct=float(d["skull_cap_scale_volume_pct"]), brain_pct=float("nan"), seed_range=rng,
                flag_now="unstable" if rng > SEED_RANGE_LIMIT else "none", note=note, kind="m4raw",
                src_png=str(Path(folder) / "qc_skull_fit.png"), src_row=0, src_n_rows=1)


def crop_bvb(rec):
    im = Image.open(rec["src_png"]).convert("RGB")
    w, h = im.size
    rh = h / rec["src_n_rows"]
    if abs(rh - 408.5) > 3:
        raise ValueError(f"unexpected row height {rh:.1f} in {rec['src_png']}")
    y0, y1 = round(rec["src_row"] * rh), round((rec["src_row"] + 1) * rh)
    return im.crop((round(w / 3), y0, w, y1))  # panels 2 (moved + reference skin) and 3 (difference)


def crop_m4raw(rec):
    im = Image.open(rec["src_png"]).convert("RGB")
    if im.size != (1170, 765):
        raise ValueError(f"unexpected M4Raw QC size {im.size}")
    # middle (moved + reference skin) and right (difference) columns, sagittal and coronal rows stacked
    sag_mid, cor_mid = im.crop((395, 150, 777, 355)), im.crop((395, 438, 777, 643))
    sag_dif, cor_dif = im.crop((781, 150, 1163, 355)), im.crop((781, 438, 1163, 643))
    out = Image.new("RGB", (823, 409), "white")
    out.paste(sag_mid, (15, 0)); out.paste(cor_mid, (15, 204))
    out.paste(sag_dif, (426, 0)); out.paste(cor_dif, (426, 204))
    return out


def label(rec, idx):
    img = Image.new("RGB", (LABEL_W, 409), "white")
    dr = ImageDraw.Draw(img)
    f_big, f = font(22), font(17)
    col = "#b00020" if rec["group"] == "flagged" else "#1b5e20"
    dr.text((12, 10), f"{idx}. {rec['dataset']}  [{rec['group']}]", fill=col, font=f_big)
    scan = rec["scan"]
    lines = [scan[:52], scan[52:]] if len(scan) > 52 else [scan]
    lines += [f"ref: {rec['reference']}", f"run: {rec['run']}", "",
              f"flag in failure list (v1): {rec['flag_v1']}", f"flag in this run: {rec['flag_now']}",
              f"skull offset: {rec['skull_pct']:+.2f} %",
              "brain change: " + ("NA (not saved)" if pd.isna(rec["brain_pct"]) else f"{rec['brain_pct']:+.2f} %"),
              f"3-seed scale range: {rec['seed_range']:.5f}"]
    if rec["note"]:
        lines.append(rec["note"])
    y = 46
    for t in lines:
        dr.text((12, y), t, fill="black", font=f)
        y += 24
    return img


def main(proj, onh_dir, out_dir):
    D, ONH, out = Path(proj), Path(onh_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    flags = pd.read_csv(D / "registration_failures_v1_20261210" / "per_fit_flags.tsv", sep="\t")
    flags = flags[~flags["dataset"].str.contains("MR-ART|YC1")]
    flagged = flags[(flags["unstable"] == 1) | (flags["mismatch"] == 1)]
    if len(flagged) != 28:
        raise ValueError(f"expected 28 flagged fits, found {len(flagged)}")

    def v1flag(r):
        return " + ".join(n for n in ("unstable", "mismatch") if r[n] == 1)

    recs = []
    thp2, thp1 = D / "skull_thp_v2_20261210", D / "skull_thp_v1_20261209"
    srp = D / "skull_srpbs_full_v1_20261209"
    for _, r in flagged.iterrows():
        key, ds = r["scan_id"], r["dataset"]
        sub = key.split("_ses-")[0]
        if ds.startswith("THP"):
            rec = bvb_record("THP", "skull_thp_v2_20261210 (current)", thp2 / sub / "bone_vs_brain.tsv", key,
                             note=f"v1 values: skull {r['skull_pct']:+.2f} %, brain {r['brain_pct']:+.2f} %")
            recs.append(rec | {"flag_v1": v1flag(r), "group": "flagged"})
            if key == "sub-THP0002_ses-THP0002DART1_run-01":
                rec = bvb_record("THP", "skull_thp_v1_20261209 (old)", thp1 / sub / "bone_vs_brain.tsv", key,
                                 note="same scan, v1 render, for comparison")
                recs.append(rec | {"flag_v1": v1flag(r), "group": "flagged"})
        elif ds.startswith("SRPBS"):
            recs.append(bvb_record("SRPBS (ref ATTd1)", "skull_srpbs_full_v1_20261209", srp / sub / "bone_vs_brain.tsv", key)
                        | {"flag_v1": v1flag(r), "group": "flagged"})
        elif ds == "ON-Harmony":
            recs.append(bvb_record("ON-Harmony", "on-harmony derived bone_full_v1", ONH / sub / "bone_vs_brain.tsv", key)
                        | {"flag_v1": v1flag(r), "group": "flagged"})
        elif ds == "M4Raw":
            rr = D / "skull_m4raw_rerun2_identity_v1_20261209" / f"{key}_norigid"
            recs.append(m4raw_record("m4raw_rerun2 norigid (after repair)", rr,
                                     note=f"failed v1 fit: skull {r['skull_pct']:+.2f} %")
                        | {"flag_v1": v1flag(r), "group": "flagged"})
        else:
            raise ValueError(ds)

    # 4 unflagged references, one per dataset: the unflagged fit with the median skull offset
    def median_pick(cands):
        cands = cands.sort_values("skull_pct").reset_index(drop=True)
        return cands.iloc[len(cands) // 2]

    flagged_keys = set(flagged["scan_id"])
    thp_all = pd.concat([read_bvb(p) for p in sorted(thp2.glob("sub-*/bone_vs_brain.tsv"))])
    thp_all = thp_all[~thp_all["key"].isin(flagged_keys) & ~thp_all["unstable"] & ~thp_all["skull_brain_mismatch"]]
    thp_all = thp_all.assign(skull_pct=thp_all["skull_cap_scale_volume_pct"])
    p = median_pick(thp_all)
    recs.append(bvb_record("THP", "skull_thp_v2_20261210 (current)", Path(p["src_png"]).parent / "bone_vs_brain.tsv", p["key"])
                | {"flag_v1": "none", "group": "reference"})
    for ds, run, base in (("SRPBS (ref ATTd1)", "skull_srpbs_full_v1_20261209", srp),
                          ("ON-Harmony", "on-harmony derived bone_full_v1", ONH)):
        dsname = "SRPBS ref ATTd1 (primary)" if ds.startswith("SRPBS") else "ON-Harmony"
        c = flags[(flags["dataset"] == dsname) & (flags["unstable"] == 0) & (flags["mismatch"] == 0)]
        p = median_pick(c.rename(columns={"scan_id": "key"}))
        sub = p["key"].split("_ses-")[0]
        recs.append(bvb_record(ds, run, base / sub / "bone_vs_brain.tsv", p["key"]) | {"flag_v1": "none", "group": "reference"})
    c = flags[(flags["dataset"] == "M4Raw") & (flags["unstable"] == 0)]
    p = median_pick(c.rename(columns={"scan_id": "key"}))
    recs.append(m4raw_record("skull_m4raw_full_v1_20261209", D / "skull_m4raw_full_v1_20261209" / p["key"])
                | {"flag_v1": "none", "group": "reference"})

    order = {"THP": 0, "SRPBS (ref ATTd1)": 1, "ON-Harmony": 2, "M4Raw": 3}
    tab = pd.DataFrame(recs)
    tab["ds_order"] = tab["dataset"].map(order)
    tab = tab.sort_values(["group", "ds_order", "scan", "run"], ascending=[True, True, True, False]).reset_index(drop=True)
    tab.insert(0, "row", range(1, len(tab) + 1))
    sheets = [tab.iloc[i:i + ROWS_PER_SHEET] for i in range(0, len(tab), ROWS_PER_SHEET)]
    for s, part in enumerate(sheets, 1):
        tiles = []
        for _, rec in part.iterrows():
            img = crop_bvb(rec) if rec["kind"] == "bvb" else crop_m4raw(rec)
            img = img.resize((823, 409))
            row = Image.new("RGB", (LABEL_W + 823 + 10, 409 + 6), "#888888")
            row.paste(label(rec, rec["row"]), (0, 3)); row.paste(img, (LABEL_W + 5, 3))
            tiles.append(row)
        head_h = 60
        sheet = Image.new("RGB", (tiles[0].width, head_h + sum(t.height for t in tiles)), "white")
        ImageDraw.Draw(sheet).text((12, 12), f"Skull-reference registration QC, flagged fits, sheet {s}/{len(sheets)}. "
                                   "Left image: moving scan after the rigid shell alignment, blue = reference skin outline. "
                                   "Right: difference.", fill="black", font=font(18))
        y = head_h
        for t in tiles:
            sheet.paste(t, (0, y)); y += t.height
        sheet.save(out / f"qc_flagged_sheet_{s}.png")

        tab.loc[part.index, "sheet"] = s
    tab["sheet"] = tab["sheet"].astype(int)
    cols = ["row", "sheet", "group", "dataset", "run", "scan", "reference", "flag_v1", "flag_now", "skull_pct", "brain_pct",
            "seed_range", "note", "src_png", "src_row"]
    tab[cols].to_csv(out / "flagged_table.tsv", sep="\t", index=False, float_format="%.5f")
    print(tab[["row", "sheet", "dataset", "scan", "flag_v1", "flag_now", "skull_pct", "brain_pct", "seed_range"]].to_string())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
