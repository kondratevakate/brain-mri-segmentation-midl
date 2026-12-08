"""Clip negative voxels to 0 in ON-Harmony T1w inputs (FastSurfer conform maps the input minimum to grey level 0).

Usage (all arguments required):
  python -I clip_inputs.py <raw_root> <out_dir> <sid> [<sid> ...]
  sid = sub-XXXXX_ses-YYYY (BIDS subject and session labels joined by "_").
Writes <out_dir>/<sid>.nii.gz (same affine, header and dtype; only values < 0 set to 0) and
<out_dir>/clip_log.json (per sid: source path, dtype, minimum, number and fraction of negative voxels, sha256 of output).
Never overwrites an existing output.
"""
import glob, hashlib, json, os, sys
import numpy as np, nibabel as nib

def main(raw_root, out_dir, sids):
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "clip_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    for sid in sids:
        sub, ses = sid.split("_")
        src = glob.glob(os.path.join(raw_root, sub, ses, "anat", "*T1w.nii.gz"))
        if len(src) != 1:
            raise SystemExit(f"{sid}: expected 1 T1w, found {len(src)}")
        out = os.path.join(out_dir, sid + ".nii.gz")
        if os.path.exists(out):
            raise SystemExit(f"{sid}: output exists, not overwriting")
        img = nib.load(src[0]); d = np.asarray(img.dataobj)
        neg = d < 0
        clipped = np.where(neg, 0, d).astype(d.dtype)
        nib.save(nib.Nifti1Image(clipped, img.affine, img.header), out)
        log[sid] = {"source": src[0], "dtype": str(d.dtype), "min": float(d.min()), "n_negative": int(neg.sum()),
                    "frac_negative": float(neg.mean()), "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
        print(sid, log[sid]["min"], log[sid]["n_negative"])
    json.dump(log, open(log_path, "w"), indent=1)

if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
