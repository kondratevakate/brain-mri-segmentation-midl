"""Run one ANTsPyNet function on one T1w (CPU): deep_atropos (6 tissues) or DKT labeling.
usage: python -I antspynet_one.py <atropos|dkt> <in.nii.gz> <outdir>
Called with do_preprocessing=True (the documented path for raw T1w: N4, brain extraction, template alignment)
and the other defaults of antspynet 0.3.2; output in the input space. One function per process, because both in
one process exceeded the 16 GB WSL cap on the 0.5 mm session ses-005 (exit 137, 2026-12-05)."""
import sys
from pathlib import Path

import ants
import antspynet

which, src, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
t1 = ants.image_read(src)
if which == "atropos":
    seg = antspynet.deep_atropos(t1, do_preprocessing=True, verbose=False)["segmentation_image"]
    ants.image_write(seg, str(out / "deep_atropos.nii.gz"))
elif which == "dkt":
    seg = antspynet.desikan_killiany_tourville_labeling(t1, do_preprocessing=True, verbose=False)
    ants.image_write(seg, str(out / "dkt.nii.gz"))
else:
    sys.exit(f"unknown function {which}")
