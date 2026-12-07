"""QC sheet for M4Raw T1 repetitions: does averaging repetitions lower image noise as 1/sqrt(N)?

One subject (first T1 triplet in sorted order). Rows: repetition 1, 2, 3, mean of 2, mean of 3, and the
difference rep1 - rep2 (pure noise plus motion between repetitions). Three axial slices.
Noise estimate: SD of (rep_i - rep_j)/sqrt(2) inside a brain mask; signal: mean inside the mask.
Prints SNR for 1, 2, 3 averaged repetitions and the ratio to the 1/sqrt(N) expectation.
No participant identifiers are printed or drawn.

usage: python -I m4raw_averaging_qc.py <m4raw raw/multicoil_val> <out.png>
"""
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
studies = sorted({p.name.split("_")[0] for p in src.glob("*_T101.h5")})
s = studies[0]
reps = [h5py.File(src / f"{s}_T10{i}.h5", "r")["reconstruction_rss"][()] for i in (1, 2, 3)]
reps = np.stack(reps)  # (3, slices, H, W)
nsl = reps.shape[1]
mask = reps.mean(0) > 0.25 * np.percentile(reps.mean(0), 99)

mean2, mean3 = reps[:2].mean(0), reps.mean(0)
diff = reps[0] - reps[1]
sig = reps[:, mask].mean()
noise1 = np.std((reps[0] - reps[1])[mask]) / np.sqrt(2)
noise1b = np.std((reps[1] - reps[2])[mask]) / np.sqrt(2)
n1 = (noise1 + noise1b) / 2
print(f"slices {nsl}, matrix {reps.shape[2]}x{reps.shape[3]}, brain-mask voxels {mask.sum()}")
for n in (1, 2, 3):
    print(f"N={n}: expected SNR {sig/(n1/np.sqrt(n)):.1f} (1/sqrt(N) model from rep differences)")
# empirical check of averaging: noise of mean(1,2) estimated against rep 3 is not independent-free; report the
# variance of (mean12 - rep3) which should equal n1^2 * (1/2 + 1)
emp = np.std((mean2 - reps[2])[mask])
print(f"SD(mean12 - rep3) measured {emp:.3f}, predicted for independent noise {n1*np.sqrt(1.5):.3f}")

sl = [int(nsl * f) for f in (0.35, 0.5, 0.65)]
rows = [("rep 1", reps[0]), ("rep 2", reps[1]), ("rep 3", reps[2]), ("mean of 2", mean2),
        ("mean of 3", mean3), ("rep1 - rep2 (x4)", diff)]
fig, ax = plt.subplots(len(sl), len(rows), figsize=(2.2 * len(rows), 2.3 * len(sl)))
vmax = np.percentile(mean3, 99.5)
for r, k in enumerate(sl):
    for c, (name, img) in enumerate(rows):
        a = ax[r, c]
        if name.startswith("rep1 - rep2"):
            a.imshow(np.rot90(img[k]), cmap="RdBu_r", vmin=-vmax / 4, vmax=vmax / 4)
        else:
            a.imshow(np.rot90(img[k]), cmap="gray", vmin=0, vmax=vmax)
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title(name, fontsize=9)
        if c == 0:
            a.set_ylabel(f"slice {k+1}/{nsl}", fontsize=9)
fig.suptitle("M4Raw 0.3 T T1 (5 mm slices), one subject: repetitions and averaging", fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("saved", out)
