"""simon_bone_vs_brain.py with one change: the shell loses its posterior third (head-rest side).

Sensitivity check of the skull-cap scale. The cut is the same as in onharmony_bone_qc.py: voxels behind
the first third of the brain's posterior-anterior extent are removed. Same arguments as the original.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simon_bone_vs_brain as sb  # noqa: E402

_full_shell = sb.shell_mask


def shell_without_posterior_third(img, brain, vox):
    shell = _full_shell(img, brain, vox)
    ap = np.nonzero(brain)[2]  # LIA: axis 2 runs posterior -> anterior
    shell[:, :, : int(ap.min() + (ap.max() - ap.min()) / 3)] = False
    return shell


sb.shell_mask = shell_without_posterior_third

if __name__ == "__main__":
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    sb.main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
