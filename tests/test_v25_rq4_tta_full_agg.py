"""Minimal check of analysis/v23_rq4/rq4_full_agg.py on synthetic data: the CV
excludes the t00 control copy and the side-by-side table has one row per
structure and segmenter."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "v23_rq4" / "rq4_full_agg.py"
ST = ["hippocampus", "amygdala", "thalamus", "cortex", "cerebral_wm", "lat_ventricles"]
SEGS = {"TigerBX": "tigerbx", "mindsnap": "brainchop_mindsnap", "mindmap": "brainchop_mindmap"}


def _write_inputs(tmp: Path):
    rng = np.random.default_rng(0)
    sessions = ["ses-001", "ses-009", "ses-016"]
    rows = []
    for s in sessions:
        for m in SEGS:
            for st in ST:
                # control copy far off, so a CV that included it would be large
                rows.append({"session": s, "segmenter": m, "structure": st, "copy": "t00", "ml": 50.0, "dice_vs_t00": 1.0})
                for i, v in enumerate([10.0, 10.1, 9.9, 10.0, 10.0], start=1):
                    rows.append({"session": s, "segmenter": m, "structure": st, "copy": f"t0{i}", "ml": v, "dice_vs_t00": 0.9})
    pc = tmp / "per_copy.tsv"
    pd.DataFrame(rows).to_csv(pc, sep="\t", index=False)
    f2 = []
    for s in sessions:
        for m, meth in SEGS.items():
            for st in ST:
                f2.append({"method": meth, "session": s, "structure": st, "ml": 10.0 * (1 + 0.02 * rng.standard_normal())})
    f2p = tmp / "fig2.tsv"
    pd.DataFrame(f2).to_csv(f2p, sep="\t", index=False)
    return pc, f2p


def test_agg_excludes_control_and_writes_side_by_side(tmp_path):
    pc, f2p = _write_inputs(tmp_path)
    subprocess.run([sys.executable, "-I", str(SCRIPT), str(pc), str(f2p), str(tmp_path)], check=True, capture_output=True)
    t = pd.read_csv(tmp_path / "rq4_tta_full_sd_cv_dice.tsv", sep="\t")
    assert (t.n_aug == 5).all()
    expected_cv = 100 * np.std([10.0, 10.1, 9.9, 10.0, 10.0], ddof=1) / 10.0
    assert np.allclose(t.cv_pct, expected_cv, atol=1e-3)
    sb = pd.read_csv(tmp_path / "rq4_tta_full_side_by_side.tsv", sep="\t")
    assert len(sb) == len(ST) * len(SEGS)
