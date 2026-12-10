"""SRPBS skull stability counter on synthetic bone_vs_brain.tsv folders (no SRPBS data)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v24_p1"))
import srpbs_skull_stability as m  # noqa: E402


def _write(folder: Path, ranges, skull, brain):
    folder.mkdir(parents=True)
    pd.DataFrame({
        "key": [f"k{i}" for i in range(len(ranges))], "reference": "ref",
        "scale_range_3_seeds": ranges, "unstable": [r > 0.002 for r in ranges],
        "skull_cap_scale_volume_pct": skull, "brain_labels_pct": brain,
        "registration_metric": -0.5, "registration_start": "moments",
    }).to_csv(folder / "bone_vs_brain.tsv", sep="\t", index=False)


def test_counts_and_chunk_merge(tmp_path):
    run = tmp_path / "run"
    _write(run / "sub-01", [0.0001, 0.003, 0.02], [1.0, 2.0, -30.0], [0.5, 1.0, 0.0])
    _write(run / "sub-01b", [0.0001, 0.0001], [8.0, 0.0], [1.0, 0.0])  # consistent wrong
    _write(run / "sub-02", [0.0021, 0.0019], [0.0, 0.0], [0.0, 0.0])
    out = tmp_path / "out"
    assert m.main(["--out", str(out), "--unstable-range", "0.002", "--mismatch-pct", "5.0", f"x={run}"]) == 0
    s = pd.read_csv(out / "summary.tsv", sep="\t").set_index("scope")
    assert s.loc["all", "n_fits"] == 7
    assert s.loc["all", "n_unstable"] == 3          # 0.003, 0.02, 0.0021
    assert s.loc["all", "n_mismatch"] == 2          # -30 vs 0, 8 vs 1
    assert s.loc["all", "n_consistent_wrong"] == 1
    assert s.loc["all", "n_unstable_or_mismatch"] == 4
    assert bool(s.loc["all", "saved_flag_agrees"])
    assert s.loc["P1", "n_fits"] == 5 and s.loc["P2", "n_fits"] == 2  # sub-01 + sub-01b merged
    assert "sub-01" not in (out / "summary.tsv").read_text()          # no IDs in output


def test_refuses_existing_summary_and_missing_thresholds(tmp_path):
    run = tmp_path / "run"
    _write(run / "sub-01", [0.0001], [0.0], [0.0])
    out = tmp_path / "out"
    m.main(["--out", str(out), "--unstable-range", "0.002", "--mismatch-pct", "5.0", f"x={run}"])
    with pytest.raises(SystemExit):
        m.main(["--out", str(out), "--unstable-range", "0.002", "--mismatch-pct", "5.0", f"x={run}"])
    with pytest.raises(SystemExit):
        m.main(["--out", str(tmp_path / "o2"), f"x={run}"])
