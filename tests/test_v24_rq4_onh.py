"""Tests for analysis/v24_rq4_onh (synthetic data only)."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
D = REPO / "analysis" / "v24_rq4_onh"
sys.path.insert(0, str(D))
import rq4_onh as ro  # noqa: E402

FLAGS = {  # tool -> flags that must appear in both the SIMON run_model.sh and the ON-Harmony job.sh
    "synthseg": ["SynthSeg_predict.py", "--parc", "--cpu"],
    "brainchop_mindmap": ["-m mindmap", "--backend cpu", "--no-turbo"],
    "brainchop_mindsnap": ["-m mindsnap", "--backend cpu", "--no-turbo"],
    "tigerbx": ["tigerbx_one.py"],
}


def _arm(text: str, tool: str) -> str:
    i = text.index(f"  {tool})")
    return re.sub(r"\\\n\s*", " ", text[i:text.index(";;", i)])


def test_same_flags_as_simon_run():
    simon = (REPO / "analysis" / "segextra" / "run_model.sh").read_text()
    onh = (D / "vm" / "job.sh").read_text()
    for tool, flags in FLAGS.items():
        for f in flags:
            assert f in _arm(simon, tool), (tool, f)
            assert f in _arm(onh, tool), (tool, f)
    for text in (simon, onh):
        assert "--robust" not in _arm(text, "synthseg")
    assert "freesurfer/freesurfer:8.0.0 run_samseg" in _arm(onh, "samseg")
    assert (D / "vm" / "tigerbx_one.py").read_text() == (REPO / "analysis" / "segextra" / "tigerbx_one.py").read_text()


def test_vm_files_have_unix_line_endings():
    """CRLF copies broke setup on the VM (bash: 'set: pipefail: invalid option name', 2026-12-10)."""
    for f in (D / "vm").iterdir():
        assert bytes([13, 10]) not in f.read_bytes(), f.name


def test_pinned_versions():
    assert "tigerbx/archive/refs/tags/v0.5.1" in (D / "vm" / "req_tigerbx.txt").read_text()
    assert "brainchop==1.1.7" in (D / "vm" / "req_brainchop.txt").read_text()
    s = (D / "vm" / "req_synthseg.txt").read_text()
    assert "tensorflow-cpu==2.2.0" in s and "keras==2.3.1" in s
    assert "2a2aa3bbfccb83f8253a51ca8b329b9938a2646d" in (D / "vm" / "setup.sh").read_text()


def test_queue_starts_on_vm_and_powers_off():
    st = (D / "vm" / "startup.sh").read_text()
    q = (D / "vm" / "queue.sh").read_text()
    assert "queue.sh" in st and "systemd-run" in st
    assert "poweroff" in q and "ALL_FINISHED" in q and "eta=" in q


def test_parse_case():
    assert ro.parse_case("sub-03286_ses-NOT1ACH001") == ("sub-03286", "NOT1ACH", 1)
    assert ro.parse_case("sub-10975_ses-OXF2PRI006") == ("sub-10975", "OXF2PRI", 6)


def _synthetic(shared: dict, tool_dev: dict, noise=0.0, seed=0):
    """6 of 8 scanners per person (unbalanced), rep 1 everywhere, 3 repeats on OXF1PRI for two people."""
    rng = np.random.default_rng(seed)
    rows = []
    people = [f"sub-{i:05d}" for i in range(10)]
    for pi, p in enumerate(people):
        scs = [s for j, s in enumerate(ro.SCANNERS) if (j + pi) % 4 != 0][:6]
        base = 4.0 + 0.3 * pi
        for t in ro.ALL6:
            for s in scs:
                reps = [1, 2, 3] if (s == scs[0] and pi < 2) else [1]
                for r in reps:
                    for st in ro.STRUCTS:
                        y = np.log(base) + (shared[s] + tool_dev.get((t, s), 0.0)) / 100 + rng.normal(0, noise) / 100
                        rows.append({"tool": t, "case": f"{p}_ses-{s}{r:03d}", "person": p, "scanner": s, "rep": r,
                                     "structure": st, "ml": float(np.exp(y))})
    return pd.DataFrame(rows)


def test_scanner_offsets_recover_shared_effect():
    shared = {s: v for s, v in zip(ro.SCANNERS, [3, -2, -7, 1, 0, 2, 1.5, 1.5])}
    d = _synthetic(shared, {})
    m = ro.scanner_offsets(d, ro.ALL6, "hippocampus")
    want = pd.Series(shared) - np.mean(list(shared.values()))
    for t in ro.ALL6:
        assert np.allclose(m[t].loc[want.index], want, atol=1e-6)
    sf = ro.rs.shared_fraction(m.to_numpy(), np.random.default_rng(0), 50)
    assert sf["shared_fraction"] == pytest.approx(1.0)


def test_interaction_lowers_shared_fraction_and_floor():
    shared = {s: v for s, v in zip(ro.SCANNERS, [3, -2, -7, 1, 0, 2, 1.5, 1.5])}
    dev = {("samseg", "NOT3GEM"): 6.0, ("tigerbx", "NOT1ACH"): -4.0}
    d = _synthetic(shared, dev, noise=0.5)
    m = ro.scanner_offsets(d, ro.ALL6, "hippocampus")
    sf = ro.rs.shared_fraction(m.to_numpy(), np.random.default_rng(0), 50)
    assert 0.3 < sf["shared_fraction"] < 0.99
    fl, n = ro.repeat_floor(d, "fastsurfer", "hippocampus")
    assert n == 2 and 0.1 < fl < 1.5


def test_complete_scans_drops_partial_case():
    d = _synthetic({s: 0.0 for s in ro.SCANNERS}, {})
    c0 = d.case.iloc[0]
    d2 = d[~((d.case == c0) & (d.tool == "samseg"))]
    assert c0 not in set(ro.complete_scans(d2, ro.ALL6).case)
    assert c0 in set(ro.complete_scans(d2, ro.NEW4).case)


def test_drop_scanner_removes_exactly_one_scanner():
    shared = {s: v for s, v in zip(ro.SCANNERS, [3, -2, -7, 1, 0, 2, 1.5, 1.5])}
    d = _synthetic(shared, {})
    assert ro.drop_scanner(d, None) is d  # unset: default behaviour, nothing dropped
    k = ro.drop_scanner(d, "NOT3GEM")
    assert set(d.scanner) - set(k.scanner) == {"NOT3GEM"}
    assert len(k) == (d.scanner != "NOT3GEM").sum()
    m = ro.scanner_offsets(k, ro.ALL6, "hippocampus")
    assert m.shape == (len(ro.SCANNERS) - 1, len(ro.ALL6)) and "NOT3GEM" not in m.index
    with pytest.raises(ValueError):
        ro.drop_scanner(d, "NOPE")


def test_recipes_on_stats(tmp_path):
    s = tmp_path / "samseg.stats"
    names = ["Hippocampus", "Amygdala", "Thalamus", "Lateral-Ventricle", "Inf-Lat-Vent", "Cerebral-Cortex"]
    s.write_text("".join(f"# Measure {side}-{n}, {1000.0 * (i + 1)}, mm^3\n" for i, n in enumerate(names)
                         for side in ("Left", "Right")))
    m = ro.samseg_measures(s)
    assert m["hippocampus"] == pytest.approx(2.0) and m["cortex"] == pytest.approx(12.0)
    assert m["lat_ventricles"] == pytest.approx(2 * 4 + 2 * 5)
    f = tmp_path / "aseg.stats"
    lines = [f"{i} {i} 0 {1000.0 * (i + 1)} {side}-{n}" for i, n in enumerate(names[:5]) for side in ("Left", "Right")]
    lines += ["90 1002 0 500 ctx-lh-caudalanteriorcingulate", "91 2002 0 700 ctx-rh-caudalanteriorcingulate"]
    f.write_text("# header\n" + "\n".join(lines) + "\n")
    m = ro.fastsurfer_measures(f)
    assert m["cortex"] == pytest.approx(1.2) and m["thalamus"] == pytest.approx(6.0)


def test_every_terminal_state_reaches_the_bucket_and_sync_starts_at_once():
    """Attempt 1 (2026-12-10): smoke passed, the ssh watcher never fired, the VM powered off waiting for GO."""
    st = (D / "vm" / "startup.sh").read_text()
    q = (D / "vm" / "queue.sh").read_text()
    for m in ("status BOOT", "status SETUP_FAILED", "status SMOKE_END", "status/NO_GO_POWEROFF"):
        assert m in st, m
    assert "status/QUEUE_START" in q and "status/ALL_FINISHED" in q
    assert "while true; do sync_out; sleep 600; done" in q
