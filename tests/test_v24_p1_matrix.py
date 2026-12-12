"""Synthetic checks for analysis/v24_p1/matrix.py (scanner x segmenter interaction residual)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "v24_p1"))
import matrix as mx  # noqa: E402


def _m(extra=None):
    a = {"t1": 1.0, "t2": -2.0, "t3": 1.0}
    b = {"s1": 3.0, "s2": -1.0, "s3": 0.0, "s4": -2.0}
    m = pd.DataFrame({s: {t: 50 + av + bv for t, av in a.items()} for s, bv in b.items()})
    if extra:
        for (t, s), v in extra.items():
            m.loc[t, s] += v
    return m, a, b


def test_additive_table_has_zero_residual_and_recovers_session_effect():
    m, _, b = _m()
    r, be, _ = mx.interaction(m)
    assert np.allclose(r.to_numpy(), 0)
    want = np.array(list(b.values())) - np.mean(list(b.values()))
    assert np.allclose(be.to_numpy(), want)


def test_single_interaction_cell_is_found_and_margins_sum_to_zero():
    m, _, _ = _m({("t2", "s3"): 6.0})
    r, _, _ = mx.interaction(m)
    assert r.abs().stack().idxmax() == ("t2", "s3")
    assert np.allclose(r.sum(axis=0), 0) and np.allclose(r.sum(axis=1), 0)
    pt, ps, ov = mx.summarise(m)
    assert pt["sd_residual"].idxmax() == "t2"
    assert ps["mean_abs_residual"].idxmax() == "s3"
    assert ov["n_tools"] == 3 and ov["n_scanners"] == 4


def test_two_tools_residuals_are_opposite_halves_of_the_difference():
    m = pd.DataFrame({"s1": {"a": 0.0, "b": 4.0}, "s2": {"a": 0.0, "b": 0.0}, "s3": {"a": 0.0, "b": -4.0}})
    r, _, _ = mx.interaction(m)
    assert np.allclose(r.loc["a"], -r.loc["b"])
    d = (m.loc["b"] - m.loc["b"].mean()) - (m.loc["a"] - m.loc["a"].mean())
    assert np.allclose(r.loc["b"], d / 2)


def test_incomplete_table_is_refused():
    m, _, _ = _m()
    m.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        mx.interaction(m)


def test_person_centred_cells_remove_person_level():
    rows = []
    for p, lvl in (("p1", 1.0), ("p2", 2.0)):
        for s, f in (("A", 1.0), ("B", 1.1)):
            rows.append({"tool": "t", "person": p, "scanner": s, "structure": "hippocampus", "ml": lvl * f})
    c = mx.person_centred_cells(pd.DataFrame(rows)).set_index("scanner")["y"]
    assert c["B"] - c["A"] == pytest.approx(100 * np.log(1.1))
    assert c.mean() == pytest.approx(0)


def test_closed_form_matches_existing_two_way():
    rng = np.random.default_rng(0)
    rows = [{"tool": t, "scanner": s, "structure": st, "ml": float(np.exp(rng.normal(1, 0.05)))}
            for t in ("a", "b", "c") for s in ("x", "y", "z", "w") for st in mx.STRUCTURES]
    d = pd.DataFrame(rows)
    meta = {"tool_order": ["a", "b", "c"], "scanner_order": ["x", "y", "z", "w"]}
    res, *_ = mx.compute(d, meta)
    assert mx.anchor_two_way(d, res) < 1e-8


def test_pair_difference_is_twice_the_symmetric_residual_and_centred():
    m, _, _ = _m(extra={("t2", "s1"): 2.0, ("t2", "s3"): -1.0})
    m = m.loc[["t1", "t2"]]
    r, _, _ = mx.interaction(m)
    assert np.allclose(r.loc["t1"].to_numpy(), -r.loc["t2"].to_numpy())   # symmetric by construction
    centred = m.sub(m.mean(axis=1), axis=0)
    res = pd.DataFrame([{"structure": "hippocampus", "tool": t, "scanner": s, "y_centred_on_tool": centred.at[t, s]}
                        for t in m.index for s in m.columns])
    d = mx.pair_difference(res, "hippocampus", ["t1", "t2"], list(m.columns))
    assert np.isclose(d.mean(), 0)
    assert np.allclose(d.to_numpy(), 2 * r.loc["t2"].to_numpy())
    with pytest.raises(ValueError):
        mx.pair_difference(res, "hippocampus", ["t1"], list(m.columns))


def test_simon_ticks_are_short_single_lines():
    meta = {"scanner_label": {"a": "x"}, "scanner_tick": {"a": "2018\nAchieva dSt\n3 T"}}
    assert mx.tick_labels(meta, ["a"]) == ["2018 Ach. dS 3 T"]


def _rendered_strings(path: Path, func: str) -> list:
    """String constants inside one function, docstring excluded (the texts it can draw)."""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func)
    doc = ast.get_docstring(fn, clean=False)
    return [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and n.value != doc]


@pytest.mark.parametrize("rel, func", [("v24_p1/matrix.py", "draw"), ("v27/matrix_order.py", "draw_side")])
def test_paper_matrix_labels_say_tool_and_centered(rel, func):
    """Kate, 2026-12-12: figure text says "segmentation tool(s)" / "tool(s)", never "segmenter"; US "centered"."""
    texts = _rendered_strings(Path(__file__).resolve().parents[1] / "analysis" / rel, func)
    assert texts
    for t in texts:
        assert "segmenter" not in t.lower(), t
        assert "centred" not in t.lower(), t
