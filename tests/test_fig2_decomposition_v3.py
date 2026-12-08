import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import fig2_decomposition_v3 as f3  # noqa: E402


def simulate(n, k, sd_shared, sd_mxs, rng):
    return (rng.normal(0, sd_shared, n)[:, None] + rng.normal(0, 5, k)[None, :]
            + rng.normal(0, sd_mxs, (n, k)))


def test_recovers_known_components_on_large_simulation():
    rng = np.random.default_rng(1)
    shared, mxs, _ = f3.decompose(simulate(4000, 8, 2.0, 1.0, rng))
    assert abs(shared - 2.0) < 0.1 and abs(mxs - 1.0) < 0.03


def test_pure_shared_change_has_no_method_part():
    y = np.arange(5.0)[:, None] + np.array([0.0, 10.0, -3.0])[None, :]
    shared, mxs, raw = f3.decompose(y)
    assert np.isclose(mxs, 0.0) and np.isclose(shared, raw) and np.isclose(shared, np.std(np.arange(5.0), ddof=1))


def test_pure_method_noise_truncates_shared_at_zero():
    y = np.array([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]])
    shared, mxs, _ = f3.decompose(y)
    assert shared == 0.0 and mxs > 0


def test_missing_volume_rejected():
    y = np.ones((4, 3))
    y[1, 2] = np.nan
    with pytest.raises(ValueError):
        f3.decompose(y)


def test_block_drops_incomplete_session_or_method():
    ps = pd.DataFrame({"session": ["a", "b", "c", "a", "b"], "method": ["m1"] * 3 + ["m2"] * 2,
                       "ml": [1.0, 2.0, 3.0, 1.0, 2.0]})
    assert list(f3.block(ps, ["m1", "m2"], True).index) == ["a", "b"]
    assert list(f3.block(ps, ["m1", "m2"], False).columns) == ["m1"]
