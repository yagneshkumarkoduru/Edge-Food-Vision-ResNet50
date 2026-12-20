"""Unit tests for the family-conformal margin (meta_margin) and the matched-coverage helper
(curves_cpu); numpy only, synthetic inputs."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("FOOD101_CACHE", os.path.join(os.path.dirname(__file__), "_tmp_cache"))

from src.food101c.rescore_cpu import install_stubs  # noqa: E402

install_stubs()
from src.food101c import labelfree as lf  # noqa: E402
from src.food101c.curves_cpu import matched  # noqa: E402
from src.food101c.meta_margin import GRID, required_offset  # noqa: E402


def _stream(n=4000, K=10, seed=0, sharp=3.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, K))
    y = rng.integers(0, K, n)
    z[np.arange(n), y] += sharp
    return lf.softmax(z), y


def test_required_offset_reaches_target_and_is_minimal():
    P, y = _stream()
    tau = np.full(len(y), 0.5)                     # far too strict a threshold
    m = required_offset(P, y, 0, tau, 1.0, lf)
    pt = P[np.arange(len(y)), y]
    cov = lambda mm: (pt >= np.minimum(1.0, lf.sigmoid(lf.logit(tau) - mm))).mean()
    assert cov(m) >= 0.9
    j = int(np.where(np.isclose(GRID, m))[0][0])
    assert j == 0 or cov(GRID[j - 1]) < 0.9


def test_coverage_monotone_in_margin():
    P, y = _stream(seed=1)
    tau = np.full(len(y), 0.3)
    pt = P[np.arange(len(y)), y]
    covs = [(pt >= np.minimum(0.4, lf.sigmoid(lf.logit(tau) - m))).mean() for m in GRID[::10]]
    assert np.all(np.diff(covs) >= 0)


def test_margin_quantile_index():
    F, delta = 12, 0.1
    assert math.ceil((F + 1) * (1 - delta)) == 12      # largest score
    assert math.ceil((F + 1) * (1 - 0.3)) == 10


def test_matched_picks_largest_feasible_delta():
    cov = np.array([[0.99, 0.95, 0.91, 0.85], [0.98, 0.93, 0.89, 0.80]])
    size = np.array([[9.0, 6.0, 4.0, 2.0], [9.0, 6.0, 4.0, 2.0]])
    j, s = matched(cov, size, 1.0)
    assert j == 1 and s == 6.0
    j, s = matched(cov, size, 0.5)
    assert j == 2 and s == 4.0
    assert matched(cov * 0.5, size, 1.0) == (None, None)
