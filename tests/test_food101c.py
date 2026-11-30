"""Tests for the in-house Food-101-C corruptions and online conformal methods."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.food101c import conformal_online as co  # noqa: E402

torch = pytest.importorskip("torch")
from src.food101c import corruptions as C  # noqa: E402


def _img(seed=0, b=2):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((b, 3, 224, 224), generator=g)
    return F_blur(x)


def F_blur(x):
    return C.gaussian_blur2d(x, 2.0)


@pytest.mark.parametrize("name", C.ALL_CORRUPTIONS)
@pytest.mark.parametrize("sev", [1, 5])
def test_corruption_shape_range_determinism(name, sev):
    x = _img()
    a = C.corrupt(x, name, sev, [3, 9])
    b = C.corrupt(x[[1, 0]], name, sev, [9, 3])
    assert a.shape == x.shape
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
    # per-image seeding: result independent of batch order
    assert torch.allclose(a[0], b[1], atol=1e-6) and torch.allclose(a[1], b[0], atol=1e-6)


@pytest.mark.parametrize("name", C.TEST_CORRUPTIONS)
def test_severity_monotone_distortion(name):
    x = _img(1, 4)
    def decorrelation(y):
        a, b = x.flatten() - x.mean(), y.flatten() - y.mean()
        return 1.0 - float((a * b).sum() / (a.norm() * b.norm() + 1e-12))

    d = [decorrelation(C.corrupt(x, name, s, range(4))) for s in (1, 5)]
    assert d[1] > 0
    # elastic s1-2 are affine, s3-5 elastic; brightness is a near-affine colour map (decorrelation ~ 0)
    if name not in ("elastic_transform", "brightness"):
        assert d[1] >= d[0] * 0.9


def test_gaussian_matrix_is_normalized():
    G = C.gaussian_matrix(224, 3.0)
    assert torch.allclose(G.sum(1), torch.ones(224), atol=1e-5)


def test_jpeg_quality_ordering():
    x = _img(2)
    e25 = float(((C.jpeg_simulate(x, 25) - x) ** 2).mean())
    e7 = float(((C.jpeg_simulate(x, 7) - x) ** 2).mean())
    e95 = float(((C.jpeg_simulate(x, 95) - x) ** 2).mean())
    assert e95 < e25 < e7


def test_brightness_preserves_hue_saturation():
    x = torch.tensor([[0.2, 0.4, 0.1]]).view(1, 3, 1, 1)
    y = C._brightness_hsv(x, 0.2)
    assert float(y.amax()) == pytest.approx(0.6, abs=1e-6)
    assert float((y.amax() - y.amin()) / y.amax()) == pytest.approx(0.75, abs=1e-6)


def test_conformal_quantile_and_beta_consistency():
    rng = np.random.default_rng(0)
    cal = rng.uniform(size=999)
    cq = co.CalQuantile(cal)
    for s in rng.uniform(size=50):
        b = cq.beta(s)
        # covered at levels just below beta, not at beta
        assert s <= cq.q(b - 1e-9)
        assert not (s <= cq.q(b + 1e-9)) or b >= 1.0


def test_qtrack_long_run_coverage_on_shift():
    rng = np.random.default_rng(1)
    T = 20000
    pt = np.concatenate([rng.beta(5, 1, T // 2), rng.beta(1, 3, T // 2)])[None]
    q = co.run_qtrack(pt, 0.5, 0.1, 0.02)
    cov = co.covered(pt[0], q[0]).mean()
    assert abs(cov - 0.9) <= (1 + 0.02) / (0.02 * T) + 1e-9


def test_aci_and_dtaci_recover_coverage():
    rng = np.random.default_rng(2)
    cal_pt = rng.beta(5, 1, 3000)
    cal = 1 - cal_pt
    pt = np.concatenate([rng.beta(5, 1, 3000), rng.beta(2, 2, 6000)])[None]
    for Q in (co.run_aci(pt, cal, 0.1, 0.01), co.run_dtaci(pt, cal, 0.1, I=100)):
        cov = co.covered(pt[0, 3000:], Q[0, 3000:]).mean()
        assert cov > 0.85


def test_pmc_reduces_to_split_cp_on_clean_data():
    rng = np.random.default_rng(3)
    K, n = 20, 6000
    y = rng.integers(0, K, n)
    z = rng.normal(0, 1, (n, K))
    z[np.arange(n), y] += 2.5
    m = co.PMC(z[:3000], y[:3000], 0.1, window=256)
    temps, thr, _ = m.run(z[3000:], 64)
    cov, size = co.pmc_eval(z[3000:], y[3000:], temps, thr)
    assert abs(cov.mean() - 0.9) < 0.03


def test_recovery_time():
    cov = np.r_[np.ones(100), np.zeros(300), np.ones(1000)]
    # window of 250 starting at k holds max(0, 300 - k) misses; needs <= 30 -> k = 270
    assert co.recovery_time(cov, 100, 0.9, 0.02, 250) == 270
    assert co.recovery_time(np.zeros(1000), 0, 0.9, 0.02, 250) is None
