"""Second-long tests of the label-free set methods (NumPy only, synthetic logits)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.food101c import conformal_online as co  # noqa: E402
from src.food101c import labelfree as lf  # noqa: E402

K = 20
ALPHA = 0.1


def synth(n, signal, rng, temp=1.0):
    """Logits with true-class margin `signal`; softmax at temperature `temp`."""
    y = rng.integers(0, K, n)
    z = rng.normal(0, 1.0, (n, K))
    z[np.arange(n), y] += signal
    return lf.softmax(z / temp), y


def test_split_tau_covers_calibration():
    rng = np.random.default_rng(0)
    P, y = synth(4000, 3.0, rng)
    pt = P[np.arange(len(y)), y]
    tau = lf.split_tau(pt, ALPHA)
    assert (pt >= tau).mean() >= 1 - ALPHA
    P2, y2 = synth(20000, 3.0, rng)
    cov, _ = lf.eval_sets(P2, y2, tau)
    assert abs(cov.mean() - (1 - ALPHA)) < 0.015


def test_ecp_paper_max_never_shrinks_sets():
    rng = np.random.default_rng(1)
    P, _ = synth(640, 8.0, rng)          # very confident: entropy quantile below 1 nat
    t_paper = lf.ecp_tau(P, 0.3, ALPHA, 64, 2, paper_max=True)
    t_code = lf.ecp_tau(P, 0.3, ALPHA, 64, 2, paper_max=False)
    assert np.all(t_paper <= 0.3 + 1e-12)
    assert np.all(t_code >= t_paper)


def test_wcp_no_shift_close_to_split():
    rng = np.random.default_rng(2)
    Pc, yc = synth(3000, 3.0, rng)
    ptc = Pc[np.arange(len(yc)), yc]
    P, y = synth(2048, 3.0, rng)
    tau = lf.wcp_tau(P, Pc, ptc, ALPHA, 64)
    cov, size = lf.eval_sets(P, y, tau)
    assert np.isfinite(tau).all()
    assert abs(cov.mean() - (1 - ALPHA)) < 0.04


def test_rtc_recovers_coverage_on_heldout_shift():
    rng = np.random.default_rng(3)
    Pc, yc = synth(3000, 3.0, rng)
    ptc = Pc[np.arange(len(yc)), yc]
    tau_D = lf.split_tau(ptc, ALPHA)
    t_atc = lf.atc_threshold(Pc, yc)
    n_clean, n_shift, W = 256, 2048, 256
    rows_F, rows_t, rows_w = [], [], []
    for sig in [3.0, 2.5, 2.0, 1.6, 1.2, 0.9]:          # training shifts
        Ps, ys = synth(n_shift, sig, rng)
        P = np.concatenate([Pc[:n_clean], Ps])
        F = lf.window_features(P, 64, W, t_atc, ALPHA)
        Fk, tk = lf.training_rows(F, n_clean, 64, W, Ps[np.arange(n_shift), ys], ALPHA)
        rows_F.append(Fk)
        rows_t.append(tk)
        rows_w.append(np.full(len(tk), 1.0 / len(tk)))
    m = lf.RTC(tau_D, t_atc, ALPHA, W, rho=0.3).fit(np.concatenate(rows_F), np.concatenate(rows_t),
                                                    np.concatenate(rows_w))
    Ps, ys = synth(n_shift, 1.4, rng)                   # held-out shift strength
    P = np.concatenate([Pc[:n_clean], Ps])
    y = np.concatenate([yc[:n_clean], ys])
    tau = m.tau(P)
    cov, size = lf.eval_sets(P, y, tau)
    static, _ = lf.eval_sets(P, y, tau_D)
    assert static[n_clean:].mean() < 0.8                # the shift breaks static split CP
    assert cov[n_clean:].mean() > 0.86                  # RTC restores it without labels
    assert np.all(tau <= tau_D + 1e-12)


def test_legacy_sign_collapses_and_fix_recovers():
    """Regression test for the C-TTA sign bug on a drifting stream (sets {p >= 1 - q})."""
    rng = np.random.default_rng(4)
    clean = rng.beta(8, 1, 5000)
    q0 = 1.0 - lf.split_tau(clean, ALPHA)               # calibrated on clean data, as in the repository
    pt = rng.beta(1.2, 3, 8000)[None]                   # shifted stream: true-class probabilities drop
    legacy = co.legacy_tracker(pt, q0, ALPHA, 0.01)
    fixed = co.run_qtrack(pt, q0, ALPHA, 0.01)
    cov_legacy = (pt >= 1 - legacy)[0].mean()
    cov_fixed = (pt >= 1 - fixed)[0].mean()
    assert legacy[0, -1] <= 0.05 + 1e-9                 # parks at the floor: sets shrink on misses
    assert cov_legacy < 0.3
    assert abs(cov_fixed - (1 - ALPHA)) < 0.02


def test_protocol_b_pool_disjoint_from_every_evaluation_stream():
    from src.food101c import streams as S
    pool = S.calibration_pool()
    assert len(pool) > 5000
    for seed in S.POOL_SEEDS:
        ev = np.concatenate(S.stream_indices("test", seed))
        fit = np.concatenate(S.stream_indices("testcal", seed))
        assert len(np.intersect1d(pool, ev)) == 0
        assert len(np.intersect1d(fit, ev)) == 0
        assert np.isin(fit, pool).all()


def test_qtc_no_shift_and_shift_direction():
    rng = np.random.default_rng(5)
    Pc, yc = synth(3000, 3.0, rng)
    ptc = Pc[np.arange(len(yc)), yc]
    tau_D = lf.split_tau(ptc, ALPHA)
    P_same, _ = synth(1024, 3.0, rng)
    P_hard, _ = synth(1024, 1.2, rng)
    t_same = lf.qtc_tau(P_same, Pc, ptc, ALPHA, 64, 512)
    t_hard = lf.qtc_tau(P_hard, Pc, ptc, ALPHA, 64, 512)
    assert abs(np.median(t_same) - tau_D) < 0.05
    assert np.median(t_hard) < np.median(t_same)          # harder target -> lower threshold -> bigger sets


def test_mlp_regression_and_rtc_mse_fit():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(400, 3))
    y = 0.5 * X[:, 0] - 0.2 * X[:, 1] + 0.1
    w = np.ones(400)
    m = lf.MLPReg(iters=1500).fit(X, y, w)
    assert np.mean((m.predict(X) - y) ** 2) < 0.01
    r = lf.RTCMSE(0.5, 0.0, ALPHA, 256, None).fit(X, y, w)
    Xs = np.concatenate([np.ones((400, 1)), (X - r.mu) / r.sd], 1)
    assert np.allclose(Xs @ r.beta, y, atol=1e-8)


def test_sac_cp_picks_matching_surrogate():
    rng = np.random.default_rng(7)
    sur = [synth(2000, s, rng) for s in (3.0, 2.0, 1.2)]
    m = lf.SACCP(ALPHA, 512).fit(sur)
    P, y = synth(1024, 1.2, rng)
    tau = m.tau(P)
    assert np.allclose(tau, m.taus[2])
    cov, _ = lf.eval_sets(P, y, tau)
    assert abs(cov.mean() - (1 - ALPHA)) < 0.04


def test_shift_curve_monotone_and_matched_size():
    rng = np.random.default_rng(8)
    P, y = synth(1500, 2.0, rng)
    curve = lf.shift_curve(P, y, np.full(len(y), 0.2), 500)
    assert np.all(np.diff(curve[:, 0]) <= 1e-12)          # larger delta -> higher threshold -> lower coverage
    s90 = lf.size_at_coverage(curve, 0.90)
    assert s90 is not None and s90 > 1.0


def test_proxy_track_long_run_coverage_and_pfc_monotone():
    rng = np.random.default_rng(9)
    pp = np.concatenate([rng.beta(9, 1, 3000), rng.beta(3, 2, 6000)])   # proxy gets harder mid-stream
    tp = lf.proxy_track(pp, 0.1, 0.1, 0.01)
    err = (pp < tp).astype(float)
    assert abs(err.mean() - 0.1) <= (1 + 0.01) / (0.01 * len(pp)) + 1e-9
    m = lf.PFC(0.5, 0.1, 0.1, 0.01, 0.1).fit(np.array([-2.0, -1.0, 0.0]), np.array([-3.0, -2.0, -1.0]), 0.0)
    assert abs(m.b - 1.0) < 1e-9 and abs(m.a + 1.0) < 1e-9
    t = m.tau(np.zeros((len(pp), 3)), pp)
    assert np.all(t <= 0.5 + 1e-12) and t[-1] < t[100]                    # harder proxy -> lower main threshold
