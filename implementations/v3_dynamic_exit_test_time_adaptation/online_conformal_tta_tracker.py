"""
Online Conformal Test-Time Adaptation (C-TTA) tracker, corrected update sign.

Score convention: s(x, y) = 1 - p_y(x). The prediction set at step t is
C_t(x) = {y : s(x, y) <= q_t} = {y : p_y(x) >= 1 - q_t}. A LARGER q_t gives a
LARGER set.

Update (online subgradient step on the pinball loss of level 1 - alpha):
    err_t   = 1 if Y_t not in C_t(X_t) else 0
    q_{t+1} = q_t + gamma * (err_t - alpha)

so a miss grows the set (q up by gamma * (1 - alpha)) and a cover shrinks it
(q down by gamma * alpha). This is the quantile-tracking (P-control) update of
Angelopoulos, Candes and Tibshirani (NeurIPS 2023). Its long-run miscoverage
satisfies |mean(err) - alpha| <= (B + gamma) / (gamma * T) for any sequence
whenever q_t stays in a bounded interval of width B, which holds here because
q_t is clipped to [q_min, q_max] = [0, 1] (q = 1 is the full label set, which
always covers, so the clip never binds against coverage).

History: the version before 2026-12-01 used q_{t+1} = q_t + gamma *
(alpha - err_t). That is the ACI update written for the alpha_t
parameterization, where a larger alpha_t gives a SMALLER set. Transplanted onto
q_t it has the wrong sign: misses shrink the set, which is why the measured
Food-101 drift run parked at the q floor (EVIDENCE.md section 7.3).
"""

import numpy as np


class OnlineConformalTTATracker:
    def __init__(self, alpha: float = 0.05, step_size_gamma: float = 0.01, q_init: float = 0.85,
                 q_min: float = 0.0, q_max: float = 1.0):
        self.alpha = alpha
        self.gamma = step_size_gamma
        self.q_t = float(q_init)
        self.q_min = q_min
        self.q_max = q_max
        self.history = []

    def update_online(self, is_covered: bool) -> float:
        """q_{t+1} = clip(q_t + gamma * (err_t - alpha), q_min, q_max)."""
        err_t = 0.0 if is_covered else 1.0
        self.q_t += self.gamma * (err_t - self.alpha)
        self.q_t = float(np.clip(self.q_t, self.q_min, self.q_max))
        self.history.append((self.q_t, is_covered))
        return self.q_t

    def evaluate_stream(self, num_steps: int = 200, drift_severity: float = 0.3) -> dict:
        """SIMULATION only (hardcoded coverage probabilities, not evidence).
        Kept for the legacy dynamic_exit_benchmark demo."""
        coverages = []
        for t in range(num_steps):
            prob_covered = 0.95 - drift_severity * (0.5 if t < 50 else 0.1)
            covered = np.random.rand() < prob_covered
            self.update_online(covered)
            coverages.append(1.0 if covered else 0.0)
        return {
            "tag": "SIMULATION",
            "target_coverage_pct": (1.0 - self.alpha) * 100.0,
            "realized_coverage_pct": float(np.mean(coverages) * 100.0),
            "final_quantile_threshold": self.q_t,
        }
