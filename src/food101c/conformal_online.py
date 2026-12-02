"""
Online and label-free conformal prediction for classification streams, written
in-house with NumPy. Score convention (LAC / THR): s(x, y) = 1 - p_y(x); the set
at threshold q is C_q(x) = {y : p_y(x) >= 1 - q}.

Label-based online methods (feedback Y_t revealed after each prediction):
  * qtrack : corrected C-TTA, q_{t+1} = clip(q_t + gamma (err_t - alpha), 0, 1)
             (quantile tracking, Angelopoulos, Candes, Tibshirani 2023)
  * aci    : Gibbs and Candes (NeurIPS 2021), alpha_{t+1} = alpha_t + gamma (alpha - err_t),
             q_t = conformal quantile of the calibration scores at level 1 - alpha_t
  * dtaci  : Gibbs and Candes (JMLR 2024) Algorithm 1, k = 8 ACI experts with
             gamma in {0.001 * 2^j}, exponential weights on the pinball loss of beta_t

Label-free batch methods (no labels at test time; each batch of B unlabeled
inputs is predicted with a threshold computed from that batch and the past):
  * ecp    : Kasa et al. (arXiv 2406.01416v2) entropy-scaled conformal prediction:
             set = {y : p_y * max(1, u)^order >= tau}, u = (1-alpha) entropy quantile of the batch
  * pmc    : this work (see pmc_thresholds)

All label-based methods are vectorized over S independent streams so a full
corruption grid runs in one pass.
"""

import numpy as np


# ----------------------------------------------------------------------------
# basics
# ----------------------------------------------------------------------------

def softmax(z, T=1.0, axis=-1):
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def entropy(p, axis=-1):
    return -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=axis)


def conformal_quantile(scores, alpha):
    """Split-conformal quantile: ceil((n+1)(1-alpha))-th smallest score (inf if > n)."""
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    if k <= 0:
        return -np.inf
    return float(s[k - 1])


def set_sizes(probs, q):
    """|{y : p_y >= 1 - q}| per row; q may be scalar or per-row array."""
    thr = 1.0 - np.asarray(q, dtype=np.float64)
    if thr.ndim == 0:
        return (probs >= thr).sum(-1)
    return (probs >= thr[..., None]).sum(-1)


def covered(p_true, q):
    return p_true >= 1.0 - np.asarray(q)


# ----------------------------------------------------------------------------
# label-based online methods (vectorized over streams)
# ----------------------------------------------------------------------------

def run_static(p_true, q_hat):
    return np.full(p_true.shape, q_hat, dtype=np.float64)


def run_qtrack(p_true, q0, alpha, gamma):
    """p_true: [S, T] true-class probabilities. Returns thresholds q [S, T]."""
    S, T = p_true.shape
    q = np.full(S, float(q0))
    out = np.empty((S, T))
    for t in range(T):
        out[:, t] = q
        err = (p_true[:, t] < 1.0 - q).astype(np.float64)
        q = np.clip(q + gamma * (err - alpha), 0.0, 1.0)
    return out


def legacy_tracker(p_true, q0, alpha, gamma):
    """The pre-fix repository update q += gamma (alpha - err), clipped to [0.05, 0.99]
    (sign bug: a miss SHRINKS the set {p >= 1 - q}). Kept only to measure the bug."""
    S, T = p_true.shape
    q = np.full(S, float(q0))
    out = np.empty((S, T))
    for t in range(T):
        out[:, t] = q
        err = (p_true[:, t] < 1.0 - q).astype(np.float64)
        q = np.clip(q + gamma * (alpha - err), 0.05, 0.99)
    return out


class CalQuantile:
    """Vectorized q(level) = ceil((n+1)(1-a))-th smallest calibration score."""

    def __init__(self, cal_scores):
        self.s = np.sort(np.asarray(cal_scores, dtype=np.float64))
        self.n = len(self.s)

    def q(self, a):
        a = np.asarray(a, dtype=np.float64)
        k = np.ceil((self.n + 1) * (1 - a)).astype(np.int64)
        out = np.where(k > self.n, np.inf, self.s[np.clip(k - 1, 0, self.n - 1)])
        return np.where(k <= 0, -np.inf, out)

    def beta(self, score):
        """beta_t = sup{b : score <= q(b)} = 1 - #{cal < score} / (n + 1)."""
        r = np.searchsorted(self.s, score, side="left")
        return 1.0 - r / (self.n + 1.0)


def run_aci(p_true, cal_scores, alpha, gamma):
    cq = CalQuantile(cal_scores)
    S, T = p_true.shape
    a = np.full(S, float(alpha))
    out = np.empty((S, T))
    for t in range(T):
        q = cq.q(a)
        out[:, t] = q
        err = ((1.0 - p_true[:, t]) > q).astype(np.float64)
        a = a + gamma * (alpha - err)
    return out


def dtaci_params(alpha, I, k):
    sigma = 1.0 / (2.0 * I)
    eta = np.sqrt(3.0 / I) * np.sqrt((np.log(k * I) + 2.0) /
                                     ((1 - alpha) ** 2 * alpha ** 3 + alpha ** 2 * (1 - alpha) ** 3))
    return sigma, eta


def run_dtaci(p_true, cal_scores, alpha, gammas=None, I=100, sigma=None, eta=None):
    """Gibbs and Candes (JMLR 2024) DtACI, weighted-average output."""
    if gammas is None:
        gammas = 0.001 * 2.0 ** np.arange(8)
    gammas = np.asarray(gammas, dtype=np.float64)
    k = len(gammas)
    s_def, e_def = dtaci_params(alpha, I, k)
    sigma = s_def if sigma is None else sigma
    eta = e_def if eta is None else eta
    cq = CalQuantile(cal_scores)
    S, T = p_true.shape
    a_exp = np.full((S, k), float(alpha))
    w = np.ones((S, k))
    out = np.empty((S, T))
    for t in range(T):
        p = w / w.sum(1, keepdims=True)
        a_t = (p * a_exp).sum(1)
        out[:, t] = cq.q(a_t)
        beta = cq.beta(1.0 - p_true[:, t])[:, None]
        d = beta - a_exp
        loss = alpha * d - np.minimum(0.0, d)
        wb = w * np.exp(-eta * loss)
        W = wb.sum(1, keepdims=True)
        w = (1 - sigma) * wb / W + sigma / k
        err = (a_exp >= beta).astype(np.float64)
        a_exp = a_exp + gammas[None, :] * (alpha - err)
    return out


# ----------------------------------------------------------------------------
# label-free batch methods
# ----------------------------------------------------------------------------

def ecp_thresholds(probs, q_hat, alpha, batch, order=2):
    """ECP: p_y * max(1, u_b)^order >= tau with tau = 1 - q_hat, u_b the (1-alpha)
    entropy quantile of the current batch. Returns per-sample q (in our score units)."""
    T = probs.shape[0]
    tau = 1.0 - q_hat
    H = entropy(probs)
    q = np.empty(T)
    for b0 in range(0, T, batch):
        u = np.quantile(H[b0:b0 + batch], 1 - alpha)
        scale = max(1.0, u) ** order
        q[b0:b0 + batch] = 1.0 - tau / scale
    return q


def fit_temperature(logits, labels, grid=None):
    """Temperature minimizing NLL on labeled calibration logits (grid search, exact)."""
    if grid is None:
        grid = np.exp(np.linspace(np.log(0.3), np.log(5.0), 200))
    z = np.asarray(logits, dtype=np.float64)
    best, bestT = np.inf, 1.0
    for T in grid:
        p = softmax(z, T)
        nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)).mean()
        if nll < best:
            best, bestT = nll, T
    return float(bestT)


def atc_threshold(probs, labels):
    """ATC (Garg et al., ICLR 2022) with negative-entropy score: threshold t such that
    the fraction of calibration samples with score > t equals calibration accuracy."""
    score = -entropy(probs)
    acc = (probs.argmax(1) == labels).mean()
    return float(np.quantile(score, 1.0 - acc))


def _temperature_for_confidence(z, target_conf, lo=0.05, hi=50.0, iters=40):
    """Bisection on T so that mean max softmax(z / T) equals target_conf (monotone in T)."""
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        c = softmax(z, mid).max(1).mean()
        if c > target_conf:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


def mass_threshold(pi, level):
    """Smallest set threshold t (sets {y : pi_y >= t}) whose estimated coverage
    mean_x sum_{y : pi_y(x) >= t} pi_y(x) reaches `level`. Returns t."""
    flat = np.sort(pi.ravel())[::-1]
    cum = np.cumsum(flat) / pi.shape[0]
    j = np.searchsorted(cum, level, side="left")
    j = min(j, len(flat) - 1)
    return float(flat[j])


class PMC:
    """Posterior-Mass Conformal (this work): a label-free threshold for each batch.

    Calibration (clean, labeled):
      1. T0: NLL temperature of the source model on the calibration split.
      2. t_atc: ATC negative-entropy threshold (accuracy estimator).
      3. level gamma*: the mass level at which the posterior-mass threshold on the
         calibration set reproduces the split-conformal threshold, i.e. the mass
         estimator is itself calibrated on clean data, so the method reduces to
         split CP when there is no shift.
    Test time, batch B (no labels), window W = B plus the previous `window - |B|` inputs:
      a. A_hat = fraction of the window with -entropy > t_atc (ATC accuracy estimate).
      b. T_B: temperature with mean max-softmax(z / T_B) = min(A_hat, conf at T0)
         (the posterior is only ever softened, never sharpened, relative to T0).
      c. pi = softmax(z / T_B); t_B = mass_threshold(pi_window, gamma* + margin).
      d. set(x) = {y : pi_y(x) >= t_B}; equivalently a per-sample threshold on the
         source probabilities via the monotone per-sample map pi <-> p.
    """

    def __init__(self, cal_logits, cal_labels, alpha, margin=0.0, window=256):
        self.alpha = alpha
        self.margin = margin
        self.window = window
        z = np.asarray(cal_logits, dtype=np.float64)
        self.T0 = fit_temperature(z, cal_labels)
        p0 = softmax(z)
        pT = softmax(z, self.T0)
        self.t_atc = atc_threshold(pT, cal_labels)
        # split-conformal threshold on the T0-posterior (scores 1 - pi_y)
        q_split = conformal_quantile(1.0 - pT[np.arange(len(cal_labels)), cal_labels], alpha)
        t_split = 1.0 - q_split
        # mass level reproducing t_split on the calibration set
        flat = np.sort(pT.ravel())[::-1]
        cum = np.cumsum(flat) / pT.shape[0]
        j = np.searchsorted(-flat, -t_split, side="right") - 1
        self.level = float(np.clip(cum[max(j, 0)], 0.0, 1.0 - 1e-9))
        self.q_split_T0 = q_split
        self.cal_acc = float((p0.argmax(1) == cal_labels).mean())

    def batch_temperature(self, zw):
        pT = softmax(zw, self.T0)
        a_hat = float((-entropy(pT) > self.t_atc).mean())
        conf0 = pT.max(1).mean()
        target = min(a_hat, conf0)
        if target >= conf0 - 1e-9:
            return self.T0, a_hat
        return float(_temperature_for_confidence(zw, max(target, 1.0 / zw.shape[1] + 1e-6))), a_hat

    def run(self, logits, batch):
        """logits: [T, K] stream. Returns (sets_mask_fn inputs): per-sample temperature
        and threshold t on pi = softmax(z / T_b)."""
        z = np.asarray(logits, dtype=np.float64)
        T = z.shape[0]
        temps = np.empty(T)
        thr = np.empty(T)
        ahat = np.empty(T)
        lvl = min(self.level + self.margin, 1.0 - 1e-9)
        for b0 in range(0, T, batch):
            b1 = min(b0 + batch, T)
            w0 = max(0, b1 - self.window)
            zw = z[w0:b1]
            Tb, a_hat = self.batch_temperature(zw)
            pi = softmax(zw, Tb)
            temps[b0:b1] = Tb
            thr[b0:b1] = mass_threshold(pi, lvl)
            ahat[b0:b1] = a_hat
        return temps, thr, ahat


def pmc_eval(logits, labels, temps, thr):
    """Coverage indicators and set sizes for PMC outputs."""
    z = np.asarray(logits, dtype=np.float64)
    pi = softmax(z / temps[:, None])
    cov = pi[np.arange(len(labels)), labels] >= thr
    size = (pi >= thr[:, None]).sum(1)
    return cov, size


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------

def recovery_time(cov, start, target, tol=0.02, window=250):
    """Steps after `start` until the forward window of `window` samples first reaches
    coverage >= target - tol. Returns None if never (censored)."""
    c = np.asarray(cov, dtype=np.float64)[start:]
    if len(c) < window:
        return None
    cs = np.concatenate([[0.0], np.cumsum(c)])
    fw = (cs[window:] - cs[:-window]) / window
    hit = np.where(fw >= target - tol)[0]
    return int(hit[0]) if len(hit) else None
