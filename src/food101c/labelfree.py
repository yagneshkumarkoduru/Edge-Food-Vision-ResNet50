"""
Label-free prediction-set methods for a stream of unlabeled batches (NumPy only).

Convention: THR / LAC sets C(x) = {y : p_y(x) >= tau}; a method outputs one
threshold tau per stream sample (tau may differ per batch or per sample). The
clean split-conformal threshold tau_D is the floor((n+1) alpha)-th smallest
true-class probability of the labeled clean calibration set.

Baselines (implemented from the papers and, for ECP / EACP, the official code):
  * ECP / EACP (Kasa, Zhang, Yang, Taylor, UAI 2025, arXiv 2406.01416v2):
        C(x) = {y : p_y(x) * max(1, u_b)^k >= tau_D},
    u_b = (1 - alpha) quantile of the entropies (nats) of the current batch
    (official code: utils.update_beta_batch), k = 1 (ECP1) or k = 2 (ECP2).
    EACP = the same rule on ETA-adapted logits. The official code omits the
    max(1, .) of the paper; `ecp_tau(..., paper_max=False)` reproduces the code.
  * WCP, weighted split conformal under covariate shift (Tibshirani, Barber,
    Candes, Ramdas, NeurIPS 2019) with the likelihood ratio estimated label-free by
    a logistic domain classifier (calibration vs the recent unlabeled stream
    window) on class-agnostic output features.

This work:
  * RTC, regressed-threshold conformal: tau_b = min(tau_D, sigmoid(phi_b . beta)),
    phi_b a vector of label-free statistics of the model outputs on a sliding
    window ending at the current batch, beta a linear quantile regression (level
    rho) of the oracle logit-threshold on phi, fitted on labeled clean data under
    TRAINING-ONLY synthetic shift families (never the test corruptions). rho and
    the window are chosen by leave-one-shift-family-out validation.
"""

import numpy as np

EPS = 1e-6


def softmax(z, axis=-1):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def entropy(p, axis=-1):
    return -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=axis)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def split_tau(p_true_cal, alpha):
    """Largest tau with P_cal(p_true >= tau) guarantee: the floor((n+1) alpha)-th smallest p_true."""
    s = np.sort(np.asarray(p_true_cal, dtype=np.float64))
    k = int(np.floor((len(s) + 1) * alpha))
    return 0.0 if k < 1 else float(s[k - 1])


def eval_sets(P, labels, tau):
    """Coverage indicator and set size per sample for thresholds tau (scalar or [T])."""
    tau = np.broadcast_to(np.asarray(tau, dtype=np.float64), (P.shape[0],))
    cov = P[np.arange(len(labels)), labels] >= tau
    size = (P >= tau[:, None]).sum(1)
    return cov, size


# ----------------------------------------------------------------------------
# ECP / EACP
# ----------------------------------------------------------------------------

def ecp_tau(P, tau_D, alpha, batch, order, paper_max=True):
    T = P.shape[0]
    H = entropy(P)
    tau = np.empty(T)
    for b0 in range(0, T, batch):
        u = float(np.quantile(H[b0:b0 + batch], 1 - alpha))
        if paper_max:
            u = max(1.0, u)
        tau[b0:b0 + batch] = tau_D / (u ** order)
    return tau


# ----------------------------------------------------------------------------
# WCP with a label-free logistic domain classifier
# ----------------------------------------------------------------------------

def output_features(P, k=10):
    """Class-agnostic features of a softmax vector: top-k log-probs, entropy."""
    top = -np.sort(-P, axis=1)[:, :k]
    return np.concatenate([np.log(np.clip(top, 1e-12, 1)), entropy(P)[:, None]], 1)


def fit_logistic(X, y, l2=1e-2, iters=30):
    """Newton's method for L2-regularized logistic regression (intercept unpenalized)."""
    Xb = np.concatenate([np.ones((len(X), 1)), X], 1)
    w = np.zeros(Xb.shape[1])
    R = l2 * np.eye(Xb.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = sigmoid(Xb @ w)
        g = Xb.T @ (p - y) / len(y) + R @ w
        Hs = (Xb * (p * (1 - p))[:, None]).T @ Xb / len(y) + R + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(Hs, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def wcp_tau(P, P_cal, p_true_cal, alpha, batch, window=1024, refit_every=4, n_cal_fit=2048, seed=0):
    """Per-sample WCP threshold. Weighted quantile of calibration scores s_i = 1 - p_true_i
    with weights r(x_i) and a point mass r(x) at +inf (Tibshirani et al. 2019, Cor. 1);
    r = odds of the domain classifier times n_cal / n_test."""
    rng = np.random.default_rng(seed)
    T = P.shape[0]
    Fc = output_features(P_cal)
    Fs = output_features(P)
    mu, sd = Fc.mean(0), Fc.std(0) + 1e-6
    Fc = (Fc - mu) / sd
    Fs = (Fs - mu) / sd
    order = np.argsort(1.0 - p_true_cal)
    s_sorted = (1.0 - p_true_cal)[order]
    Fc_sorted = Fc[order]
    tau = np.empty(T)
    w = None
    for bi, b0 in enumerate(range(0, T, batch)):
        b1 = min(b0 + batch, T)
        if w is None or bi % refit_every == 0:
            w0 = max(0, b1 - window)
            Xt = Fs[w0:b1]
            ci = rng.choice(len(Fc), size=min(n_cal_fit, len(Fc)), replace=False)
            X = np.concatenate([Fc[ci], Xt])
            yy = np.concatenate([np.zeros(len(ci)), np.ones(len(Xt))])
            w = fit_logistic(X, yy)
            prior = len(ci) / len(Xt)
            lr_cal = np.exp(np.clip(w[0] + Fc_sorted @ w[1:], -30, 30)) * prior
            cum = np.cumsum(lr_cal)
            W_cal = cum[-1]
        r_test = np.exp(np.clip(w[0] + Fs[b0:b1] @ w[1:], -30, 30)) * prior
        need = (1 - alpha) * (W_cal + r_test)
        k = np.searchsorted(cum, need, side="left")
        q = np.where(k >= len(s_sorted), np.inf, s_sorted[np.clip(k, 0, len(s_sorted) - 1)])
        tau[b0:b1] = 1.0 - q            # q = inf -> tau = -inf -> every class
    return tau


# ----------------------------------------------------------------------------
# RTC (this work)
# ----------------------------------------------------------------------------

FEATURE_NAMES = ["logit_mean_maxprob", "mean_norm_entropy", "q90_norm_entropy", "atc_accuracy",
                 "logit_mass_threshold", "logit_q10_maxprob"]


def atc_threshold(P_cal, labels_cal):
    """ATC (Garg et al., ICLR 2022), negative-entropy score: threshold t with
    P_cal(-H > t) = calibration accuracy."""
    s = -entropy(P_cal)
    acc = (P_cal.argmax(1) == labels_cal).mean()
    return float(np.quantile(s, 1.0 - acc))


def mass_threshold(top, level):
    """Smallest tau with mean_x sum_{y : p_y(x) >= tau} p_y(x) >= level (top-k probs per row)."""
    flat = np.sort(top.ravel())[::-1]
    cum = np.cumsum(flat) / top.shape[0]
    j = min(int(np.searchsorted(cum, level, side="left")), len(flat) - 1)
    return float(flat[j])


def window_features(P, batch, window, t_atc, alpha, topk=20):
    """phi_b for every batch b: statistics of the last `window` samples ending at batch b."""
    T, K = P.shape
    H = entropy(P)
    Hn = H / np.log(K)
    m = P.max(1)
    top = -np.sort(-P, axis=1)[:, :topk]
    nb = (T + batch - 1) // batch
    F = np.empty((nb, len(FEATURE_NAMES)))
    for b in range(nb):
        b1 = min((b + 1) * batch, T)
        sl = slice(max(0, b1 - window), b1)
        F[b] = [logit(m[sl].mean()), Hn[sl].mean(), np.quantile(Hn[sl], 0.9), (-H[sl] > t_atc).mean(),
                logit(mass_threshold(top[sl], 1 - alpha)), logit(np.quantile(m[sl], 0.1))]
    return F


def _pinball_fit(X, y, wts, rho, l2=1e-3, iters=4000, lr=0.02, delta=0.02, seed=0):
    """Linear quantile regression (smoothed pinball, Adam). X standardized, intercept first column."""
    rng = np.random.default_rng(seed)
    beta = np.zeros(X.shape[1])
    beta[0] = np.average(y, weights=wts)
    m = np.zeros_like(beta)
    v = np.zeros_like(beta)
    wn = wts / wts.sum()
    pen = np.full(X.shape[1], l2)
    pen[0] = 0.0
    for t in range(1, iters + 1):
        r = y - X @ beta
        # derivative of the Huber-smoothed pinball loss w.r.t. the residual
        g_r = np.where(r > delta, rho, np.where(r < -delta, rho - 1.0,
                       np.where(r >= 0, rho * r / delta, (1.0 - rho) * r / delta)))
        grad = -(X * (wn * g_r)[:, None]).sum(0) + 2 * pen * beta
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        beta -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    del rng
    return beta


class RTC:
    """Regressed-threshold conformal (label-free at test time)."""

    def __init__(self, tau_D, t_atc, alpha, window, rho, batch=64):
        self.tau_D, self.t_atc, self.alpha = tau_D, t_atc, alpha
        self.window, self.rho, self.batch = window, rho, batch
        self.mu = self.sd = self.beta = None

    def features(self, P):
        return window_features(P, self.batch, self.window, self.t_atc, self.alpha)

    def fit(self, feats, targets, weights):
        """feats [N, d] rows, targets [N] = logit of the oracle threshold, weights [N]."""
        self.mu = feats.mean(0)
        self.sd = feats.std(0) + 1e-6
        X = np.concatenate([np.ones((len(feats), 1)), (feats - self.mu) / self.sd], 1)
        self.beta = _pinball_fit(X, targets, weights, self.rho)
        return self

    def batch_tau(self, F):
        X = np.concatenate([np.ones((len(F), 1)), (F - self.mu) / self.sd], 1)
        return np.minimum(self.tau_D, sigmoid(X @ self.beta))

    def tau(self, P, F=None):
        F = self.features(P) if F is None else F
        tb = self.batch_tau(F)
        return np.repeat(tb, self.batch)[:P.shape[0]]


def training_rows(F, n_clean, batch, window, p_true_shift, alpha):
    """Rows of one training stream: windows that lie entirely inside the shifted part,
    labeled with the oracle threshold of that condition (alpha-quantile of p_true)."""
    nb = F.shape[0]
    b_end = np.minimum((np.arange(nb) + 1) * batch, n_clean + len(p_true_shift))
    ok = b_end - window >= n_clean
    target = logit(np.quantile(p_true_shift, alpha))
    return F[ok], np.full(ok.sum(), target)


# ----------------------------------------------------------------------------
# Prior-art label-free threshold predictors (Yilmaz and Heckel, arXiv 2210.04166):
#   QTC (their method): closed-form quantile matching on max-softmax scores, then
#       source calibration at the estimated miscoverage beta.
#   CHR- / DCR (their regression baselines, after Guillory et al. 2021 and Deng and
#       Zheng 2021): a 4-layer ReLU MLP maps a statistic of the unlabeled scores to the
#       conformal threshold, fitted by MSE on labeled synthetic shifts.
# Streaming use here: statistics on the same sliding window as RTC.
# ----------------------------------------------------------------------------

def qtc_tau(P, P_cal, p_true_cal, alpha, batch, window):
    """QTC (Eq. 6-9 of arXiv 2210.04166) per batch on a sliding window of target scores."""
    s_src = P_cal.max(1)
    s_tgt = P.max(1)
    q_src = np.quantile(s_src, 1 - alpha)
    T = P.shape[0]
    tau = np.empty(T)
    for b0 in range(0, T, batch):
        b1 = min(b0 + batch, T)
        w = s_tgt[max(0, b1 - window):b1]
        q_t = np.quantile(w, alpha)
        beta_t = float((s_src < q_t).mean())
        beta_s = 1.0 - float((w < q_src).mean())
        beta = min(beta_t, beta_s)
        tau[b0:b1] = split_tau(p_true_cal, beta)
    return tau


def chr_minus_features(P, batch, window, bins=20):
    m = P.max(1)
    T = P.shape[0]
    nb = (T + batch - 1) // batch
    F = np.empty((nb, bins - 1))
    for b in range(nb):
        b1 = min((b + 1) * batch, T)
        h, _ = np.histogram(m[max(0, b1 - window):b1], bins=bins, range=(0.0, 1.0))
        F[b] = (h / h.sum())[:-1]
    return F


def dcr_features(P, batch, window, conf_src):
    m = P.max(1)
    T = P.shape[0]
    nb = (T + batch - 1) // batch
    F = np.empty((nb, 1))
    for b in range(nb):
        b1 = min((b + 1) * batch, T)
        F[b, 0] = m[max(0, b1 - window):b1].mean() - conf_src
    return F


class MLPReg:
    """4-layer ReLU MLP (d -> 64 -> 64 -> 64 -> 1), full-batch Adam on weighted MSE."""

    def __init__(self, hidden=64, iters=3000, lr=1e-3, seed=0):
        self.h, self.iters, self.lr, self.seed = hidden, iters, lr, seed

    def fit(self, X, y, w):
        rng = np.random.default_rng(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xs = (X - self.mu) / self.sd
        self.ym, self.ys = float(np.average(y, weights=w)), float(np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w)) + 1e-6)
        yt = (y - self.ym) / self.ys
        wn = w / w.sum()
        dims = [X.shape[1], self.h, self.h, self.h, 1]
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for t in range(1, self.iters + 1):
            acts = [Xs]
            for i in range(4):
                z = acts[-1] @ self.W[i] + self.b[i]
                acts.append(np.maximum(z, 0) if i < 3 else z)
            g = (2 * wn * (acts[-1][:, 0] - yt))[:, None]
            gW, gb = [None] * 4, [None] * 4
            for i in range(3, -1, -1):
                gW[i] = acts[i].T @ g
                gb[i] = g.sum(0)
                if i > 0:
                    g = (g @ self.W[i].T) * (acts[i] > 0)
            grads = gW + gb
            for j, (p, gr) in enumerate(zip(params, grads)):
                m[j] = 0.9 * m[j] + 0.1 * gr
                v[j] = 0.999 * v[j] + 0.001 * gr ** 2
                p -= self.lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def predict(self, X):
        a = (X - self.mu) / self.sd
        for i in range(4):
            a = a @ self.W[i] + self.b[i]
            if i < 3:
                a = np.maximum(a, 0)
        return a[:, 0] * self.ys + self.ym


class RegressedThresholdBaseline:
    """Prior-art regression baseline: kind 'chr-' (target tau) or 'dcr' (target tau - tau_D)."""

    def __init__(self, kind, tau_D, conf_src, window, batch=64):
        self.kind, self.tau_D, self.conf_src, self.window, self.batch = kind, tau_D, conf_src, window, batch

    def features(self, P):
        if self.kind == "chr-":
            return chr_minus_features(P, self.batch, self.window)
        return dcr_features(P, self.batch, self.window, self.conf_src)

    def fit(self, feats, taus, weights):
        target = taus - (self.tau_D if self.kind == "dcr" else 0.0)
        self.reg = MLPReg().fit(feats, target, weights)
        return self

    def tau(self, P):
        pred = self.reg.predict(self.features(P)) + (self.tau_D if self.kind == "dcr" else 0.0)
        return np.repeat(np.clip(pred, 0.0, 1.0), self.batch)[:P.shape[0]]


class RTCMSE(RTC):
    """Ablation of RTC: same features, window and tau_D cap, but ordinary least squares
    (mean regression) instead of the LOFO-selected conservative quantile level."""

    def fit(self, feats, targets, weights):
        self.mu = feats.mean(0)
        self.sd = feats.std(0) + 1e-6
        X = np.concatenate([np.ones((len(feats), 1)), (feats - self.mu) / self.sd], 1)
        sw = np.sqrt(weights / weights.sum())
        self.beta = np.linalg.lstsq(X * sw[:, None], targets * sw, rcond=None)[0]
        return self


class SACCP:
    """Prior art adapted to conformal: Surrogate Adaptive Calibration (Salvador et al.,
    arXiv 2106.03762) builds labeled surrogate calibration sets by corrupting the clean
    calibration data and picks the surrogate whose mean max-softmax is closest to the
    unlabeled target's. They then fit a temperature; here the split-CP threshold of the
    chosen surrogate is used instead. Surrogates: the clean set plus every training-only
    shift condition (a richer surrogate family than their single held-out corruption).
    Target statistic: mean max-softmax on the same sliding window as the other methods."""

    def __init__(self, alpha, window, batch=64):
        self.alpha, self.window, self.batch = alpha, window, batch

    def fit(self, surrogates):
        """surrogates: list of (P [n, K], labels [n]) labeled surrogate calibration sets."""
        self.mu = np.array([P.max(1).mean() for P, y in surrogates])
        self.taus = np.array([split_tau(P[np.arange(len(y)), y], self.alpha) for P, y in surrogates])
        return self

    def tau(self, P):
        m = P.max(1)
        T = P.shape[0]
        out = np.empty(T)
        for b0 in range(0, T, self.batch):
            b1 = min(b0 + self.batch, T)
            mu_t = m[max(0, b1 - self.window):b1].mean()
            out[b0:b1] = self.taus[int(np.argmin(np.abs(self.mu - mu_t)))]
        return out


class ECPK:
    """ECP / EACP with the exponent k tuned on the training-only shifts (same tuning
    budget as RTC), for a matched-tuning comparison. k = 2 is the paper's ECP2."""

    def __init__(self, tau_D, alpha, k, batch=64):
        self.tau_D, self.alpha, self.k, self.batch = tau_D, alpha, k, batch

    def tau(self, P):
        return ecp_tau(P, self.tau_D, self.alpha, self.batch, self.k)


DELTAS = np.round(np.arange(-3.0, 3.01, 0.1), 2)


def shift_curve(P, labels, tau, n_clean):
    """Coverage and mean set size on the shifted part for tau' = sigmoid(logit(tau) + delta),
    delta in DELTAS (a one-parameter family through each method's own thresholds)."""
    tau = np.broadcast_to(np.asarray(tau, dtype=np.float64), (P.shape[0],))[n_clean:]
    Ps, ys = P[n_clean:], labels[n_clean:]
    pt = Ps[np.arange(len(ys)), ys]
    fin = tau > 0
    out = []
    for d in DELTAS:
        t = np.where(fin, sigmoid(logit(np.clip(tau, EPS, 1 - EPS)) + d), tau)
        out.append(((pt >= t).mean(), (Ps >= t[:, None]).sum(1).mean()))
    return np.array(out)


def size_at_coverage(curve, target):
    """Interpolated mean set size at mean coverage `target` from a [len(DELTAS), 2] curve
    (coverage decreases as delta increases)."""
    cov, size = curve[:, 0], curve[:, 1]
    order = np.argsort(cov)
    cov, size = cov[order], size[order]
    if target < cov[0] or target > cov[-1]:
        return None
    return float(np.interp(target, cov, size))


# ----------------------------------------------------------------------------
# Proxy-feedback conformal (PFC, this work; EVIDENCE.md section 8.8)
# ----------------------------------------------------------------------------

def proxy_track(p_proxy_true, q0, alpha_p, gamma_p):
    """Online quantile tracking on the proxy stream with its exact labels.
    Proxy score s'_t = 1 - p_r(T_r x_t); returns the proxy probability threshold
    tau'_t = 1 - q'_t used at time t (computed from proxy labels up to t - 1)."""
    s = 1.0 - np.asarray(p_proxy_true, dtype=np.float64)
    q = float(q0)
    out = np.empty(len(s))
    for t in range(len(s)):
        out[t] = q
        err = 1.0 if s[t] > q else 0.0
        q = min(1.0, max(0.0, q + gamma_p * (err - alpha_p)))
    return 1.0 - out


class PFC:
    """tau_t = min(tau_D, sigmoid(a + b * logit(tau'_t) - m)): main threshold from the
    online-tracked proxy threshold through a monotone (linear in logit space) coupling
    fitted on training-only shifts, minus a margin m chosen from held-out-family
    coupling residuals."""

    def __init__(self, tau_D, alpha, alpha_p, gamma_p, q0_proxy):
        self.tau_D, self.alpha, self.alpha_p, self.gamma_p, self.q0 = tau_D, alpha, alpha_p, gamma_p, q0_proxy
        self.a, self.b, self.m = 0.0, 1.0, 0.0

    @staticmethod
    def coupling(x, y):
        X = np.stack([np.ones_like(x), x], 1)
        a, b = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(a), float(max(b, 1e-3))          # monotone increasing

    def fit(self, x, y, margin):
        self.a, self.b = self.coupling(np.asarray(x), np.asarray(y))
        self.m = float(margin)
        return self

    def tau(self, P, p_proxy_true):
        tp = proxy_track(p_proxy_true, self.q0, self.alpha_p, self.gamma_p)
        return np.minimum(self.tau_D, sigmoid(self.a + self.b * logit(tp) - self.m))
