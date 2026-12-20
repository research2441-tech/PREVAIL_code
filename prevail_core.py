"""PREVAIL core: label-shift estimation, forecast-anchored MAP-EM, and conformal risk control.

All functions work on probability matrices of shape (n, K) and class-prior vectors of length K.
"""
import numpy as np
from scipy.optimize import minimize

EPS = 1e-12


def bcts_fit(logp, y, K):
    """Bias-corrected temperature scaling: softmax(logp / T + b). Returns (T, b)."""
    Y = np.eye(K)[y]

    def nll(theta):
        T = np.exp(theta[0]); b = np.r_[0.0, theta[1:]]
        z = logp / T + b
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -(Y * lp).sum() / len(y)

    res = minimize(nll, np.zeros(K), method='L-BFGS-B')
    return np.exp(res.x[0]), np.r_[0.0, res.x[1:]]


def bcts_apply(p, T, b):
    z = np.log(np.clip(p, EPS, 1)) / T + b
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def reweight(p, pi_t, pi_s):
    """Bayes prior correction: p_t(k|x) proportional to w(k) p_s(k|x), w = pi_t / pi_s."""
    w = np.asarray(pi_t) / np.asarray(pi_s)
    q = p * w
    return q / q.sum(1, keepdims=True)


def map_em(p, pi_s, alpha=None, n_iter=200, tol=1e-8):
    """MAP-EM for the target prior with an optional Dirichlet(alpha) prior.

    alpha=None gives the maximum-likelihood EM of Saerens et al. (2002).
    With n = 0 patients and alpha supplied, the estimate is the Dirichlet mode.
    """
    K = len(pi_s)
    n = p.shape[0]
    a = np.ones(K) if alpha is None else np.asarray(alpha, float)
    if n == 0:
        m = np.maximum(a - 1, 0)
        return m / m.sum() if m.sum() > 0 else np.asarray(pi_s)
    pi = np.asarray(pi_s, float).copy()
    for _ in range(n_iter):
        r = reweight(p, pi, pi_s)
        new = r.sum(0) + (a - 1)
        new = np.maximum(new, EPS)
        new = new / new.sum()
        if np.abs(new - pi).sum() < tol:
            pi = new
            break
        pi = new
    return pi


def bbse(p_val, y_val, p_tgt, K):
    """Black-box shift estimation with hard predictions (Lipton et al., 2018)."""
    yh_v = p_val.argmax(1); yh_t = p_tgt.argmax(1)
    C = np.zeros((K, K))
    for a, b in zip(yh_v, y_val):
        C[a, b] += 1
    C /= len(y_val)
    mu = np.bincount(yh_t, minlength=K) / max(len(yh_t), 1)
    pi_s = np.bincount(y_val, minlength=K) / len(y_val)
    try:
        w = np.linalg.lstsq(C, mu, rcond=None)[0]
    except np.linalg.LinAlgError:
        w = np.ones(K)
    w = np.clip(w, 0, None)
    pi = w * pi_s
    return pi / pi.sum() if pi.sum() > 0 else pi_s


def crc_threshold(scores_pos, alpha, grid=None):
    """Conformal risk control for the false-negative rate of the positive class.

    A patient is sent home when score < lambda. The loss of a positive patient is
    1{score < lambda}. Returns the largest lambda with
    (n/(n+1)) * Rhat(lambda) + 1/(n+1) <= alpha (Angelopoulos et al., 2024).
    """
    s = np.sort(np.asarray(scores_pos))
    n = len(s)
    if grid is None:
        grid = np.unique(np.r_[0.0, s, 1.0])
    risk = np.searchsorted(s, grid, side='left') / n          # fraction strictly below lambda
    ok = (n / (n + 1)) * risk + 1 / (n + 1) <= alpha
    return grid[ok].max() if ok.any() else 0.0


def multiclass_brier(p, y):
    Y = np.eye(p.shape[1])[y]
    return ((p - Y) ** 2).sum(1).mean()


def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean()


def ece_class(p, y, k, n_bins=10):
    """Expected calibration error of the one-vs-rest probability of class k (equal-mass bins)."""
    pk = p[:, k]; yk = (y == k).astype(float)
    order = np.argsort(pk)
    bins = np.array_split(order, n_bins)
    return sum(len(b) / len(pk) * abs(yk[b].mean() - pk[b].mean()) for b in bins if len(b))


def net_benefit(y_pos, refer, pt):
    n = len(y_pos)
    tp = np.sum(refer & y_pos); fp = np.sum(refer & ~y_pos)
    return tp / n - fp / n * pt / (1 - pt)
