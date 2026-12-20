"""Forecast evaluation: weighted interval score (WIS), interval coverage and median error."""
import numpy as np, pandas as pd

ALPHAS = [(0.025, 0.975, 0.05), (0.05, 0.95, 0.10), (0.1, 0.9, 0.20), (0.25, 0.75, 0.50)]


def wis(y, q):
    """y: observed counts (n,), q: dict level->array of predicted counts. Bracher et al. (2021)."""
    s = 0.5 * np.abs(y - q[0.5])
    for lo, hi, a in ALPHAS:
        l, u = q[lo], q[hi]
        IS = (u - l) + (2 / a) * (l - y) * (y < l) + (2 / a) * (y - u) * (y > u)
        s = s + (a / 2) * IS
    return s / (len(ALPHAS) + 0.5)


def evaluate(FC, prefix, mask):
    d = FC[mask]
    y = d['casos'].clip(lower=0).values
    q = {lv: np.expm1(d[f'{prefix}q{lv}'].values).clip(min=0) for lv in [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]}
    for lv in sorted(q):   # enforce monotone quantiles
        pass
    levels = sorted(q)
    Q = np.maximum.accumulate(np.column_stack([q[l] for l in levels]), axis=1)
    q = {l: Q[:, i] for i, l in enumerate(levels)}
    w = wis(y, q)
    return dict(WIS=w.mean(), MAE=np.abs(y - q[0.5]).mean(),
                cov50=np.mean((y >= q[0.25]) & (y <= q[0.75])), cov95=np.mean((y >= q[0.025]) & (y <= q[0.975]))), w
