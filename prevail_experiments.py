"""PREVAIL experiments: forecast-to-prior map, label-shift methods, ablations, conformal triage.

Expects in CACHE: cohort2.parquet (patients), probs.npy (classifier probabilities), forecasts.parquet.
"""
import os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else CODE_DIR, 'prevail_core.py')).read())

K = 3
RECIFE = 261160


def load(cache):
    P = pd.read_parquet(os.path.join(cache, 'cohort2.parquet'))
    probs = np.load(os.path.join(cache, 'probs.npy'), allow_pickle=True).item()
    FC = pd.read_parquet(os.path.join(cache, 'forecasts.parquet'))
    return P, probs, FC


def recife_forecast(FC, h):
    f = FC[(FC.codigo_ibge.astype(str).str[:6].astype(int) == RECIFE) & (FC.h == h)].copy()
    f['wk'] = pd.to_datetime(f['date'])
    f['m'] = f['q0.5']; f['s'] = (f['q0.975'] - f['q0.025']) / 3.92
    f['inc'] = np.expm1(f['m']).clip(lower=0) / f['pop'] * 1e5
    f['obs_inc'] = f['casos'] / f['pop'] * 1e5
    return f[['wk', 'm', 's', 'inc', 'obs_inc', 'casos']].set_index('wk')


def week_feats(wk, inc, seasonal_only=False):
    w = pd.DatetimeIndex(wk).isocalendar().week.values.astype(float)
    cols = [np.sin(2 * np.pi * w / 52.18), np.cos(2 * np.pi * w / 52.18)]
    if not seasonal_only:
        cols = [np.log1p(inc)] + cols
    return np.column_stack(cols)


def fit_prior_map(P, fr, src_mask, seasonal_only=False):
    d = P[src_mask].join(fr[['inc']], on='wk', how='inner')
    X = week_feats(d.wk, d.inc, seasonal_only)
    m = LogisticRegression(max_iter=2000, C=1.0).fit(X, d.y)
    return m


def prior_from_map(m, wks, fr, seasonal_only=False):
    inc = fr.reindex(wks)['inc'].values
    X = week_feats(wks, inc, seasonal_only)
    return m.predict_proba(X)


def lagged_prior(P, wks, lag=8, window=8, fallback=None):
    """Prior from labels of cases notified `lag`..`lag+window-1` weeks earlier (closure delay)."""
    cnt = P.groupby(['wk', 'y']).size().unstack(fill_value=0).reindex(columns=range(K), fill_value=0)
    out = []
    for w in wks:
        lo = w - pd.Timedelta(weeks=lag + window - 1); hi = w - pd.Timedelta(weeks=lag)
        c = cnt[(cnt.index >= lo) & (cnt.index <= hi)].sum().values.astype(float)
        out.append((c + 0.5) / (c + 0.5).sum() if c.sum() >= 20 else fallback)
    return np.array(out)


def run_methods(P, p_cal, pi_s, prior_fc, kappa, prior_seas, p_val, y_val, test_mask, lagp=None,
                kappa_fixed=None, p_raw=None, pi_s_raw=None):
    """Return dict method -> (corrected probs for test rows, per-week prior estimates)."""
    T = P[test_mask]
    idx = np.where(test_mask)[0]
    weeks = T.wk.unique()
    res = {m: np.zeros((len(idx), K)) for m in ['Source', 'Oracle', 'Lagged labels', 'BBSE', 'MLLS-EM',
                                                'Forecast plug-in', 'MAP-EM (source prior)', 'MAP-EM (seasonal prior)',
                                                'PREVAIL (fixed κ)', 'PREVAIL', 'PREVAIL (no BCTS)']}
    pri = {m: {} for m in res}
    pos = {w: np.where(T.wk.values == w)[0] for w in weeks}
    true_pi = T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(K), fill_value=0)
    wk_list = list(prior_fc.index)
    for w in weeks:
        j = pos[w]; pw = p_cal[idx[j]]
        fc = prior_fc.loc[w].values; kap = kappa.loc[w]
        est = {
            'Source': pi_s,
            'Oracle': true_pi.loc[w].values,
            'Lagged labels': lagp.loc[w].values if lagp is not None else pi_s,
            'BBSE': bbse(p_val, y_val, pw, K),
            'MLLS-EM': map_em(pw, pi_s),
            'Forecast plug-in': fc,
            'MAP-EM (source prior)': map_em(pw, pi_s, alpha=kap * pi_s + 1),
            'MAP-EM (seasonal prior)': map_em(pw, pi_s, alpha=kap * prior_seas.loc[w].values + 1),
            'PREVAIL (fixed κ)': map_em(pw, pi_s, alpha=kappa_fixed * fc + 1),
            'PREVAIL': map_em(pw, pi_s, alpha=kap * fc + 1),
        }
        for m, e in est.items():
            res[m][j] = reweight(pw, e, pi_s) if m != 'Source' else pw
            pri[m][w] = e
        if p_raw is not None:
            pr = p_raw[idx[j]]
            e = map_em(pr, pi_s_raw, alpha=kap * fc + 1)
            res['PREVAIL (no BCTS)'][j] = reweight(pr, e, pi_s_raw); pri['PREVAIL (no BCTS)'][w] = e
    return res, pri, true_pi


def metrics(p, y):
    return dict(NLL=nll(p, y), Brier=multiclass_brier(p, y), ECE2=ece_class(p, y, 2), ECE0=ece_class(p, y, 0),
                AUROC=roc_auc_score(y, p, multi_class='ovr', average='macro'))


def prior_l1(pri, true_pi, weights):
    e = []
    for w, est in pri.items():
        e.append((np.abs(np.asarray(est) - true_pi.loc[w].values).sum(), weights.loc[w]))
    e = np.array(e)
    return np.average(e[:, 0], weights=e[:, 1])
