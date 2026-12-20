"""Run every PREVAIL experiment. Assumes: P (cohort), probs (dict model->probabilities), FC (forecasts),
functions from prevail_core / prevail_experiments, and setup(), kappa_series() as defined in the notebook."""
import time
from scipy.stats import wilcoxon
METHODS = ['Source', 'Lagged labels', 'BBSE', 'MLLS-EM', 'Forecast plug-in', 'PREVAIL', 'Oracle']
ABLATE = ['MLLS-EM', 'MAP-EM (source prior)', 'MAP-EM (seasonal prior)', 'PREVAIL (fixed κ)', 'PREVAIL (no BCTS)', 'PREVAIL']
YEARS = [2022, 2024, 2025]
rng = np.random.default_rng(0)


def eval_set(res, pri, tp, mask, nw):
    yy = y[mask]
    out = {}
    for m, p in res.items():
        if not np.isfinite(p).all() or p.sum() == 0:
            continue
        r = metrics(p, yy)
        r['Eprior'] = prior_l1(pri[m], tp, nw) if pri[m] else np.nan
        out[m] = r
    return out


def run_seed(key, h=1, k0=None):
    S = setup(key, h)
    kap = kappa_series(S, k0)
    res, pri, tp = run_methods(P, S['p_cal'], S['pi_s'], S['prior_fc'], kap, S['prior_seas'], S['p_cal'][val], y[val], tst,
                               lagp=S['lagp'], kappa_fixed=k0 / 2, p_raw=S['p_raw'], pi_s_raw=S['pi_s_raw'])
    return S, res, pri, tp


def weekly_nll(res, mask):
    T = P[mask]
    d = {}
    for m, p in res.items():
        ll = -np.log(np.clip(p[np.arange(len(p)), y[mask]], 1e-12, 1))
        d[m] = pd.Series(ll).groupby(T.wk.values).mean()
    return pd.DataFrame(d)


def block_boot(values_by_week, weights, n_boot=1000, block=8):
    """moving-block bootstrap of a weighted weekly mean"""
    v = np.asarray(values_by_week); w = np.asarray(weights); n = len(v)
    nb = int(np.ceil(n / block)); stats = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        stats.append(np.average(v[idx], weights=w[idx]))
    return np.percentile(stats, [2.5, 97.5])


def main_results(k0, seeds=range(5), h=1):
    """E1/E2: main comparison and ablation over seeds; returns per-seed tables and seed-0 artefacts."""
    rows = []; art = None
    nw = P.groupby('wk').size()
    for sd in seeds:
        S, res, pri, tp = run_seed(('lgbm', sd), h, k0)
        for yr in YEARS + ['pooled']:
            m = tst & ((P.year == yr).values if yr != 'pooled' else True)
            sub = {k: v[m[tst]] for k, v in res.items()}
            wks = set(P.loc[m, 'wk'])
            pri_sub = {kk: {w: e for w, e in pri[kk].items() if w in wks} for kk in pri}
            ev = eval_set(sub, pri_sub, tp, m, nw)
            for meth, r in ev.items():
                rows.append(dict(seed=sd, year=yr, method=meth, **r))
        if sd == 0:
            art = (S, res, pri, tp)
    return pd.DataFrame(rows), art


def crc_triage(S, res, alphas=(0.05, 0.10, 0.15, 0.20, 0.25), rstar=0.10, method='PREVAIL'):
    """E8: conformal risk control on the class-2 source score; escalation by corrected risk."""
    pool = (val | cal) & (y == 2)
    s_pool = S['p_cal'][pool, 2]
    s_test = S['p_cal'][tst, 2]
    yt = y[tst]; pt = res[method][:, 2]
    out = []
    for a in alphas:
        lam = crc_threshold(s_pool, a)
        home = s_test < lam
        for yr in YEARS + ['pooled']:
            m = (P.year.values[tst] == yr) if yr != 'pooled' else np.ones(len(yt), bool)
            pos = (yt == 2) & m
            out.append(dict(alpha=a, year=yr, lam=lam, n2_pool=int(pool.sum()), miss=home[pos].mean(), n_pos=int(pos.sum()),
                            home=home[m].mean(), escalate=((~home) & (pt >= rstar))[m].mean()))
    return pd.DataFrame(out)


def guideline_rule(df):
    """WHO/PAHO Group B criteria observable at first contact (1 = Group B, 0 = Group A)."""
    special = (df.age < 2) | (df.age >= 65) | (df.pregnant == 1)
    comorb = df[['diabetes', 'haematologic', 'liver', 'renal', 'hypertension', 'pepticulcer', 'autoimmune']].fillna(0).sum(1) > 0
    bleed = (df.petechiae == 1) | (df.tourniquet == 1)
    return (special | comorb | bleed).astype(int).values


def batch_size_study(S, k0, sizes=(5, 10, 20, 40, 80), reps=30, seed=0):
    """E3: prior error of data-only EM vs forecast-anchored MAP-EM when only n patients per week are seen."""
    r = np.random.default_rng(seed)
    T = P[tst]; idx = np.where(tst)[0]
    kap = kappa_series(S, k0)
    true_pi = T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(K), fill_value=0)
    out = []
    for n in sizes:
        for w in T.wk.unique():
            j = idx[T.wk.values == w]
            if len(j) < n: continue
            for _ in range(reps):
                jj = r.choice(j, n, replace=False); pw = S['p_cal'][jj]
                e_em = map_em(pw, S['pi_s']); e_pv = map_em(pw, S['pi_s'], alpha=kap.loc[w] * S['prior_fc'].loc[w].values + 1)
                e_src = map_em(pw, S['pi_s'], alpha=kap.loc[w] * S['pi_s'] + 1)
                tpw = true_pi.loc[w].values
                out.append(dict(n=n, wk=w, EM=np.abs(e_em - tpw).sum(), PREVAIL=np.abs(e_pv - tpw).sum(), SRC=np.abs(e_src - tpw).sum(),
                                PLUG=np.abs(S['prior_fc'].loc[w].values - tpw).sum()))
    return pd.DataFrame(out)


def forecast_error_study(S, k0, factors=(0.25, 0.5, 1.0, 2.0, 4.0), h=1):
    """E4: multiply the forecast incidence by a factor and re-run the prior map and MAP-EM."""
    f0 = fr[h].copy(); out = []
    pm = fit_prior_map(P, f0, trn)
    T = P[tst]; idx = np.where(tst)[0]; kap = kappa_series(S, k0)
    true_pi = T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(K), fill_value=0)
    nw = T.groupby('wk').size()
    for fac in factors:
        f = f0.copy(); f['inc'] = f['inc'] * fac
        wk = T.wk.unique()
        pf = pd.DataFrame(prior_from_map(pm, wk, f), index=wk)
        e_plug = []; e_pv = []
        for w in wk:
            pw = S['p_cal'][idx[T.wk.values == w]]
            e_plug.append(np.abs(pf.loc[w].values - true_pi.loc[w].values).sum())
            e_pv.append(np.abs(map_em(pw, S['pi_s'], alpha=kap.loc[w] * pf.loc[w].values + 1) - true_pi.loc[w].values).sum())
        out.append(dict(factor=fac, plug=np.average(e_plug, weights=nw.loc[wk]), prevail=np.average(e_pv, weights=nw.loc[wk])))
    return pd.DataFrame(out)


def label_shift_diagnostic(feat_cols, seed=0):
    """E9: within each class, can a classifier tell source-period patients from test-year patients?
    AUROC near 0.5 supports q(x|y) = p(x|y)."""
    from sklearn.model_selection import cross_val_predict
    out = []
    for k in range(K):
        for yr in YEARS:
            m = ((P.split.isin(['src', 'srcval'])) | (P.year == yr)).values & (y == k)
            d = P[m]; lab = (d.year == yr).astype(int).values
            if lab.sum() < 30: continue
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1, n_jobs=2, random_state=seed)
            pr = cross_val_predict(clf, d[feat_cols].astype(float), lab, cv=5, method='predict_proba')[:, 1]
            out.append(dict(cls=k, year=yr, n_src=int((lab == 0).sum()), n_tgt=int(lab.sum()), auc=roc_auc_score(lab, pr)))
    # marginal (all classes pooled) for reference
    for yr in YEARS:
        m = ((P.split.isin(['src', 'srcval'])) | (P.year == yr)).values
        d = P[m]; lab = (d.year == yr).astype(int).values
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1, n_jobs=2, random_state=seed)
        pr = cross_val_predict(clf, d[feat_cols].astype(float), lab, cv=5, method='predict_proba')[:, 1]
        out.append(dict(cls='all', year=yr, n_src=int((lab == 0).sum()), n_tgt=int(lab.sum()), auc=roc_auc_score(lab, pr)))
    return pd.DataFrame(out)


def decision_curve(res, methods, thresholds=np.arange(0.01, 0.21, 0.01)):
    yt = (y[tst] == 2)
    rows = []
    for th in thresholds:
        r = dict(pt=th, treat_all=yt.mean() - (1 - yt.mean()) * th / (1 - th))
        for m in methods:
            r[m] = net_benefit(yt, res[m][:, 2] >= th, th)
        rows.append(r)
    return pd.DataFrame(rows)
