#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-19 14:03 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_c62q527c2arv6bmwz6ck024ftw · succeeded ─────────────────────────────────────────────
import os, shutil, pandas as pd, numpy as np
cache = os.path.join(os.environ['CS_WORKDIR'], '.cache'); os.makedirs(cache, exist_ok=True)
for f in ['recife.parquet','mt2024.parquet']:
    shutil.copy(f'/home/claude/data/{f}', os.path.join(cache, f))
r = pd.read_parquet(os.path.join(cache,'recife.parquet'))
print(r.shape)
print(list(r.columns))
m = pd.read_parquet(os.path.join(cache,'mt2024.parquet'))
print(m.shape); print(m.head(3).T)

# ── cell 2 · run_qaf9x1qwh4b6fb49eqgvktr3gs · succeeded ─────────────────────────────────────────────
import pandas as pd, numpy as np, os
cache = os.path.join(os.environ['CS_WORKDIR'], '.cache')
r = pd.read_parquet(os.path.join(cache,'recife.parquet'))
def coalesce(a,b):
    return r[a].where(r[a].notna() & (r[a].astype(str)!=''), r[b])
r['cls'] = coalesce('tp_classificacao_final','classi_fin')
r['dtsin'] = pd.to_datetime(coalesce('dt_diagnostico_sintoma','dt_sin_pri'), errors='coerce')
r['dtnot'] = pd.to_datetime(coalesce('dt_notificacao','dt_notific'), errors='coerce')
r['hosp'] = coalesce('st_ocorreu_hospitalizacao','hospitaliz')
r['evol'] = coalesce('tp_evolucao_caso','evolucao')
print(r['__ano_recurso'].value_counts().sort_index())
print(r['dtsin'].dt.year.value_counts().sort_index())
print(pd.crosstab(r['__ano_recurso'], r['cls'].astype(str)))
print(pd.crosstab(r['__ano_recurso'], r['hosp'].astype(str)))
print(r['evol'].astype(str).value_counts().head(10))
for c in ['febre','vomito','alrm_vom','alrm_abdom','grav_pulso','tp_result_ns1','resul_ns1','nu_idade','nu_idade_n','tp_sexo','cs_sexo','diabetes','co_municipio_residencia','id_mn_resi']:
    print(c, r[c].astype(str).value_counts(dropna=False).head(6).to_dict())

# ── cell 3 · run_6nt48k9fwzm0p9zr48ahyhacqj · failed — left out: it did not succeed, so a re-run skips it ──

# ── cell 4 · run_w4d6v4h3vfhe7153xkm87ejg6x · succeeded · bash — left out: not python, it cannot run in this interpreter ──

# ── cell 5 · run_7b7v2s1czqk022cxghgc6w4p4x · succeeded ─────────────────────────────────────────────
import pyarrow.parquet as pq, os, pandas as pd
cache = os.path.join(os.environ['CS_WORKDIR'], '.cache')
pf = pq.ParquetFile(os.path.join(cache,'v8_bench.parquet'))
print(pf.metadata.num_rows); print(pf.schema_arrow.names)
t = pf.read_row_group(0).to_pandas()
print(t.head(3).T)

# ── cell 6 · run_b904ngky0nd4e4qf7b782347fw · succeeded ─────────────────────────────────────────────
cols=['codigo_ibge','municipio','estado','data_iniSE','SE','anio','semana','casos','casos_est','pop','tempmed','tempmin','tempmax','umidmed','precip_total_semana','NDVI_mean','EVI_mean','LST_Day_mean','nino34','soi','Rt','p_inc100k','casprov']
b = pd.read_parquet(os.path.join(cache,'v8_bench.parquet'), columns=cols)
print(b['anio'].value_counts().sort_index().to_dict())
print(b['estado'].value_counts().to_dict())
pe = b[b.estado=='PE']; print(pe.codigo_ibge.nunique(), pe.anio.min(), pe.anio.max())
rec = b[b.codigo_ibge.astype(str).str.startswith('261160')]; print(rec.shape, rec.anio.value_counts().sort_index().to_dict())

# ── cell 7 · run_mr39v8dccbb1hpay55j3vpdarx · succeeded · bash — left out: not python, it cannot run in this interpreter ──

# ── cell 8 · run_7y5cjct0z98f767psc7vptw4x2 · succeeded ─────────────────────────────────────────────
import pyarrow.dataset as ds_, pyarrow.compute as pc
d = ds_.dataset(os.path.join(cache,'v8_full.parquet'))
tab = d.to_table(columns=cols, filter=pc.field('estado')=='PE')
pe = tab.to_pandas(); del tab
print(pe.shape, pe.codigo_ibge.nunique(), pe.anio.min(), pe.anio.max())
rec = pe[pe.codigo_ibge.astype(str).str.startswith('261160')].sort_values('data_iniSE')
print(rec.shape); print(rec.groupby('anio')['casos'].sum().to_dict())
print(rec[cols[7:]].isna().mean().round(2).to_dict())
pe.to_parquet(os.path.join(cache,'v8_PE.parquet'))

# ── cell 9 · run_6808dgvfekmdp2ywtym3g1en3z · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import numpy as np, pandas as pd, os
    cache = os.path.join(os.environ['CS_WORKDIR'], '.cache')
    r = pd.read_parquet(os.path.join(cache,'recife.parquet'))
    def co(*names):
        s = r[names[0]].copy()
        for n in names[1:]:
            m = s.isna() | (s.astype(str).str.strip()=='')
            s[m] = r.loc[m, n]
        return s
    def num(s): return pd.to_numeric(s, errors='coerce')
    P = pd.DataFrame(index=r.index)
    P['cls'] = num(co('tp_classificacao_final','classi_fin'))
    P['dtsin'] = pd.to_datetime(co('dt_diagnostico_sintoma','dt_sin_pri'), errors='coerce')
    P['dtnot'] = pd.to_datetime(co('dt_notificacao','dt_notific'), errors='coerce')
    P['year'] = num(r['__ano_recurso'])
    age = num(co('nu_idade','nu_idade_n'))
    unit = age//1000; val = age%1000
    P['age'] = np.where(unit==4, val, np.where(unit==3, val/12, np.where(unit==2, val/365, np.where(unit==1, 0, np.nan))))
    # fallback from birth date
except Exception:
    __import__("builtins").print("cell 9 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 10 · run_3srzenkycgnjn3ywbarkb2rkvr · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    def co(*names):
        s = r[names[0]].astype(object).copy()
        for n in names[1:]:
            m = (s.isna() | (s.astype(str).str.strip().isin(['','nan','None','<NA>']))).fillna(True).astype(bool).values
            s[m] = r.loc[m, n].astype(object).values
        return s
    exec(open('/dev/stdin').read()) if False else None
    P = pd.DataFrame(index=r.index)
    P['cls'] = num(co('tp_classificacao_final','classi_fin'))
    P['dtsin'] = pd.to_datetime(co('dt_diagnostico_sintoma','dt_sin_pri'), errors='coerce')
    P['dtnot'] = pd.to_datetime(co('dt_notificacao','dt_notific'), errors='coerce')
    P['year'] = num(r['__ano_recurso'])
    age = num(co('nu_idade','nu_idade_n'))
    unit = age//1000; val = age%1000
    P['age'] = np.where(unit==4, val, np.where(unit==3, val/12, np.where(unit==2, val/365, np.where(unit==1, 0, np.nan))))
    dn = pd.to_datetime(co('dt_nascimento','dt_nasc'), errors='coerce')
    fb = (P['dtsin']-dn).dt.days/365.25
    P['age'] = P['age'].where(P['age'].notna(), fb)
    sex = co('tp_sexo','cs_sexo').astype(str)
    P['female'] = (sex=='F').astype(float); P.loc[~sex.isin(['F','M']).values,'female']=np.nan
    g = num(co('tp_gestante','cs_gestant'))
    P['pregnant'] = g.isin([1,2,3,4]).astype(float)
    for k,v in symp.items():
        s = num(co(*v)); P[k] = np.where(s==1,1.0,np.where(s==2,0.0,np.nan))
except Exception:
    __import__("builtins").print("cell 10 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 11 · run_cfkz32gvt7kzgfc8crfttav48b · succeeded ────────────────────────────────────────────
symp = {'fever':('febre',),'myalgia':('mialgia',),'headache':('cefaleia',),'rash':('exantema',),'vomiting':('vomito',),
        'nausea':('nausea',),'backpain':('dor_costas',),'conjunctivitis':('conjutivite','conjuntvit'),'arthritis':('artrite',),
        'arthralgia':('artralgia',),'petechiae':('petequia_n',),'leukopenia':('leucopenia',),'tourniquet':('laco','laco_n'),
        'retroorbital':('dor_retro',),'diabetes':('diabetes',),'haematologic':('hematolog',),'liver':('hepatopat',),
        'renal':('renal',),'hypertension':('hipertensao','hipertensa'),'pepticulcer':('acido_pept',),'autoimmune':('auto_imune',)}
for k,v in symp.items():
    s = num(co(*v)); P[k] = np.where(s==1,1.0,np.where(s==2,0.0,np.nan))
P['delay'] = (P['dtnot']-P['dtsin']).dt.days
P['hosp']=num(co('st_ocorreu_hospitalizacao','hospitaliz')); P['evol']=num(co('tp_evolucao_caso','evolucao'))
P = P[P['cls'].isin([5,10,11,12])].copy()
P = P[P['dtsin'].dt.year.between(2016,2025) & (P['delay'].between(0,60))]
P['y'] = np.where(P['cls']==5, 0, np.where((P['hosp']==1)|P['cls'].isin([11,12])|P['evol'].isin([2,4]), 2, 1))
print(P.shape)
print(pd.crosstab(P['year'], P['y'], normalize='index').round(3))
print(pd.crosstab(P['year'], P['y']))
print(P[list(symp)].isna().mean().round(3).to_dict())
print(P['age'].describe().round(1).to_dict())
print(pd.crosstab(P['cls'], P['hosp']))

# ── cell 12 · run_kg9mbnytcqa8c0pzbqg8rrrqne · succeeded ────────────────────────────────────────────
import lightgbm as lgb, time, warnings
warnings.filterwarnings('ignore')
P.loc[P['age']>110,'age']=np.nan
P.to_parquet(os.path.join(cache,'cohort.parquet'))
pe = pd.read_parquet(os.path.join(cache,'v8_PE.parquet'))
pe['date']=pd.to_datetime(pe['data_iniSE']); pe=pe.sort_values(['codigo_ibge','date'])
pe['ly']=np.log1p(pe['casos'].clip(lower=0))
clim=['tempmed','tempmin','umidmed','precip_total_semana','NDVI_mean','LST_Day_mean','nino34','soi']
g=pe.groupby('codigo_ibge')
for c in clim: pe[c]=g[c].transform(lambda s: s.interpolate(limit_direction='both'))
def make_feats(df,h):
    g=df.groupby('codigo_ibge'); F=pd.DataFrame(index=df.index)
    for k in range(4): F[f'ly_l{k}']=g['ly'].shift(h+k)
    F['ly_m8']=g['ly'].shift(h).rolling(8).mean().values
    F['ly_s52']=g['ly'].shift(52); F['ly_s52b']=g['ly'].shift(51)
    F['d1']=F['ly_l0']-F['ly_l1']
    for c in clim:
        for k in (0,2,4): F[f'{c}_l{k}']=g[c].shift(h+k)
    F['rt']=g['Rt'].shift(h)
    w=df['date'].dt.isocalendar().week.astype(float)
    F['ws']=np.sin(2*np.pi*w/52.18); F['wc']=np.cos(2*np.pi*w/52.18)
    F['lpop']=np.log(df['pop'])
    return F
QS=[0.025,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.975]
feats={h:make_feats(pe,h) for h in (1,2)}
print(feats[1].shape)

# ── cell 13 · run_fjjekv5qm87h2traxchgaas28d · succeeded ────────────────────────────────────────────
pe['yr']=pe['date'].dt.year
def fit_q(X,y,q,seed=0):
    m=lgb.LGBMRegressor(objective='quantile',alpha=q,n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=50,
                        subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=seed,verbose=-1,n_jobs=2)
    m.fit(X,y); return m
t0=time.time()
F=feats[1]; ok=F.notna().all(1)
tr=ok&(pe.yr<2016); m=fit_q(F[tr],pe.ly[tr],0.5)
print('one model', round(time.time()-t0,1),'s, ntrain',tr.sum())

# ── cell 14 · run_gzhar5k209gsnnv3rtw39vb44c · succeeded ────────────────────────────────────────────
import statsmodels.api as sm
out=[]
t0=time.time()
for h in (1,2):
    F=feats[h]; ok=F.notna().all(1)
    for Y in range(2016,2026):
        tr=ok&(pe.yr<Y); te=ok&(pe.yr==Y)
        if te.sum()==0: continue
        res=pd.DataFrame({'codigo_ibge':pe.codigo_ibge[te],'date':pe.date[te],'ly':pe.ly[te],'casos':pe.casos[te],'pop':pe['pop'][te],'h':h})
        for q in QS:
            res[f'q{q}']=fit_q(F[tr],pe.ly[tr],q).predict(F[te])
        # persistence with empirical residual quantiles (from training years)
        resid=(pe.ly[tr]-F.loc[tr,'ly_l0']).values
        for q in QS: res[f'pers_q{q}']=F.loc[te,'ly_l0'].values+np.quantile(resid,q)
        # seasonal climatology: same week previous years mean log, residual quantiles
        sres=(pe.ly[tr]-F.loc[tr,['ly_s52','ly_s52b']].mean(1)).values
        for q in QS: res[f'seas_q{q}']=F.loc[te,['ly_s52','ly_s52b']].mean(1).values+np.quantile(sres,q)
        # NB-GLM on lags + climate (counts), quantiles from NB predictive
        Xg=sm.add_constant(F[['ly_l0','ly_l1','ly_m8','ly_s52','ws','wc','lpop','tempmed_l2','precip_total_semana_l2','umidmed_l2']])
        sub=tr[tr].index[::3]
        nb=sm.GLM(pe.casos.loc[sub].clip(lower=0).round(),Xg.loc[sub],family=sm.families.NegativeBinomial(alpha=0.5)).fit()
        mu=nb.predict(Xg[te]).values
        from scipy.stats import nbinom
        a=0.5; n_=1/a; p_=n_/(n_+mu)
        for q in QS: res[f'nb_q{q}']=np.log1p(nbinom.ppf(q,n_,p_))
        out.append(res)
    print('h',h,'done',round(time.time()-t0))
FC=pd.concat(out); FC.to_parquet(os.path.join(cache,'forecasts.parquet')); print(FC.shape)

# ── cell 15 · run_3r3822r4vq6v0ajwg4byvg9f9w · cancelled — left out: it did not succeed, so a re-run skips it ──

# ── cell 16 · run_pbs0j4zejw9y28zykx19pxkwg7 · succeeded ────────────────────────────────────────────
import os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(8,7,7))
os.makedirs('figs',exist_ok=True)
# Shows: PREVAIL architecture schematic: population-level forecast branch (top) feeding a Dirichlet prior into patient-level MAP-EM, then conformal risk control and guideline engine (bottom).
# Methods:
# 1. Schematic only; no data plotted.
# 2. Boxes are the framework modules described in Section III; solid arrows carry data forward in time order.
# 3. The dashed arrow is the delayed feedback of closed-case labels used to refit the forecast-to-prior map.
fig,ax=plt.subplots(figsize=(7.2,3.35)); ax.set_xlim(0,100); ax.set_ylim(0,48); ax.axis('off')
def box(x,y,w,h,title,sub,fc='white',lw=0.9,bold=True):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=1.2',fc=fc,ec='black',lw=lw))
    ax.text(x+w/2,y+h-2.3,title,ha='center',va='top',fontsize=7,fontweight='bold' if bold else 'normal')
    ax.text(x+w/2,y+h/2-2.0,sub,ha='center',va='center',fontsize=6.4,linespacing=1.25)
    return (x,y,w,h)
def arrow(p,q,ls='-',rad=0.0,lw=0.9):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,lw=lw,ls=ls,color='black',connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0))
# band labels
ax.text(0.3,46.6,'Population level (municipality–week)',fontsize=7,style='italic',ha='left',va='center')
ax.text(0.3,21.6,'Patient level (first contact, week t)',fontsize=7,style='italic',ha='left',va='center')
ax.plot([0,100],[23.8,23.8],color='#9a9a9a',lw=0.6,ls=(0,(2,2)))
G='#ececec'
b1=box(0.5,28,17.5,15,'Surveillance inputs','weekly cases, climate,\nNDVI/LST, ENSO,\npopulation')
b2=box(22.5,28,20,15,'Quantile forecaster','LightGBM, τ ∈ {0.025,…,0.975}\nhorizon h = 1, 2 weeks\nincidence fan Q(τ)',fc=G)
b3=box(47.5,28,21,15,'Forecast-to-prior map','multinomial logit g(λ̂, w)\nprior mean π̃(k)\nconcentration κ from spread',fc=G)
b4=box(73.5,28,26,15,'Delayed label stream','closed notifications\n(final classification,\nhospitalisation, outcome)')
c1=box(0.5,3,13.5,15.5,'First-contact\nfeatures x','symptoms, tourniquet,\ncomorbidities, age,\nsex, onset delay')
c2=box(17.0,3,14,15.5,'Source classifier','LightGBM, K = 3\n+ bias-corrected\ntemperature scaling',fc=G)
c3=box(34.0,3,15,15.5,'Anchored\nMAP-EM','Dirichlet(κπ̃ + 1)\nprior on week mix,\nunlabelled batch',fc=G)
c4=box(52.0,3,14,15.5,'Conformal risk\ncontrol','threshold λ̂ with\nmiss rate ≤ α for\nhospital-level care',fc=G)
c5=box(69.0,3,14,15.5,'Guideline engine','WHO/PAHO groups\nfinal = max(rule,\nmodel); safety filter',fc=G)
c6=box(86.0,3,13.5,15.5,'Triage output','Group A home\nclinician review\nGroup B/C referral\n+ certified advice')
mid=lambda b:(b[0]+b[2]/2,b[1]+b[3]/2)
# forward arrows top
arrow((b1[0]+b1[2]+0.4,35.5),(b2[0]-0.4,35.5)); arrow((b2[0]+b2[2]+0.4,35.5),(b3[0]-0.4,35.5))
# bottom chain
for a,b in [(c1,c2),(c2,c3),(c3,c4),(c4,c5),(c5,c6)]:
    arrow((a[0]+a[2]+0.4,10.75),(b[0]-0.4,10.75))
# prior injection: b3 bottom -> c3 top
arrow((b3[0]+6,28-0.4),(c3[0]+c3[2]/2+2,18.5+0.4))
ax.text(b3[0]+5.0,23.0,'π̃, κ',fontsize=6.6,ha='right',va='center',bbox=dict(fc='white',ec='none',pad=0.6))
# corrected posterior feeds CRC already via chain; CRC also uses calibration set: from c2 label? skip
# dashed feedback: delayed labels -> prior map refit
arrow((b4[0]-0.4,35.5),(b3[0]+b3[2]+0.4,35.5),ls=(0,(3,2)))
ax.text((b3[0]+b3[2]+b4[0])/2,37.6,'refit',fontsize=6.4,ha='center',va='bottom')
# dashed feedback: delayed labels -> calibration pool for CRC
arrow((b4[0]+8,28-0.4),(c4[0]+c4[2]/2+3,18.5+0.4),ls=(0,(3,2)),rad=0.0)
ax.text(b4[0]+7.2,22.0,'calibration\nlabels',fontsize=6.4,ha='right',va='center',bbox=dict(fc='white',ec='none',pad=0.6))
fig.savefig('figs/fig1_architecture.png',dpi=400)
r=check_figure(fig,'figs/fig1_architecture.png',final_width_in=7.2,min_pt=6)
plt.close(fig)

# ── cell 17 · run_c1pe31v6khch8yzx8gcannnx4g · succeeded ────────────────────────────────────────────
import os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(8,7,7))
# Shows: PREVAIL architecture schematic: population-level forecast branch (top) feeding a Dirichlet prior into patient-level MAP-EM, then conformal risk control and guideline engine (bottom).
# Changed: wider boxes, shorter labels, label clear of the dashed arrow.
# Methods:
# 1. Schematic only; no data plotted.
# 2. Boxes are the framework modules described in Section III; solid arrows carry data forward in time order.
# 3. Dashed arrows are delayed feedback of closed-case labels: refit of the forecast-to-prior map and the calibration pool of the conformal step.
fig=plt.figure(figsize=(7.2,3.5)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-0.5,100.5); ax.set_ylim(-0.5,49); ax.axis('off')
G='#e9e9e9'
def box(x,y,w,h,title,sub,fc='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=1.0',fc=fc,ec='black',lw=0.9))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=7,fontweight='bold',linespacing=1.1)
    ax.text(x+w/2,y+2.0,sub,ha='center',va='bottom',fontsize=6.5,linespacing=1.25)
    return (x,y,w,h)
def arrow(p,q,ls='-'):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,lw=0.9,ls=ls,color='black',shrinkA=0,shrinkB=0))
ax.text(0,47.6,'Population level (municipality–week)',fontsize=7,style='italic',ha='left',va='center')
ax.text(0,22.4,'Patient level (first contact in week t)',fontsize=7,style='italic',ha='left',va='center')
ax.plot([0,100],[24.6,24.6],color='#8a8a8a',lw=0.6,ls=(0,(2,2)))
W=15.2; gap=(100-6*W)/5
xs=[i*(W+gap) for i in range(6)]
b1=box(0,29,21,15,'Surveillance\ninputs','cases, climate,\nNDVI, LST, ENSO')
b2=box(26,29,21,15,'Quantile\nforecaster','LightGBM, 9 quantiles\nhorizon h = 1, 2 weeks',fc=G)
b3=box(52,29,21,15,'Forecast-to-\nprior map','multinomial logit:\nprior π̃, strength κ',fc=G)
b4=box(79,29,21,15,'Delayed label\nstream','closed notifications:\nclass, hospitalisation')
c=[box(xs[0],2,W,17,'First-contact\nfeatures','symptoms, signs,\ncomorbidities,\nage, onset delay'),
   box(xs[1],2,W,17,'Source\nclassifier','LightGBM, K = 3\nwith bias-corrected\ntemperature scaling',fc=G),
   box(xs[2],2,W,17,'Anchored\nMAP-EM','Dirichlet prior\nκπ̃ + 1 on the\nweekly class mix',fc=G),
   box(xs[3],2,W,17,'Conformal\nrisk control','threshold λ̂ with\nmiss rate of\nhospital care ≤ α',fc=G),
   box(xs[4],2,W,17,'Guideline\nengine','WHO/PAHO groups,\nmax(rule, model),\nsafety filter',fc=G),
   box(xs[5],2,W,17,'Triage\noutput','Group A home,\nclinical review,\nGroup B/C referral')]
yt=36.5
arrow((21.4,yt),(25.6,yt)); arrow((47.4,yt),(51.6,yt))
arrow((78.6,yt),(73.4,yt),ls=(0,(3,2))); ax.text(76,yt+1.0,'refit',fontsize=6.5,ha='center',va='bottom')
for a,b in zip(c[:-1],c[1:]):
    arrow((a[0]+a[2]+0.3,10.5),(b[0]-0.3,10.5))
# prior injection b3 -> MAP-EM
p_from=(58,28.6); p_to=(c[2][0]+c[2][2]*0.6,19.4)
arrow(p_from,p_to); ax.text(53.5,23.6,'π̃, κ',fontsize=6.6,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=0.5))
# labels -> CRC calibration pool
q_from=(85,28.6); q_to=(c[3][0]+c[3][2]*0.7,19.4)
arrow(q_from,q_to,ls=(0,(3,2))); ax.text(83.5,22.4,'calibration labels',fontsize=6.5,ha='left',va='center',bbox=dict(fc='white',ec='none',pad=0.5))
fig.savefig('figs/fig1_architecture.png',dpi=400)
r=check_figure(fig,'figs/fig1_architecture.png',final_width_in=7.2,min_pt=6)
plt.close(fig)

# ── cell 18 · run_8n5w3p2bchgt9gdc3tsgjprnen · succeeded · bash — left out: not python, it cannot run in this interpreter ──

# ── cell 19 · run_b9wn0kteedz5dwadm5tsja47nr · succeeded ────────────────────────────────────────────
import os, numpy as np, pandas as pd, lightgbm as lgb, warnings, time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
warnings.filterwarnings('ignore')
cache=os.path.join(os.environ['CS_WORKDIR'],'.cache')
P=pd.read_parquet(os.path.join(cache,'cohort.parquet'))
SYM=['fever','myalgia','headache','rash','vomiting','nausea','backpain','conjunctivitis','arthritis','arthralgia','petechiae','leukopenia','tourniquet','retroorbital','diabetes','haematologic','liver','renal','hypertension','pepticulcer','autoimmune']
FEAT=['age','female','pregnant']+SYM+['delay']
P['wk']=P['dtnot'].dt.to_period('W-SAT').dt.start_time
P['split']=np.where(P.year<=2019,'src',np.where(P.year<=2021,'cal','test'))
src=P[P.split=='src']
tr_idx,va_idx=train_test_split(src.index,test_size=0.2,random_state=0,stratify=src.y)
P.loc[va_idx,'split']='srcval'
X=P[FEAT].astype(float); y=P['y'].values
def lgbm(seed): return lgb.LGBMClassifier(objective='multiclass',n_estimators=400,learning_rate=0.03,num_leaves=31,min_child_samples=40,
                                          subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,random_state=seed,verbose=-1,n_jobs=2)
trm=P.index.isin(tr_idx)
probs={}; t0=time.time(); fit_times={}
for seed in range(5):
    t1=time.time(); m=lgbm(seed).fit(X[trm],y[trm]); fit_times[('lgbm',seed)]=time.time()-t1; probs[('lgbm',seed)]=m.predict_proba(X)
    if seed==0: lgb_model0=m
t1=time.time()
lr=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=3000,C=1.0)).fit(X[trm],y[trm])
fit_times[('logreg',0)]=time.time()-t1; probs[('logreg',0)]=lr.predict_proba(X)
imp=SimpleImputer(strategy='median').fit(X[trm]); t1=time.time()
rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=20,n_jobs=2,random_state=0).fit(imp.transform(X[trm]),y[trm])
fit_times[('rf',0)]=time.time()-t1; probs[('rf',0)]=rf.predict_proba(imp.transform(X))
print('fit time total',round(time.time()-t0,1), {str(k):round(v,1) for k,v in fit_times.items()})
np.save(os.path.join(cache,'probs.npy'),{str(k):v for k,v in probs.items()},allow_pickle=True)
P.to_parquet(os.path.join(cache,'cohort2.parquet'))
for k,v in probs.items():
    for sp in ['srcval','cal','test']:
        m_=(P.split==sp).values
        print(k,sp,'macroAUC',round(roc_auc_score(y[m_],v[m_],multi_class='ovr',average='macro'),3),'NLL',round(log_loss(y[m_],v[m_],labels=[0,1,2]),3))

# ── cell 20 · run_6cxtze9f6syzeqccgr1ewgwy1t · succeeded ────────────────────────────────────────────
CODE_DIR='/home/claude/code'
exec(open(f'{CODE_DIR}/prevail_core.py').read())
exec(open(f'{CODE_DIR}/prevail_forecast_eval.py').read())
src_txt=open(f'{CODE_DIR}/prevail_experiments.py').read().split("exec(open(")[0]+open(f'{CODE_DIR}/prevail_experiments.py').read().split("read())",1)[1]
exec(src_txt)
FC=pd.read_parquet(os.path.join(cache,'forecasts.parquet'))
FC['yr']=pd.to_datetime(FC['date']).dt.year
rows=[]
for h in (1,2):
    for scope,msk0 in [('Pernambuco (185 municipalities)',FC.h==h),('Recife',(FC.h==h)&(FC.codigo_ibge.astype(str).str[:6]=='261160'))]:
        msk=msk0&FC.yr.between(2022,2025)
        for name,pref in [('Quantile LightGBM',''),('NB-GLM','nb_'),('Persistence','pers_'),('Seasonal climatology','seas_')]:
            r,_=evaluate(FC,pref,msk); rows.append(dict(h=h,scope=scope,method=name,**r))
FE=pd.DataFrame(rows); FE.to_csv('tables_forecast_eval.csv',index=False)
pd.set_option('display.width',200); print(FE.round(3))

# ── cell 21 · run_0kvjk5h59nfrjxgvbbc3qjscv7 · succeeded ────────────────────────────────────────────
print(FE.to_string())

# ── cell 22 · run_s6ham4pm08q8dhnxw2z9qf393e · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    P=pd.read_parquet(os.path.join(cache,'cohort2.parquet'))
    probs=np.load(os.path.join(cache,'probs.npy'),allow_pickle=True).item()
    y=P.y.values
    fr={h:recife_forecast(FC,h) for h in (1,2)}
    print('weeks with forecast',len(fr[1]), 'patients w/o forecast week', (~P.wk.isin(fr[1].index)).sum())
    trn=(P.split=='src').values; val=(P.split=='srcval').values; cal=(P.split=='cal').values; tst=(P.split=='test').values
    def setup(seed_key, h=1, kappa0=None, quiet=False):
        p_raw=probs[seed_key]
        T_,b_=bcts_fit(np.log(np.clip(p_raw[val],1e-12,1)),y[val],K)
        p_cal=bcts_apply(p_raw,T_,b_)
        pi_s=p_cal[val].mean(0); pi_s_raw=p_raw[val].mean(0)
        f=fr[h]
        pm=fit_prior_map(P,f,trn); pm_seas=fit_prior_map(P,f,trn,seasonal_only=True)
        allw=P.wk.unique()
        prior_fc=pd.DataFrame(prior_from_map(pm,allw,f),index=allw)
        prior_seas=pd.DataFrame(prior_from_map(pm_seas,allw,f,seasonal_only=True),index=allw)
        s=f.reindex(allw)['s']; sbar=f.loc[f.index.year<=2019,'s'].median()
        lagp=pd.DataFrame(lagged_prior(P,allw,8,8,fallback=pi_s),index=allw)
        return dict(p_raw=p_raw,p_cal=p_cal,pi_s=pi_s,pi_s_raw=pi_s_raw,prior_fc=prior_fc,prior_seas=prior_seas,s=s,sbar=sbar,lagp=lagp,T=T_,b=b_)
    S=setup(('lgbm',0))
except Exception:
    __import__("builtins").print("cell 22 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 23 · run_0rpaj0p1zcqqyqb297nmbx3dz1 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    probs={eval(k):v for k,v in probs.items()} if isinstance(next(iter(probs)),str) else probs
    keep=P.wk.isin(fr[1].index).values & P.wk.isin(fr[2].index).values
    P=P[keep].reset_index(drop=True); probs={k:v[keep] for k,v in probs.items()}; y=P.y.values
    trn=(P.split=='src').values; val=(P.split=='srcval').values; cal=(P.split=='cal').values; tst=(P.split=='test').values
    S=setup(('lgbm',0))
except Exception:
    __import__("builtins").print("cell 23 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 24 · run_kerarj44bxdpxq5v3b5xxmbhvf · succeeded ────────────────────────────────────────────
f=fr[1]; d=f.index[f.index.duplicated()]; print(len(d), d[:5]); print(f.loc[d[:2]] if len(d) else '')
r_=pe[pe.codigo_ibge.astype(str).str.startswith('261160')]; print(r_.date.duplicated().sum(), r_[r_.date.duplicated(keep=False)][['date','SE','casos']].head())

# ── cell 25 · run_dcw46rrmd7jj47t14rx5pgxgrn · succeeded ────────────────────────────────────────────
pe=pe.drop_duplicates(['codigo_ibge','date'],keep='first').sort_values(['codigo_ibge','date']).reset_index(drop=True)
pe['yr']=pe['date'].dt.year
feats={h:make_feats(pe,h) for h in (1,2)}
out=[]; t0=time.time(); from scipy.stats import nbinom
for h in (1,2):
    F=feats[h]; ok=F.notna().all(1)
    for Y in range(2016,2026):
        tr=ok&(pe.yr<Y); te=ok&(pe.yr==Y)
        res=pd.DataFrame({'codigo_ibge':pe.codigo_ibge[te],'date':pe.date[te],'ly':pe.ly[te],'casos':pe.casos[te],'pop':pe['pop'][te],'h':h})
        for q in QS: res[f'q{q}']=fit_q(F[tr],pe.ly[tr],q).predict(F[te])
        resid=(pe.ly[tr]-F.loc[tr,'ly_l0']).values
        for q in QS: res[f'pers_q{q}']=F.loc[te,'ly_l0'].values+np.quantile(resid,q)
        sres=(pe.ly[tr]-F.loc[tr,['ly_s52','ly_s52b']].mean(1)).values
        for q in QS: res[f'seas_q{q}']=F.loc[te,['ly_s52','ly_s52b']].mean(1).values+np.quantile(sres,q)
        Xg=sm.add_constant(F[['ly_l0','ly_l1','ly_m8','ly_s52','ws','wc','lpop','tempmed_l2','precip_total_semana_l2','umidmed_l2']])
        sub=tr[tr].index[::3]
        nb=sm.GLM(pe.casos.loc[sub].clip(lower=0).round(),Xg.loc[sub],family=sm.families.NegativeBinomial(alpha=0.5)).fit()
        mu=nb.predict(Xg[te]).values; n_=2.0; p_=n_/(n_+mu)
        for q in QS: res[f'nb_q{q}']=np.log1p(nbinom.ppf(q,n_,p_))
        out.append(res)
    print('h',h,'done',round(time.time()-t0))
FC=pd.concat(out); FC.to_parquet(os.path.join(cache,'forecasts.parquet')); print(FC.shape)
pe.to_parquet(os.path.join(cache,'v8_PE_dedup.parquet'))

# ── cell 26 · run_yaydyyg37xzfs0s5tm96ce33sm · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    FC['yr']=pd.to_datetime(FC['date']).dt.year
    rows=[]; wis_store={}
    for h in (1,2):
        for scope,msk0 in [('Pernambuco',FC.h==h),('Recife',(FC.h==h)&(FC.codigo_ibge.astype(str).str[:6]=='261160'))]:
            msk=msk0&FC.yr.between(2022,2025)
            for name,pref in [('Quantile LightGBM',''),('NB-GLM','nb_'),('Persistence','pers_'),('Seasonal climatology','seas_')]:
                r,w=evaluate(FC,pref,msk); rows.append(dict(h=h,scope=scope,method=name,**r)); wis_store[(h,scope,name)]=(FC[msk][['codigo_ibge','date']].assign(wis=w))
    FE=pd.DataFrame(rows); FE.to_csv('tables_forecast_eval.csv',index=False); print(FE.round(3).to_string())
    # reload patients and forecasts for Recife
    P=pd.read_parquet(os.path.join(cache,'cohort2.parquet'))
    probs=np.load(os.path.join(cache,'probs.npy'),allow_pickle=True).item(); probs={eval(k):v for k,v in probs.items()}
    fr={h:recife_forecast(FC,h) for h in (1,2)}
    print('dup weeks',fr[1].index.duplicated().sum())
    keep=P.wk.isin(fr[1].index).values & P.wk.isin(fr[2].index).values
    print('dropped patients (no forecast week)',(~keep).sum())
    P=P[keep].reset_index(drop=True); probs={k:v[keep] for k,v in probs.items()}; y=P.y.values
    trn=(P.split=='src').values; val=(P.split=='srcval').values; cal=(P.split=='cal').values; tst=(P.split=='test').values
    S=setup(('lgbm',0))
    print('T',round(S['T'],3),'b',S['b'].round(3),'pi_s',S['pi_s'].round(3),'sbar',round(S['sbar'],3))
    nw=P.groupby('wk').size()
    grid=[2,5,10,20,40,80,160,320,640]; sel=[]
    for k0 in grid:
        res,pri,tp=run_methods(P,S['p_cal'],S['pi_s'],S['prior_fc'],kappa_series(S,k0),S['prior_seas'],S['p_cal'][val],y[val],cal,lagp=S['lagp'],kappa_fixed=k0/2)
        sel.append((k0,prior_l1(pri['PREVAIL'],tp,nw),nll(res['PREVAIL'],y[cal]),prior_l1(pri['MLLS-EM'],tp,nw),prior_l1(pri['Forecast plug-in'],tp,nw)))
except Exception:
    __import__("builtins").print("cell 26 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 27 · run_hxze46472wyj54fs2qtq74gsvg · succeeded ────────────────────────────────────────────
def kappa_series(S,k0): return k0/(1+(S['s']/S['sbar'])**2)
nw=P.groupby('wk').size()
grid=[2,5,10,20,40,80,160,320,640]; sel=[]
for k0 in grid:
    res,pri,tp=run_methods(P,S['p_cal'],S['pi_s'],S['prior_fc'],kappa_series(S,k0),S['prior_seas'],S['p_cal'][val],y[val],cal,lagp=S['lagp'],kappa_fixed=k0/2)
    sel.append((k0,prior_l1(pri['PREVAIL'],tp,nw),nll(res['PREVAIL'],y[cal]),prior_l1(pri['MLLS-EM'],tp,nw),prior_l1(pri['Forecast plug-in'],tp,nw)))
SEL=pd.DataFrame(sel,columns=['k0','PREVAIL_L1','PREVAIL_NLL','EM_L1','plug_L1']); SEL.to_csv('kappa_selection.csv',index=False); print(SEL.round(4).to_string())

# ── cell 28 · run_mxwzssscjqq7320a31h7ztsf1y · succeeded ────────────────────────────────────────────
r = pd.read_parquet(os.path.join(cache,'recife.parquet'))
sch = r.groupby('__ano_recurso').apply(lambda d: pd.Series({'new_names':d['tp_classificacao_final'].notna().mean(),'old_names':d['classi_fin'].notna().mean()}))
print(sch.round(2))
print(P.groupby('year')[['fever','vomiting','tourniquet','leukopenia','petechiae','diabetes']].apply(lambda d: d.isna().mean()).round(2))
print(P.groupby('year')[['fever','vomiting','tourniquet','leukopenia','petechiae','headache','myalgia']].mean().round(2))
print(P.groupby(['year','y'])[['fever','vomiting','tourniquet','leukopenia']].mean().round(2).unstack())
# EM estimate vs truth per calibration year
res,pri,tp=run_methods(P,S['p_cal'],S['pi_s'],S['prior_fc'],kappa_series(S,640),S['prior_seas'],S['p_cal'][val],y[val],cal,lagp=S['lagp'],kappa_fixed=320)
cy=P[cal]
for yr in (2020,2021):
    m=(cy.year==yr).values
    print(yr,'true',np.bincount(cy.y[m],minlength=3)/m.sum(),'EM-all',map_em(S['p_cal'][cal][m],S['pi_s']).round(3),'mean p',S['p_cal'][cal][m].mean(0).round(3))

# ── cell 29 · run_q7jnrpzetft8hnwjgqfk4278bq · succeeded ────────────────────────────────────────────
exec(open('/home/claude/code/prevail_run_all.py').read())
for k0 in (80,640,5000):
    for nm,msk in [('cal',cal),('test',tst)]:
        res,pri,tp=run_methods(P,S['p_cal'],S['pi_s'],S['prior_fc'],kappa_series(S,k0),S['prior_seas'],S['p_cal'][val],y[val],msk,lagp=S['lagp'],kappa_fixed=k0/2,p_raw=S['p_raw'],pi_s_raw=S['pi_s_raw'])
        line={m:round(prior_l1(pri[m],tp,nw),3) for m in res if pri[m]}
        nl={m:round(nll(res[m],y[msk]),3) for m in res if pri[m]}
        print(k0,nm,'L1',line); print(k0,nm,'NLL',nl)

# ── cell 30 · run_k3rq7b1rap3j0ce90w90mpkeky · succeeded ────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
LAG=8; WIN=8
allw=np.array(sorted(P.wk.unique()))
lagp=S['lagp']  # lagged closed-case prior per week (fallback source)
f=fr[1].copy()
obs_inc=f['obs_inc']
def lag_window_inc(w):
    lo=w-pd.Timedelta(weeks=LAG+WIN-1); hi=w-pd.Timedelta(weeks=LAG)
    s=obs_inc[(obs_inc.index>=lo)&(obs_inc.index<=hi)]
    return s.mean() if len(s) else np.nan
WK=pd.DataFrame(index=allw)
WK['lp0'],WK['lp1'],WK['lp2']=lagp.loc[allw,0].values,lagp.loc[allw,1].values,lagp.loc[allw,2].values
WK['finc']=f.reindex(allw)['inc'].values
WK['linc']=[lag_window_inc(w) for w in allw]
# observed incidence in the most recent complete week before forecast origin (available in real time)
WK['rinc']=[obs_inc[obs_inc.index<=w-pd.Timedelta(weeks=1)].iloc[-1] if (obs_inc.index<=w-pd.Timedelta(weeks=1)).any() else np.nan for w in allw]
wkn=pd.DatetimeIndex(allw).isocalendar().week.values.astype(float)
WK['ws']=np.sin(2*np.pi*wkn/52.18); WK['wc']=np.cos(2*np.pi*wkn/52.18)
def gfeat(df,use_fc=True,use_lag=True):
    cols=[]
    if use_lag: cols+= [np.log(df.lp1/df.lp0), np.log(df.lp2/df.lp0)]
    if use_fc: cols+= [np.log1p(df.finc), np.log1p(df.finc)-np.log1p(df.linc)]
    cols+= [df.ws, df.wc]
    return np.column_stack(cols)
def fit_map(use_fc=True,use_lag=True):
    d=P[trn].join(WK,on='wk')
    ok=np.isfinite(gfeat(d,use_fc,use_lag)).all(1)
    return LogisticRegression(max_iter=3000,C=1.0).fit(gfeat(d,use_fc,use_lag)[ok],d.y[ok])
maps={'lag+fc':fit_map(True,True),'fc only':fit_map(True,False),'lag only':fit_map(False,True)}
def prior_df(name):
    use_fc=name!='lag only'; use_lag=name!='fc only'
    X=gfeat(WK,use_fc,use_lag); X=np.nan_to_num(X)
    return pd.DataFrame(maps[name].predict_proba(X),index=allw)
for name in maps:
    pdf=prior_df(name)
    for nm,msk in [('cal',cal),('test',tst)]:
        T=P[msk]; tp=T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0)
        e=np.average([np.abs(pdf.loc[w].values-tp.loc[w].values).sum() for w in tp.index],weights=T.groupby('wk').size().loc[tp.index])
        el=np.average([np.abs(lagp.loc[w].values-tp.loc[w].values).sum() for w in tp.index],weights=T.groupby('wk').size().loc[tp.index])
        print(name,nm,'L1 map',round(e,3),'| lagged',round(el,3))

# ── cell 31 · run_h5qh15vthkzsgf208vfe4399xb · succeeded ────────────────────────────────────────────
def gfeat2(df,spec):
    cols=[np.log(df.lp1/df.lp0), np.log(df.lp2/df.lp0)] if 'lag' in spec else []
    if 'level' in spec: cols.append(np.log1p(df.finc))
    if 'growth' in spec: cols.append(np.log1p(df.finc)-np.log1p(df.rinc))
    if 'sincelag' in spec: cols.append(np.log1p(df.finc)-np.log1p(df.linc))
    if 'season' in spec: cols+=[df.ws,df.wc]
    return np.column_stack(cols)
specs={'lag+season':('lag','season'),'lag+growth+season':('lag','growth','season'),'lag+sincelag+season':('lag','sincelag','season'),
       'lag+level+sincelag+season':('lag','level','sincelag','season'),'lag only':('lag',),'lag+growth':('lag','growth')}
d=P[trn].join(WK,on='wk')
out=[]
for nm,sp in specs.items():
    X=gfeat2(d,sp); ok=np.isfinite(X).all(1)
    m=LogisticRegression(max_iter=3000).fit(X[ok],d.y[ok])
    pdf=pd.DataFrame(m.predict_proba(np.nan_to_num(gfeat2(WK,sp))),index=allw)
    row={'spec':nm}
    for lab,msk in [('cal',cal)]+[(str(yr),tst&(P.year==yr).values) for yr in (2022,2024,2025)]+[('test',tst)]:
        T=P[msk]; tp=T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0)
        ww=T.groupby('wk').size().loc[tp.index]
        row[lab]=np.average([np.abs(pdf.loc[w].values-tp.loc[w].values).sum() for w in tp.index],weights=ww)
    out.append(row)
for lab0,pdf in [('raw lagged',lagp),('source',pd.DataFrame(np.tile(S['pi_s'],(len(allw),1)),index=allw)),('forecast map (old)',S['prior_fc'])]:
    row={'spec':lab0}
    for lab,msk in [('cal',cal)]+[(str(yr),tst&(P.year==yr).values) for yr in (2022,2024,2025)]+[('test',tst)]:
        T=P[msk]; tp=T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0)
        ww=T.groupby('wk').size().loc[tp.index]
        row[lab]=np.average([np.abs(pdf.loc[w].values-tp.loc[w].values).sum() for w in tp.index],weights=ww)
    out.append(row)
print(pd.DataFrame(out).round(3).to_string())

# ── cell 32 · run_e7b8b7pjcgejnpr4t7n42csy5v · succeeded ────────────────────────────────────────────
def map_prior(spec, src_mask=None):
    src_mask = trn if src_mask is None else src_mask
    d=P[src_mask].join(WK,on='wk'); X=gfeat2(d,spec); ok=np.isfinite(X).all(1)
    m=LogisticRegression(max_iter=3000).fit(X[ok],d.y[ok])
    return pd.DataFrame(m.predict_proba(np.nan_to_num(gfeat2(WK,spec))),index=allw)
PRI={'anchored':map_prior(('lag','growth')),'lag_only':map_prior(('lag',)),'level':map_prior(('lag','level','sincelag','season')),
     'fc_level_only':S['prior_fc'],'seasonal':S['prior_seas']}
grid=[2,5,10,20,40,80,160,320,640,1280,2560]; sel=[]
for k0 in grid:
    res,pri,tp=run_methods(P,S['p_cal'],S['pi_s'],PRI['anchored'],kappa_series(S,k0),S['prior_seas'],S['p_cal'][val],y[val],cal,lagp=S['lagp'],kappa_fixed=k0/2)
    sel.append((k0,prior_l1(pri['PREVAIL'],tp,nw),nll(res['PREVAIL'],y[cal])))
res,pri,tp=run_methods(P,S['p_cal'],S['pi_s'],PRI['anchored'],kappa_series(S,640),S['prior_seas'],S['p_cal'][val],y[val],cal,lagp=S['lagp'],kappa_fixed=320)
print('plug-in anchored cal L1',round(prior_l1(pri['Forecast plug-in'],tp,nw),4),'NLL',round(nll(res['Forecast plug-in'],y[cal]),4))
SEL=pd.DataFrame(sel,columns=['k0','L1','NLL']); print(SEL.round(4).to_string()); SEL.to_csv('kappa_selection.csv',index=False)

# ── cell 33 · run_3gycdrpbmk16h0vgwk9b421721 · succeeded ────────────────────────────────────────────
import lightgbm as lgb
SYMc=['fever','myalgia','headache','rash','vomiting','nausea','backpain','conjunctivitis','arthritis','arthralgia','petechiae','leukopenia','tourniquet','retroorbital','diabetes','haematologic','liver','renal','hypertension','pepticulcer','autoimmune']
FEAT=['age','female','pregnant']+SYMc+['delay']
complete=P[SYMc].notna().all(1).values
print('complete share by split', pd.Series(complete).groupby(P.split.values).mean().round(3).to_dict())
X=P[FEAT].astype(float)
def em_check(train_mask, val_mask, label):
    m=lgb.LGBMClassifier(objective='multiclass',n_estimators=400,learning_rate=0.03,num_leaves=31,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,random_state=0,verbose=-1,n_jobs=2).fit(X[train_mask],y[train_mask])
    pr=m.predict_proba(X); T_,b_=bcts_fit(np.log(np.clip(pr[val_mask],1e-12,1)),y[val_mask],3); pc=bcts_apply(pr,T_,b_); pis=pc[val_mask].mean(0)
    for nm,msk in [('cal',cal&complete),('test',tst&complete)]:
        Tt=P[msk]; tp=Tt.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0)
        idx=np.where(msk)[0]; errs=[];errs_s=[];ww=[]
        for w in tp.index:
            j=idx[Tt.wk.values==w]; e=map_em(pc[j],pis); errs.append(np.abs(e-tp.loc[w].values).sum()); errs_s.append(np.abs(pis-tp.loc[w].values).sum()); ww.append(len(j))
        yrs=Tt.year.values
        print(label,nm,'EM L1',round(np.average(errs,weights=ww),3),'source L1',round(np.average(errs_s,weights=ww),3))
        # annual EM (pooled batch per year) to remove small-batch noise
        for yr in sorted(set(yrs)):
            jj=idx[yrs==yr]; e=map_em(pc[jj],pis); t=np.bincount(y[jj],minlength=3)/len(jj)
            print('   year',yr,'true',t.round(3),'EM',e.round(3))
em_check(trn,val,'all-source')
em_check(trn&complete,val&complete,'complete-only')

# ── cell 34 · run_x52exgq5z09e922w3r1z6jbskz · succeeded ────────────────────────────────────────────
s2=S['p_cal'][:,2]
pool_static=(val|cal)&(y==2)
def rolling_threshold(w, alpha, lag=8, max_n=None, min_n=40):
    """class-2 cases closed by week w: notified at least `lag` weeks earlier (any period up to then)."""
    m=(y==2)&(P.wk.values<=w-pd.Timedelta(weeks=lag))&(~trn)   # exclude classifier-training rows
    idx=np.where(m)[0]
    if max_n and len(idx)>max_n: idx=idx[np.argsort(P.wk.values[idx])][-max_n:]
    if len(idx)<min_n: idx=np.where(pool_static)[0]
    return crc_threshold(s2[idx],alpha), len(idx)
rows=[]
T=P[tst]; idx_t=np.where(tst)[0]
for a in (0.05,0.10,0.15,0.20):
    lam_s=crc_threshold(s2[pool_static],a)
    home_s=s2[idx_t]<lam_s
    lam_w={}; 
    for w in T.wk.unique(): lam_w[w]=rolling_threshold(w,a)[0]
    lam_r=np.array([lam_w[w] for w in T.wk.values]); home_r=s2[idx_t]<lam_r
    lam_w2={w:rolling_threshold(w,a,max_n=300)[0] for w in T.wk.unique()}
    lam_r2=np.array([lam_w2[w] for w in T.wk.values]); home_r2=s2[idx_t]<lam_r2
    for yr in (2022,2024,2025,'pooled'):
        mm=(T.year.values==yr) if yr!='pooled' else np.ones(len(T),bool)
        pos=mm&(T.y.values==2)
        rows.append(dict(alpha=a,year=yr,n_pos=pos.sum(),miss_static=home_s[pos].mean(),home_static=home_s[mm].mean(),
                         miss_roll=home_r[pos].mean(),home_roll=home_r[mm].mean(),miss_roll300=home_r2[pos].mean(),home_roll300=home_r2[mm].mean()))
CR=pd.DataFrame(rows); print(CR.round(3).to_string()); print('static pool n',pool_static.sum())

# ── cell 35 · run_0p0q0rjbxbez4b5t1gx4n6d8nz · succeeded ────────────────────────────────────────────
def correct_with(pdf, p, mask):
    idx=np.where(mask)[0]; out=np.zeros((len(idx),3)); wks=P.wk.values[idx]
    for w in np.unique(wks):
        j=np.where(wks==w)[0]; out[j]=reweight(p[idx[j]],pdf.loc[w].values,S['pi_s'])
    return out
def full_eval(S, mask):
    pc=S['p_cal']; T=P[mask]; idx=np.where(mask)[0]
    tp=T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0); ww=T.groupby('wk').size()
    pri={}
    pri['Source']=pd.DataFrame(np.tile(S['pi_s'],(len(allw),1)),index=allw)
    pri['Lagged labels']=S['lagp']
    pri['Forecast-level map']=S['prior_fc']
    pri['PREVAIL']=PRI['anchored']
    pri['Oracle']=tp
    bb={}; em={}
    for w in T.wk.unique():
        j=idx[T.wk.values==w]; bb[w]=bbse(pc[val],y[val],pc[j],3); em[w]=map_em(pc[j],S['pi_s'])
    pri['BBSE']=pd.DataFrame(bb).T; pri['MLLS-EM']=pd.DataFrame(em).T
    out={}
    for m,pdf in pri.items():
        p=correct_with(pdf,pc,mask) if m!='Source' else pc[idx]
        r=metrics(p,y[mask]); r['Eprior']=np.average([np.abs(pdf.loc[w].values-tp.loc[w].values).sum() for w in tp.index],weights=ww.loc[tp.index])
        out[m]=(r,p)
    return out
o=full_eval(S,tst)
print(pd.DataFrame({m:v[0] for m,v in o.items()}).T.round(4).to_string())

# ── cell 36 · run_27qc8fm77md2w50mdr94y86q7v · succeeded ────────────────────────────────────────────
from scipy.stats import wilcoxon
def lagged_prior_L(L,Wn):
    return pd.DataFrame(lagged_prior(P,allw,L,Wn,fallback=S['pi_s']),index=allw)
def make_WK(L=8,Wn=8,h=1,fac=1.0,lagp_=None):
    f=fr[h].copy(); f['inc']=f['inc']*fac
    lp=lagp_ if lagp_ is not None else lagged_prior_L(L,Wn)
    oi=f['obs_inc']
    W=pd.DataFrame(index=allw)
    W['lp0'],W['lp1'],W['lp2']=lp.loc[allw,0].values,lp.loc[allw,1].values,lp.loc[allw,2].values
    W['finc']=f.reindex(allw)['inc'].values
    W['rinc']=[oi[oi.index<=w-pd.Timedelta(weeks=h)].iloc[-1] for w in allw]
    W['linc']=[oi[(oi.index>=w-pd.Timedelta(weeks=L+Wn-1))&(oi.index<=w-pd.Timedelta(weeks=L))].mean() for w in allw]
    W['ws']=WK['ws'].values; W['wc']=WK['wc'].values
    return W, lp
def sap(spec, W, fit_W=None):
    fit_W = W if fit_W is None else fit_W
    d=P[trn].join(fit_W,on='wk'); X=gfeat2(d,spec); ok=np.isfinite(X).all(1)
    m=LogisticRegression(max_iter=3000).fit(X[ok],d.y[ok])
    return pd.DataFrame(m.predict_proba(np.nan_to_num(gfeat2(W,spec))),index=allw)
SPEC=('lag','growth')
W0,lag0=make_WK()
PRI_final={'PREVAIL':sap(SPEC,W0),'w/o forecast growth':sap(('lag',),W0),'with incidence level':sap(('lag','level','sincelag','season'),W0),
           'w/o delayed labels':S['prior_fc'],'Lagged labels (no map)':lag0}
def eval_priors(Sx, pri_dict, mask, extra=True):
    pc=Sx['p_cal']; T=P[mask]; idx=np.where(mask)[0]
    tp=T.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0); ww=T.groupby('wk').size()
    pri=dict(pri_dict)
    if extra:
        pri['Source']=pd.DataFrame(np.tile(Sx['pi_s'],(len(allw),1)),index=allw); pri['Oracle']=tp
        bb={};em={}
        for w in T.wk.unique():
            j=idx[T.wk.values==w]; bb[w]=bbse(pc[val],y[val],pc[j],3); em[w]=map_em(pc[j],Sx['pi_s'])
        pri['BBSE']=pd.DataFrame(bb).T; pri['MLLS-EM']=pd.DataFrame(em).T
    out={}
    for m,pdf in pri.items():
        p=np.zeros((len(idx),3)); wks=T.wk.values
        for w in np.unique(wks):
            j=np.where(wks==w)[0]; p[j]=reweight(pc[idx[j]],pdf.loc[w].values,Sx['pi_s']) if m!='Source' else pc[idx[j]]
        out[m]=dict(p=p,pdf=pdf)
    return out,tp,ww
rows=[]; ART={}
for sd in range(5):
    Sx=setup(('lgbm',sd))
    o,tp,ww=eval_priors(Sx,PRI_final,tst)
    # MAP-EM fusion ablation
    for k0 in (160,640):
        kap=kappa_series(Sx,k0); T=P[tst]; idx=np.where(tst)[0]; d={}
        for w in T.wk.unique():
            j=idx[T.wk.values==w]; d[w]=map_em(Sx['p_cal'][j],Sx['pi_s'],alpha=kap.loc[w]*PRI_final['PREVAIL'].loc[w].values+1)
        pdf=pd.DataFrame(d).T; p=np.zeros((len(idx),3))
        for w in T.wk.unique():
            j=np.where(T.wk.values==w)[0]; p[j]=reweight(Sx['p_cal'][idx[j]],pdf.loc[w].values,Sx['pi_s'])
        o[f'MAP-EM fusion (κ0={k0})']=dict(p=p,pdf=pdf)
    # no-BCTS ablation
    T=P[tst]; idx=np.where(tst)[0]; p=np.zeros((len(idx),3))
    for w in T.wk.unique():
        j=np.where(T.wk.values==w)[0]; p[j]=reweight(Sx['p_raw'][idx[j]],PRI_final['PREVAIL'].loc[w].values,Sx['pi_s_raw'])
    o['w/o BCTS']=dict(p=p,pdf=PRI_final['PREVAIL'])
    for m,v in o.items():
        for yr in (2022,2024,2025,'pooled'):
            mm=(T.year.values==yr) if yr!='pooled' else np.ones(len(T),bool)
            wks=set(T.wk.values[mm]); r=metrics(v['p'][mm],y[tst][mm])
            r['Eprior']=np.average([np.abs(v['pdf'].loc[w].values-tp.loc[w].values).sum() for w in tp.index if w in wks],weights=[ww.loc[w] for w in tp.index if w in wks])
            rows.append(dict(seed=sd,year=yr,method=m,**r))
    if sd==0: ART=dict(S=Sx,o=o,tp=tp,ww=ww)
R=pd.DataFrame(rows); R.to_csv('results_main_all_seeds.csv',index=False)
agg=R[R.year=='pooled'].groupby('method')[['NLL','Brier','ECE0','ECE2','AUROC','Eprior']].agg(['mean','std'])
print(agg.round(4).to_string())

# ── cell 37 · run_wdd5cpbr4bsd0t0j5kjersam3k · succeeded ────────────────────────────────────────────
S0=ART['S']; o=ART['o']; T=P[tst]; yt=y[tst]
# --- E5 statistics: weekly NLL, Wilcoxon + Holm, block bootstrap CIs
wkv=T.wk.values; weeks=np.array(sorted(np.unique(wkv)))
def wk_nll(p):
    ll=-np.log(np.clip(p[np.arange(len(p)),yt],1e-12,1)); return pd.Series(ll).groupby(wkv).mean().reindex(weeks)
WN={m:wk_nll(v['p']) for m,v in o.items()}
nwk=pd.Series(1,index=wkv).groupby(level=0).size().reindex(weeks).values
comp=['Source','Lagged labels (no map)','BBSE','MLLS-EM','w/o delayed labels','w/o forecast growth','with incidence level','MAP-EM fusion (κ0=640)','w/o BCTS']
st=[]
for m in comp:
    dlt=(WN[m]-WN['PREVAIL']).values
    p=wilcoxon(WN['PREVAIL'].values,WN[m].values).pvalue
    st.append(dict(method=m,median_diff=np.median(dlt),wins=int((dlt>0).sum()),weeks=len(dlt),p=p))
ST=pd.DataFrame(st).sort_values('p').reset_index(drop=True)
k=len(ST); ST['p_holm']=[min(1,max((k-i)*ST.p.iloc[:i+1]))*1 for i in range(k)]
ST['p_holm']=np.maximum.accumulate([min(1,(k-i)*ST.p.iloc[i]) for i in range(k)])
print(ST.to_string()); ST.to_csv('stats_wilcoxon.csv',index=False)
ci={}
for m in ['Source','Lagged labels (no map)','MLLS-EM','PREVAIL','Oracle','w/o forecast growth']:
    ci[m]=block_boot(WN[m].values,nwk)
print({m:np.round(v,4) for m,v in ci.items()})
# block-bootstrap CI of NLL difference PREVAIL - lagged and - w/o growth
for m in ['Lagged labels (no map)','w/o forecast growth','Source']:
    print('diff CI',m, np.round(block_boot((WN['PREVAIL']-WN[m]).values,nwk),4))

# ── cell 38 · run_6w6gb1tq07xg5dw4awd4qzm33c · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import time
    def eprior_and_nll(pdf, Sx=S0, mask=tst):
        Tm=P[mask]; idx=np.where(mask)[0]; tpm=Tm.groupby('wk').y.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3),fill_value=0); wwm=Tm.groupby('wk').size()
        p=np.zeros((len(idx),3))
        for w in Tm.wk.unique():
            j=np.where(Tm.wk.values==w)[0]; p[j]=reweight(Sx['p_cal'][idx[j]],pdf.loc[w].values,Sx['pi_s'])
        e=np.average([np.abs(pdf.loc[w].values-tpm.loc[w].values).sum() for w in tpm.index],weights=wwm.loc[tpm.index])
        return e, nll(p,y[mask]), ece_class(p,y[mask],0)
    # --- E3 sensitivity: label delay L and window W, horizon h
    sens=[]
    for L in (4,8,12):
        for Wn in (4,8,16):
            Wd,lp=make_WK(L,Wn,1)
            e,n_,ec=eprior_and_nll(sap(SPEC,Wd)); el,nl,ecl=eprior_and_nll(lp)
            sens.append(dict(L=L,W=Wn,h=1,Eprior=e,NLL=n_,ECE0=ec,Eprior_lagged=el,NLL_lagged=nl))
    Wd,lp=make_WK(8,8,2); e,n_,ec=eprior_and_nll(sap(SPEC,Wd)); sens.append(dict(L=8,W=8,h=2,Eprior=e,NLL=n_,ECE0=ec,Eprior_lagged=np.nan,NLL_lagged=np.nan))
except Exception:
    __import__("builtins").print("cell 38 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 39 · run_de20deynb7spz888bq5r88nz57 · succeeded ────────────────────────────────────────────
def make_WK(L=8,Wn=8,h=1,fac=1.0,lagp_=None):
    f=fr[h].copy(); f['inc']=f['inc']*fac
    lp=lagp_ if lagp_ is not None else lagged_prior_L(L,Wn)
    oi=fr[1]['obs_inc']
    W=pd.DataFrame(index=allw)
    W['lp0'],W['lp1'],W['lp2']=lp.loc[allw,0].values,lp.loc[allw,1].values,lp.loc[allw,2].values
    W['finc']=f.reindex(allw)['inc'].values
    W['rinc']=[(oi[oi.index<=w-pd.Timedelta(weeks=h)].iloc[-1] if (oi.index<=w-pd.Timedelta(weeks=h)).any() else np.nan) for w in allw]
    W['linc']=[oi[(oi.index>=w-pd.Timedelta(weeks=L+Wn-1))&(oi.index<=w-pd.Timedelta(weeks=L))].mean() for w in allw]
    W['ws']=WK['ws'].values; W['wc']=WK['wc'].values
    return W, lp
sens=[]
for L in (4,8,12):
    for Wn in (4,8,16):
        Wd,lp=make_WK(L,Wn,1)
        e,n_,ec=eprior_and_nll(sap(SPEC,Wd)); el,nl,ecl=eprior_and_nll(lp)
        sens.append(dict(L=L,W=Wn,h=1,Eprior=e,NLL=n_,ECE0=ec,Eprior_lagged=el,NLL_lagged=nl))
Wd,lp=make_WK(8,8,2); e,n_,ec=eprior_and_nll(sap(SPEC,Wd)); sens.append(dict(L=8,W=8,h=2,Eprior=e,NLL=n_,ECE0=ec,Eprior_lagged=np.nan,NLL_lagged=np.nan))
SENS=pd.DataFrame(sens); SENS.to_csv('sensitivity_delay_window.csv',index=False); print(SENS.round(4).to_string())
rob=[]
pm=fit_prior_map(P,fr[1],trn)
for fac in (0.25,0.5,1.0,2.0,4.0):
    Wf,_=make_WK(8,8,1,fac)
    f2=fr[1].copy(); f2['inc']*=fac
    pfl=pd.DataFrame(prior_from_map(pm,allw,f2),index=allw)
    e1,n1,_=eprior_and_nll(sap(SPEC,Wf,fit_W=W0)); e2,n2,_=eprior_and_nll(pfl); e3,n3,_=eprior_and_nll(sap(('lag','level','sincelag','season'),Wf,fit_W=W0))
    rob.append(dict(factor=fac,PREVAIL_E=e1,PREVAIL_NLL=n1,levelmap_E=e2,levelmap_NLL=n2,laglevel_E=e3,laglevel_NLL=n3))
ROB=pd.DataFrame(rob); ROB.to_csv('robustness_forecast_error.csv',index=False); print(ROB.round(4).to_string())

# ── cell 40 · run_ftah5znv7bcwag0vfah8spkqzc · succeeded ────────────────────────────────────────────
from sklearn.metrics import roc_curve
s2=S0['p_cal'][:,2]; idx_t=np.where(tst)[0]; Tt=P[tst]
pool_static=(val|cal)&(y==2)
def roll_lam(w,a,lag=8,min_n=40):
    m=(y==2)&(P.wk.values<=w-pd.Timedelta(weeks=lag))&(~trn)
    ii=np.where(m)[0]
    if len(ii)<min_n: ii=np.where(pool_static)[0]
    return crc_threshold(s2[ii],a), len(ii)
# Youden threshold on source validation (class 2 vs rest)
fpr,tpr,thr=roc_curve((y[val]==2).astype(int),s2[val]); lam_y=thr[np.argmax(tpr-fpr)]
crc=[]
p_prev=o['PREVAIL']['p'][:,2]
for a in (0.05,0.10,0.15,0.20,0.25):
    lam_s=crc_threshold(s2[pool_static],a)
    lw={w:roll_lam(w,a) for w in Tt.wk.unique()}
    lam_r=np.array([lw[w][0] for w in Tt.wk.values]); npool=np.array([lw[w][1] for w in Tt.wk.values])
    for nm,home in [('static',s2[idx_t]<lam_s),('rolling',s2[idx_t]<lam_r)]:
        for yr in (2022,2024,2025,'pooled'):
            mm=(Tt.year.values==yr) if yr!='pooled' else np.ones(len(Tt),bool); pos=mm&(yt==2)
            crc.append(dict(alpha=a,pool=nm,year=yr,miss=home[pos].mean(),n_pos=int(pos.sum()),home=home[mm].mean(),
                            escalate=((~home)&(p_prev>=0.10))[mm].mean(), lam=lam_s if nm=='static' else np.median(lam_r), n_pool=int(pool_static.sum()) if nm=='static' else int(np.median(npool))))
# reference rules
for nm,home in [('Youden (source val)',s2[idx_t]<lam_y),('Argmax',S0['p_cal'][idx_t].argmax(1)!=2)]:
    for yr in (2022,2024,2025,'pooled'):
        mm=(Tt.year.values==yr) if yr!='pooled' else np.ones(len(Tt),bool); pos=mm&(yt==2)
        crc.append(dict(alpha=np.nan,pool=nm,year=yr,miss=home[pos].mean(),n_pos=int(pos.sum()),home=home[mm].mean(),escalate=np.nan,lam=np.nan,n_pool=np.nan))
CRC=pd.DataFrame(crc); CRC.to_csv('crc_triage.csv',index=False)
print(CRC[CRC.year=='pooled'].round(3).to_string()); print(CRC[(CRC.alpha==0.10)].round(3).to_string())
# Clopper-Pearson CI for pooled miss at alpha=0.10 rolling
from scipy.stats import beta as betad
r_=CRC[(CRC.alpha==0.10)&(CRC.pool=='rolling')&(CRC.year=='pooled')].iloc[0]; kmiss=round(r_.miss*r_.n_pos); n=r_.n_pos
print('CP 95% CI miss', betad.ppf(0.025,kmiss,n-kmiss+1), betad.ppf(0.975,kmiss+1,n-kmiss), kmiss, n)

# ── cell 41 · run_ka2hsm9xasj2n6ce2hn7jce43g · succeeded ────────────────────────────────────────────
import lightgbm as lgb
# --- Guideline engine (alpha=0.10, rolling pool)
a=0.10; lw={w:roll_lam(w,a) for w in Tt.wk.unique()}; lam_r=np.array([lw[w][0] for w in Tt.wk.values])
home=s2[idx_t]<lam_r; esc=(~home)&(p_prev>=0.10)
delta=np.where(home,0,np.where(esc,2,1))         # A=0,B=1,C=2
grule=guideline_rule(Tt)                            # A=0,B=1
gfin=np.maximum(grule,delta)
gl=[]
for nm,g in [('Rules only',grule),('Model only',delta),('PREVAIL (max)',gfin)]:
    for grp in (0,1,2):
        m_=g==grp
        if m_.sum()==0: continue
        gl.append(dict(policy=nm,group='ABC'[grp],share=m_.mean(),n=int(m_.sum()),hosp_rate=(yt[m_]==2).mean(),n_hosp=int((yt[m_]==2).sum())))
    gl.append(dict(policy=nm,group='missed (class 2 in A)',share=np.nan,n=int(((g==0)&(yt==2)).sum()),hosp_rate=((g==0)&(yt==2)).sum()/(yt==2).sum(),n_hosp=int((yt==2).sum())))
GL=pd.DataFrame(gl); GL.to_csv('guideline_engine.csv',index=False); print(GL.round(4).to_string())
# --- Decision curve (class 2)
DC=decision_curve({k:o[k]['p'] for k in ['Source','Lagged labels (no map)','PREVAIL','Oracle']},['Source','Lagged labels (no map)','PREVAIL','Oracle'])
DC.to_csv('decision_curve.csv',index=False); print(DC.iloc[[1,3,5,9,14,19]].round(4).to_string())
# --- annual EM diagnostic (seed 0)
em_ann=[]
for yr in (2020,2021,2022,2024,2025):
    jj=np.where((P.year==yr).values)[0]; e=map_em(S0['p_cal'][jj],S0['pi_s']); t=np.bincount(y[jj],minlength=3)/len(jj)
    em_ann.append(dict(year=yr,n=len(jj),true0=t[0],true1=t[1],true2=t[2],em0=e[0],em1=e[1],em2=e[2],src0=S0['pi_s'][0],src2=S0['pi_s'][2]))
EMA=pd.DataFrame(em_ann); EMA.to_csv('em_annual.csv',index=False); print(EMA.round(3).to_string())
# --- within-class domain diagnostic
LSD=label_shift_diagnostic(FEAT); LSD.to_csv('label_shift_diagnostic.csv',index=False); print(LSD.round(3).to_string())

# ── cell 42 · run_zyp0ch1334tk1xahmsa5s9neky · succeeded ────────────────────────────────────────────
bk=[]
for key in [('logreg',0),('rf',0),('lgbm',0)]:
    Sx=setup(key)
    ob,tpb,wwb=eval_priors(Sx,{'PREVAIL':PRI_final['PREVAIL'],'Lagged labels (no map)':lag0},tst)
    for m in ['Source','Lagged labels (no map)','MLLS-EM','PREVAIL','Oracle']:
        r=metrics(ob[m]['p'],yt); bk.append(dict(backbone=key[0],method=m,**r))
BK=pd.DataFrame(bk); BK.to_csv('backbones.csv',index=False); print(BK.round(4).to_string())
# timing
t0=time.time(); _=sap(SPEC,W0); t_map=time.time()-t0
t0=time.time(); 
for w in Tt.wk.unique():
    j=np.where(Tt.wk.values==w)[0]; _=reweight(S0['p_cal'][idx_t[j]],PRI_final['PREVAIL'].loc[w].values,S0['pi_s'])
t_corr=(time.time()-t0)/Tt.wk.nunique()
t0=time.time(); _=[roll_lam(w,0.10) for w in Tt.wk.unique()]; t_crc=(time.time()-t0)/Tt.wk.nunique()
mdl=lgb.LGBMClassifier(objective='multiclass',n_estimators=400,learning_rate=0.03,num_leaves=31,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,random_state=0,verbose=-1,n_jobs=2).fit(P[FEAT][trn].astype(float),y[trn])
t0=time.time(); _=mdl.predict_proba(P[FEAT][tst].astype(float)); t_score=(time.time()-t0)/tst.sum()*1000
t0=time.time()
for w in Tt.wk.unique():
    j=np.where(Tt.wk.values==w)[0]; _=map_em(S0['p_cal'][idx_t[j]],S0['pi_s'])
t_em=(time.time()-t0)/Tt.wk.nunique()
TIM=dict(fit_classifier_s=1.0,fit_sap_map_s=t_map,score_ms_per_patient=t_score,correction_ms_per_week=t_corr*1000,crc_ms_per_week=t_crc*1000,em_ms_per_week=t_em*1000,forecaster_refit_s_per_year_h1=183/10)
print({k:round(v,4) for k,v in TIM.items()}); pd.Series(TIM).to_csv('timing.csv')
# descriptive table I
desc=[]
for per,msk in [('Source 2016–2019',(trn|val)),('Calibration 2020–2021',cal),('Test 2022',tst&(P.year==2022).values),('Test 2024',tst&(P.year==2024).values),('Test 2025',tst&(P.year==2025).values)]:
    d=P[msk]; desc.append(dict(period=per,n=len(d),weeks=d.wk.nunique(),age_med=d.age.median(),female=d.female.mean(),c0=(d.y==0).mean(),c1=(d.y==1).mean(),c2=(d.y==2).mean(),n2=int((d.y==2).sum()),miss_sym=d.fever.isna().mean()))
DESC=pd.DataFrame(desc); DESC.to_csv('table_data.csv',index=False); print(DESC.round(3).to_string())
print('total',len(P),'muni',pe.codigo_ibge.nunique(),'panel rows',len(pe), 'sym missing overall',P.fever.isna().mean())
print('year shares', P.groupby('year').y.value_counts(normalize=True).unstack().round(3).to_string())

# ── cell 43 · run_dt3w1g0bzbcapbvdc8gdneqpte · succeeded ────────────────────────────────────────────
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
apply_figure_style(sizes=(8,7,7))
# save artefacts
pd.concat({m:o[m]['pdf'] for m in ['Source','Lagged labels (no map)','MLLS-EM','PREVAIL']},axis=1).to_csv(os.path.join(cache,'weekly_priors.csv'))
ART['tp'].to_csv(os.path.join(cache,'weekly_true.csv'))
# ---------- Fig 2: data overview ----------
fr1=fr[1]; rec=pe[pe.codigo_ibge.astype(str).str.startswith('261160')].set_index('date').sort_index()
rec=rec[rec.index.year>=2016]
f1=FC[(FC.h==1)&(FC.codigo_ibge.astype(str).str[:6]=='261160')].copy(); f1['date']=pd.to_datetime(f1['date']); f1=f1.set_index('date').sort_index()
fig,axs=plt.subplots(1,2,figsize=(7.15,2.5),gridspec_kw=dict(width_ratios=[1.75,1],wspace=0.32))
ax=axs[0]
ax.plot(rec.index,rec.casos,color='black',lw=0.8,label='Notified cases')
ft=f1[f1.index.year>=2022]
for yr in (2022,2023,2024,2025):
    g=ft[ft.index.year==yr]
    ax.fill_between(g.index,np.expm1(g['q0.025']).clip(0),np.expm1(g['q0.975']),color='#bdbdbd',lw=0,label='95% forecast interval' if yr==2022 else None)
    ax.plot(g.index,np.expm1(g['q0.5']),color='black',lw=0.8,ls=(0,(3,1.5)),label='Forecast median (h = 1)' if yr==2022 else None)
ax.axvspan(pd.Timestamp('2022-01-01'),pd.Timestamp('2025-12-31'),color='#f2f2f2',zorder=-5,lw=0)
ax.text(pd.Timestamp('2023-12-25'),rec.casos.max()*0.97,'test period',ha='center',va='top',fontsize=7,color='#555555')
ax.set_ylabel('Weekly notified cases'); ax.set_xlabel('Notification week')
ax.set_title('Recife notifications and out-of-sample forecasts',loc='left')
ax.legend(loc='upper left',bbox_to_anchor=(0.0,0.86),fontsize=7,frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax.margins(x=0.01)
ax=axs[1]
yrs=[2016,2017,2018,2019,2020,2021,2022,2023,2024,2025]
sh=P.groupby('year').y.value_counts(normalize=True).unstack().reindex(yrs)
xpos=np.arange(len(yrs)); bottom=np.zeros(len(yrs))
styles=[('white','','Discarded'),('#9e9e9e','','Outpatient dengue'),('black','','Hospital-level care')]
for k,(fc,hat,lab) in enumerate(styles):
    v=sh[k].fillna(0).values
    ax.bar(xpos,v,bottom=bottom,color=fc,edgecolor='black',lw=0.5,width=0.72,label=lab); bottom+=v
ax.text(7,0.5,'n.d.',ha='center',va='center',fontsize=7,rotation=90,color='#555555')
ax.set_xticks(xpos); ax.set_xticklabels([str(y_)[2:] for y_ in yrs]); ax.set_xlabel('Year (20xx)')
ax.set_ylabel('Share of closed notifications'); ax.set_ylim(0,1.0); ax.set_title('Yearly triage-class mix',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.25),ncol=1,fontsize=7,frameon=False)
panel_letter(axs[0],'a'); panel_letter(axs[1],'b')
# Shows: Data overview: (a) line plot of Recife weekly notified cases 2016–2025 with h=1 forecast median and 95% interval over the 2022–2025 test period; (b) stacked bars of yearly class shares; discarded share ranges 0.295–0.753.
# Methods:
# 1. Weekly notified dengue cases for Recife from the nationwide multimodal municipal dataset (duplicated year-end weeks removed).
# 2. Forecasts are out of sample: quantile LightGBM refitted each year on all Pernambuco municipalities before that year, origin one week earlier.
# 3. Band is the 2.5–97.5% forecast quantiles; dashed line the median.
# 4. Panel b: share of each triage class among closed Recife notifications per year; 2023 file absent (n.d.).
fig.savefig('figs/fig2_data.png',dpi=400); check_figure(fig,'figs/fig2_data.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 44 · run_ezwwjnqdz2qwf8e2pew8249h8a · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(1,2,figsize=(7.6,2.55),gridspec_kw=dict(width_ratios=[1.75,1],wspace=0.30))
ax=axs[0]
ax.plot(rec.index,rec.casos,color='black',lw=0.8,label='Notified cases')
for yr in (2022,2023,2024,2025):
    g=ft[ft.index.year==yr]
    ax.fill_between(g.index,np.expm1(g['q0.025']).clip(0),np.expm1(g['q0.975']),color='#bdbdbd',lw=0,label='95% forecast interval' if yr==2022 else None)
    ax.plot(g.index,np.expm1(g['q0.5']),color='black',lw=0.8,ls=(0,(3,1.5)),label='Forecast median (h = 1)' if yr==2022 else None)
ax.axvspan(pd.Timestamp('2022-01-01'),pd.Timestamp('2025-12-31'),color='#f2f2f2',zorder=-5,lw=0)
ax.text(pd.Timestamp('2023-12-25'),rec.casos.max()*0.97,'test period',ha='center',va='top',fontsize=7,color='#555555')
ax.set_ylabel('Weekly notified cases'); ax.set_xlabel('Notification week')
ax.set_title('Recife notifications and out-of-sample forecasts',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(0.47,0.93),fontsize=7,frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax.margins(x=0.01)
ax=axs[1]; bottom=np.zeros(len(yrs)); hs=[]
for k,(fc,hat,lab) in enumerate(styles):
    v=sh[k].fillna(0).values
    hs.append(ax.bar(xpos,v,bottom=bottom,color=fc,edgecolor='black',lw=0.5,width=0.72,label=lab)); bottom+=v
ax.text(7,0.5,'n.d.',ha='center',va='center',fontsize=7,rotation=90,color='#555555')
ax.set_xticks(xpos); ax.set_xticklabels([str(y_)[2:] for y_ in yrs]); ax.set_xlabel('Year (20xx)')
ax.set_ylabel('Share of closed notifications'); ax.set_ylim(0,1.0); ax.set_title('Yearly triage-class mix',loc='left')
fig.legend(handles=hs,loc='lower center',bbox_to_anchor=(0.77,-0.13),ncol=3,fontsize=7,frameon=False,handlelength=1.2,columnspacing=0.8)
panel_letter(axs[0],'a'); panel_letter(axs[1],'b')
# Shows: Data overview: (a) line plot of Recife weekly notified cases 2016–2025 with h=1 forecast median and 95% interval over the 2022–2025 test period; (b) stacked bars of yearly class shares; discarded share ranges 0.295–0.753.
# Changed: legends moved off the data.
# Methods:
# 1. Weekly notified dengue cases for Recife from the nationwide multimodal municipal dataset (duplicated year-end weeks removed).
# 2. Forecasts are out of sample: quantile LightGBM refitted each year on all Pernambuco municipalities before that year, origin one week earlier.
# 3. Band is the 2.5–97.5% forecast quantiles; dashed line the median.
# 4. Panel b: share of each triage class among closed Recife notifications per year; 2023 file absent (n.d.).
fig.savefig('figs/fig2_data.png',dpi=400); check_figure(fig,'figs/fig2_data.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 45 · run_fwd1pantv3jvj2t6skbxh6ngnd · succeeded ────────────────────────────────────────────
tpw=ART['tp']; wks_t=tpw.index
meth=[('Source',dict(color='#7a7a7a',ls=(0,(1,1.2)),lw=1.0)),('MLLS-EM',dict(color='#9e9e9e',ls=(0,(4,1.5,1,1.5)),lw=0.8)),
      ('Lagged labels (no map)',dict(color='black',ls=(0,(4,2)),lw=0.9)),('PREVAIL',dict(color='black',ls='-',lw=1.3))]
labels={'Source':'Source prior','MLLS-EM':'MLLS-EM','Lagged labels (no map)':'Delayed labels','PREVAIL':'PREVAIL'}
fig,axs=plt.subplots(2,3,figsize=(7.6,3.9),sharey='row',gridspec_kw=dict(wspace=0.06,hspace=0.42,width_ratios=[1,1,1]))
for r,(k,ttl) in enumerate([(0,'Share of discarded cases'),(2,'Share needing hospital-level care')]):
    for c,yr in enumerate((2022,2024,2025)):
        ax=axs[r,c]; ww_=[w for w in wks_t if w.year==yr or (yr==2022 and w.year==2022)]
        ww_=[w for w in wks_t if P.loc[tst].set_index('wk').loc[[w]].year.iloc[0]==yr] if False else [w for w in wks_t if (Tt.year.values[Tt.wk.values==w][0]==yr)]
        x=pd.DatetimeIndex(ww_)
        ax.scatter(x,tpw.loc[ww_,k],s=5,color='black',marker='o',facecolors='white',lw=0.5,zorder=3,label='Observed (weekly)')
        for m,stl in meth:
            ax.plot(x,o[m]['pdf'].loc[ww_,k],label=labels[m],**stl)
        if r==0: ax.set_title(str(yr),loc='left')
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        if c==0: ax.set_ylabel(ttl)
        ax.margins(x=0.02)
    if k==2: axs[r,0].set_ylim(-0.005,0.25)
    else: axs[r,0].set_ylim(0,1.02)
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.06),ncol=5,frameon=False,fontsize=7,handlelength=2.4)
panel_letter(axs[0,0],'a'); panel_letter(axs[1,0],'b')
# Shows: Weekly class-mix tracking in the three test years: points are observed weekly shares, lines are prior estimates (source, MLLS-EM, delayed labels, PREVAIL); top discarded share, bottom hospital-care share.
# Methods:
# 1. Observed share = fraction of closed notifications of each week in each class (labels used for scoring only).
# 2. Source prior = mean calibrated probability on the 2016–2019 validation split; MLLS-EM = EM on the week's unlabelled batch.
# 3. Delayed labels = class mix of cases notified 8–15 weeks earlier; PREVAIL = surveillance-anchored multinomial map of delayed-label log-ratios and forecast growth.
# 4. LightGBM classifier seed 0; forecast horizon one week.
fig.savefig('figs/fig3_prior_tracking.png',dpi=400); check_figure(fig,'figs/fig3_prior_tracking.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 46 · run_nf8f8zd5qw3vq7h3x0r4dg577w · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(2,3,figsize=(7.6,3.9),sharey='row',gridspec_kw=dict(wspace=0.06,hspace=0.42))
for r,(k,ttl) in enumerate([(0,'Share discarded'),(2,'Share hospital-level care')]):
    for c,yr in enumerate((2022,2024,2025)):
        ax=axs[r,c]; ww_=[w for w in wks_t if (Tt.year.values[Tt.wk.values==w][0]==yr)]; x=pd.DatetimeIndex(ww_)
        ax.scatter(x,tpw.loc[ww_,k],s=5,color='black',facecolors='white',lw=0.5,zorder=3,label='Observed (weekly)')
        for m,stl in meth: ax.plot(x,o[m]['pdf'].loc[ww_,k],label=labels[m],**stl)
        if r==0: ax.set_title(str(yr),loc='left')
        ax.set_xlim(pd.Timestamp(f'{yr-1}-12-25'),pd.Timestamp(f'{yr}-12-31'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        if c==0: ax.set_ylabel(ttl)
    axs[r,0].set_ylim(*((-0.005,0.25) if k==2 else (0,1.02)))
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.06),ncol=5,frameon=False,fontsize=7,handlelength=2.4)
panel_letter(axs[0,0],'a',dx=-0.30); panel_letter(axs[1,0],'b',dx=-0.30)
# Shows: Weekly class-mix tracking in the three test years: points are observed weekly shares, lines are prior estimates (source, MLLS-EM, delayed labels, PREVAIL); top discarded share, bottom hospital-care share.
# Changed: x limits per year, panel letters clear of axis labels.
# Methods:
# 1. Observed share = fraction of closed notifications of each week in each class (labels used for scoring only).
# 2. Source prior = mean calibrated probability on the 2016–2019 validation split; MLLS-EM = EM on the week's unlabelled batch.
# 3. Delayed labels = class mix of cases notified 8–15 weeks earlier; PREVAIL = surveillance-anchored multinomial map of delayed-label log-ratios and forecast growth.
# 4. LightGBM classifier seed 0; forecast horizon one week. MLLS-EM leaves the lower axes in many weeks (clipped on purpose).
fig.savefig('figs/fig3_prior_tracking.png',dpi=400); check_figure(fig,'figs/fig3_prior_tracking.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 47 · run_jf9fvg8hp6qrc8j69q53sgnkkz · succeeded ────────────────────────────────────────────
def rel_bins(p,yy,k,nb=10):
    pk=p[:,k]; order=np.argsort(pk); bins=np.array_split(order,nb)
    return np.array([pk[b].mean() for b in bins]), np.array([(yy[b]==k).mean() for b in bins])
fig,axs=plt.subplots(1,2,figsize=(3.6,1.95),gridspec_kw=dict(wspace=0.42))
mk=[('Source','s','#8c8c8c','Source'),('Lagged labels (no map)','^','#4d4d4d','Delayed labels'),('PREVAIL','o','black','PREVAIL')]
for ax,(k,ttl,lim) in zip(axs,[(0,'Discarded',1.0),(2,'Hospital-level care',0.12)]):
    ax.plot([0,lim],[0,lim],color='#b0b0b0',lw=0.7,ls=(0,(2,2)),zorder=0)
    for m,mm,col,lab in mk:
        xb,yb=rel_bins(o[m]['p'],yt,k); ax.plot(xb,yb,marker=mm,ms=3,lw=0.8,color=col,label=lab,mfc='white' if m!='PREVAIL' else 'black')
    ax.set_xlim(0,lim); ax.set_ylim(0,lim); ax.set_title(ttl,loc='left'); ax.set_xlabel('Predicted probability')
    ax.set_aspect('equal')
axs[0].set_ylabel('Observed frequency')
axs[1].xaxis.set_major_locator(plt.MultipleLocator(0.05)); axs[1].yaxis.set_major_locator(plt.MultipleLocator(0.05))
h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.2),ncol=3,frameon=False,fontsize=7,handlelength=1.6,columnspacing=0.9)
panel_letter(axs[0],'a',dx=-0.42); panel_letter(axs[1],'b',dx=-0.42)
# Shows: Reliability diagrams on pooled test years for discarded (a) and hospital-care (b) probabilities; source, delayed-label and PREVAIL corrections; ECE class 0 is 0.232, 0.073 and 0.040.
# Methods:
# 1. Test patients of 2022, 2024 and 2025 pooled; LightGBM seed 0 with bias-corrected temperature scaling.
# 2. Ten equal-mass bins of the predicted one-vs-rest probability; points are bin mean prediction versus observed frequency.
# 3. Dashed diagonal marks perfect calibration.
fig.savefig('figs/fig4_reliability.png',dpi=400); check_figure(fig,'figs/fig4_reliability.png',final_width_in=3.45,min_pt=6); plt.close(fig)

# ── cell 48 · run_qmhxdwhy8znb204cf023c24k0p · succeeded ────────────────────────────────────────────
mx=max(rel_bins(o[m]['p'],yt,2)[0].max() for m,_,_,_ in mk); print('max bin pred class2',round(mx,3))
lim2=float(np.ceil((mx+0.01)/0.05)*0.05)
fig,axs=plt.subplots(1,2,figsize=(3.6,1.95),gridspec_kw=dict(wspace=0.42))
for ax,(k,ttl,lim) in zip(axs,[(0,'Discarded',1.0),(2,'Hospital-level care',lim2)]):
    ax.plot([0,lim],[0,lim],color='#b0b0b0',lw=0.7,ls=(0,(2,2)),zorder=0)
    for m,mm,col,lab in mk:
        xb,yb=rel_bins(o[m]['p'],yt,k); ax.plot(xb,yb,marker=mm,ms=3,lw=0.8,color=col,label=lab,mfc='white' if m!='PREVAIL' else 'black')
    ax.set_xlim(0,lim); ax.set_ylim(0,lim); ax.set_title(ttl,loc='left'); ax.set_xlabel('Predicted probability'); ax.set_aspect('equal')
axs[0].set_ylabel('Observed frequency')
axs[1].xaxis.set_major_locator(plt.MultipleLocator(0.1 if lim2>0.2 else 0.05)); axs[1].yaxis.set_major_locator(plt.MultipleLocator(0.1 if lim2>0.2 else 0.05))
h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.12),ncol=3,frameon=False,fontsize=7,handlelength=1.6,columnspacing=0.9)
panel_letter(axs[0],'a',dx=-0.42); panel_letter(axs[1],'b',dx=-0.42)
# Shows: Reliability diagrams on pooled test years for discarded (a) and hospital-care (b) probabilities; source, delayed-label and PREVAIL corrections; ECE class 0 is 0.232, 0.073 and 0.040.
# Changed: wider axis in panel b so no bin is clipped; legend closer.
# Methods:
# 1. Test patients of 2022, 2024 and 2025 pooled; LightGBM seed 0 with bias-corrected temperature scaling.
# 2. Ten equal-mass bins of the predicted one-vs-rest probability; points are bin mean prediction versus observed frequency.
# 3. Dashed diagonal marks perfect calibration.
fig.savefig('figs/fig4_reliability.png',dpi=400); check_figure(fig,'figs/fig4_reliability.png',final_width_in=3.45,min_pt=6); plt.close(fig)

# ── cell 49 · run_wznkm6g4nm7hq5t7f1610gj434 · succeeded ────────────────────────────────────────────
# ---------- Fig 5: why unlabelled estimators fail ----------
SELk=pd.read_csv('kappa_selection.csv')
fig,axs=plt.subplots(1,2,figsize=(3.6,1.9),gridspec_kw=dict(wspace=0.55,width_ratios=[1.1,1]))
ax=axs[0]
ax.plot(SELk.k0,SELk.L1,marker='o',ms=3,color='black',lw=0.9,label='MAP-EM fusion')
ax.axhline(0.2396,color='black',ls=(0,(4,2)),lw=0.8); ax.text(2.2,0.2396+0.012,'surveillance prior alone',fontsize=6.5,va='bottom')
ax.axhline(0.6205,color='#8c8c8c',ls=(0,(1,1)),lw=0.9); ax.text(2.2,0.6205-0.015,'MLLS-EM (data only)',fontsize=6.5,va='top',color='#555555')
ax.set_xscale('log'); ax.set_xticks([2,10,100,1000]); ax.set_xticklabels(['2','10','100','1k'])
ax.set_xlabel('Prior strength $\\kappa_0$'); ax.set_ylabel('Weekly prior error $E_\\pi$'); ax.set_ylim(0.15,0.68)
ax.set_title('Calibration years',loc='left')
ax=axs[1]
L_=LSD[LSD.cls!='all']; xs=np.arange(3); wbar=0.25
for i,(yr,fc) in enumerate([(2022,'white'),(2024,'#9e9e9e'),(2025,'black')]):
    v=[L_[(L_.cls==c)&(L_.year==yr)].auc.values[0] for c in (0,1,2)]
    ax.bar(xs+(i-1)*wbar,v,width=wbar,color=fc,edgecolor='black',lw=0.5,label=str(yr))
ax.axhline(0.5,color='#8c8c8c',lw=0.7,ls=(0,(2,2)))
ax.set_xticks(xs); ax.set_xticklabels(['Discarded','Outpatient','Hospital'],fontsize=6.5); ax.set_ylim(0.4,0.9)
ax.set_ylabel('Within-class shift AUROC'); ax.set_title('Feature drift by class',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=3,frameon=False,fontsize=7,handlelength=1.0,columnspacing=0.6)
panel_letter(axs[0],'a',dx=-0.36); panel_letter(axs[1],'b',dx=-0.42)
# Shows: (a) weekly prior error versus Dirichlet strength on 2020–2021: fusing the unlabelled batch raises error, from 0.238 at κ0=2560 to 0.567 at κ0=2; (b) within-class source-vs-test AUROC 0.61–0.81 by class and year.
# Methods:
# 1. Panel a: MAP-EM with the Dirichlet centred on the surveillance prior, κ_t = κ0/(1+(s_t/s̄)^2); error averaged over calibration weeks weighted by patients.
# 2. Horizontal lines: surveillance prior alone (κ0→∞) and maximum-likelihood EM on the batch (κ0 = 0).
# 3. Panel b: within each class, LightGBM classifier separating 2016–2019 patients from one test year, 5-fold cross-validated AUROC; 0.5 means no drift.
fig.savefig('figs/fig5_em_failure.png',dpi=400); check_figure(fig,'figs/fig5_em_failure.png',final_width_in=3.45,min_pt=6); plt.close(fig)

# ── cell 50 · run_4v87exckkz9xhpr2q1zpn6cxq9 · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(1,2,figsize=(3.6,1.9),gridspec_kw=dict(wspace=0.55,width_ratios=[1.1,1]))
ax=axs[0]
ax.plot(SELk.k0,SELk.L1,marker='o',ms=3,color='black',lw=0.9)
ax.axhline(0.2396,color='black',ls=(0,(4,2)),lw=0.8); ax.text(2.2,0.2396-0.012,'surveillance prior alone',fontsize=6.5,va='top')
ax.axhline(0.6205,color='#8c8c8c',ls=(0,(1,1)),lw=0.9); ax.text(2.2,0.6205+0.012,'MLLS-EM (data only)',fontsize=6.5,va='bottom',color='#555555')
ax.set_xscale('log'); ax.set_xticks([2,10,100,1000]); ax.set_xticklabels(['2','10','100','1k'])
ax.set_xlabel('Prior strength $\\kappa_0$'); ax.set_ylabel('Weekly prior error $E_\\pi$'); ax.set_ylim(0.15,0.70)
ax.set_title('Calibration years',loc='left')
ax=axs[1]
for i,(yr,fc) in enumerate([(2022,'white'),(2024,'#9e9e9e'),(2025,'black')]):
    v=[L_[(L_.cls==c)&(L_.year==yr)].auc.values[0] for c in (0,1,2)]
    ax.bar(xs+(i-1)*wbar,v,width=wbar,color=fc,edgecolor='black',lw=0.5,label=str(yr))
ax.axhline(0.5,color='#8c8c8c',lw=0.7,ls=(0,(2,2)))
ax.set_xticks(xs); ax.set_xticklabels(['0','1','2']); ax.set_xlabel('Triage class'); ax.set_ylim(0.4,0.9)
ax.set_ylabel('Within-class shift AUROC'); ax.set_title('Feature drift by class',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.3),ncol=3,frameon=False,fontsize=7,handlelength=1.0,columnspacing=0.6)
panel_letter(axs[0],'a',dx=-0.36); panel_letter(axs[1],'b',dx=-0.42)
# Shows: (a) weekly prior error versus Dirichlet strength on 2020–2021: fusing the unlabelled batch raises error, from 0.238 at κ0=2560 to 0.567 at κ0=2; (b) within-class source-vs-test AUROC 0.61–0.81 by class and year.
# Changed: class tick labels shortened; annotation moved off the curve.
# Methods:
# 1. Panel a: MAP-EM with the Dirichlet centred on the surveillance prior, κ_t = κ0/(1+(s_t/s̄)^2); error averaged over calibration weeks weighted by patients.
# 2. Horizontal lines: surveillance prior alone (κ0→∞) and maximum-likelihood EM on the batch (κ0 = 0).
# 3. Panel b: within each class, LightGBM classifier separating 2016–2019 patients from one test year, 5-fold cross-validated AUROC; 0.5 means no drift.
fig.savefig('figs/fig5_em_failure.png',dpi=400); check_figure(fig,'figs/fig5_em_failure.png',final_width_in=3.45,min_pt=6); plt.close(fig)
# ---------- Fig 6: robustness and sensitivity ----------
fig,axs=plt.subplots(1,2,figsize=(3.6,1.95),gridspec_kw=dict(wspace=0.5))
ax=axs[0]
ax.plot(ROB.factor,ROB.PREVAIL_E,marker='o',ms=3,color='black',lw=1.0,label='PREVAIL')
ax.plot(ROB.factor,ROB.laglevel_E,marker='^',ms=3,color='#4d4d4d',lw=0.8,ls=(0,(4,2)),mfc='white',label='+ incidence level')
ax.plot(ROB.factor,ROB.levelmap_E,marker='s',ms=3,color='#8c8c8c',lw=0.8,ls=(0,(1,1)),mfc='white',label='Forecast level only')
ax.set_xscale('log',base=2); ax.set_xticks([0.25,0.5,1,2,4]); ax.set_xticklabels(['¼','½','1','2','4'])
ax.set_xlabel('Forecast scaling factor'); ax.set_ylabel('Weekly prior error $E_\\pi$'); ax.set_ylim(0,0.85); ax.set_title('Forecast error',loc='left')
ax=axs[1]
sb=SENS[(SENS.W==8)&(SENS.h==1)]
ax.plot(sb.L,sb.Eprior,marker='o',ms=3,color='black',lw=1.0,label='PREVAIL')
ax.plot(sb.L,sb.Eprior_lagged,marker='v',ms=3,color='#4d4d4d',lw=0.8,ls=(0,(4,2)),mfc='white',label='Delayed labels')
ax.set_xticks([4,8,12]); ax.set_xlabel('Label delay $L$ (weeks)'); ax.set_ylim(0,0.45); ax.set_title('Closure delay',loc='left')
h1,l1=axs[0].get_legend_handles_labels(); h2,l2=axs[1].get_legend_handles_labels()
fig.legend(h1+[h2[1]],l1+[l2[1]],loc='lower center',bbox_to_anchor=(0.5,-0.2),ncol=2,frameon=False,fontsize=7,handlelength=1.8,columnspacing=0.8)
panel_letter(axs[0],'a',dx=-0.42); panel_letter(axs[1],'b',dx=-0.42)
# Shows: (a) prior error vs multiplicative forecast error: PREVAIL stays 0.198–0.239 while level-based maps rise to 0.595–0.786; (b) prior error vs label delay (window 8 weeks): PREVAIL below delayed labels at every delay.
# Methods:
# 1. Panel a: deployment-time forecast incidence multiplied by the factor; maps fitted once on unperturbed source forecasts; pooled test weeks, weighted by patients.
# 2. Panel b: delayed-label window of 8 weeks ending L weeks before the target week; map refitted for each L.
# 3. LightGBM seed 0, forecast horizon one week.
fig.savefig('figs/fig6_robustness.png',dpi=400); check_figure(fig,'figs/fig6_robustness.png',final_width_in=3.45,min_pt=6); plt.close(fig)

# ── cell 51 · run_k9chbvz4he0x85tq0dk5m1sc4r · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(1,2,figsize=(3.6,1.9),gridspec_kw=dict(wspace=0.55,width_ratios=[1.1,1]))
ax=axs[0]
ax.plot(SELk.k0,SELk.L1,marker='o',ms=3,color='black',lw=0.9)
ax.axhline(0.2396,color='black',ls=(0,(4,2)),lw=0.8); ax.text(2.2,0.2396-0.012,'surveillance prior alone',fontsize=6.5,va='top')
ax.axhline(0.6205,color='#8c8c8c',ls=(0,(1,1)),lw=0.9); ax.text(2.2,0.6205+0.012,'MLLS-EM (data only)',fontsize=6.5,va='bottom',color='#555555')
ax.set_xscale('log'); ax.set_xticks([2,10,100,1000]); ax.set_xticklabels(['2','10','100','1k'])
ax.set_xlabel('Prior strength $\\kappa_0$'); ax.set_ylabel('Weekly prior error $E_\\pi$'); ax.set_ylim(0.15,0.70)
ax.set_title('Calibration years',loc='left')
ax=axs[1]
for i,(yr,mkr,fc) in enumerate([(2022,'o','white'),(2024,'s','#9e9e9e'),(2025,'D','black')]):
    v=[L_[(L_.cls==c)&(L_.year==yr)].auc.values[0] for c in (0,1,2)]
    ax.scatter(xs+(i-1)*0.22,v,marker=mkr,s=16,facecolors=fc,edgecolors='black',lw=0.6,label=str(yr),zorder=3)
ax.axhline(0.5,color='#8c8c8c',lw=0.7,ls=(0,(2,2))); ax.text(2.45,0.505,'no drift',fontsize=6.5,ha='right',va='bottom',color='#555555')
ax.set_xticks(xs); ax.set_xticklabels(['0','1','2']); ax.set_xlabel('Triage class'); ax.set_ylim(0.45,0.85); ax.set_xlim(-0.5,2.5)
ax.set_ylabel('Within-class shift AUROC'); ax.set_title('Feature drift by class',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.3),ncol=3,frameon=False,fontsize=7,handlelength=1.0,columnspacing=0.6)
panel_letter(axs[0],'a',dx=-0.36); panel_letter(axs[1],'b',dx=-0.42)
# Shows: (a) weekly prior error versus Dirichlet strength on 2020–2021: fusing the unlabelled batch raises error, from 0.238 at κ0=2560 to 0.567 at κ0=2; (b) within-class source-vs-test AUROC 0.61–0.81 by class and year.
# Changed: panel b drawn as points instead of truncated bars.
# Methods:
# 1. Panel a: MAP-EM with the Dirichlet centred on the surveillance prior, κ_t = κ0/(1+(s_t/s̄)^2); error averaged over calibration weeks weighted by patients.
# 2. Horizontal lines: surveillance prior alone (κ0→∞) and maximum-likelihood EM on the batch (κ0 = 0).
# 3. Panel b: within each class, LightGBM classifier separating 2016–2019 patients from one test year, 5-fold cross-validated AUROC; 0.5 means no drift.
fig.savefig('figs/fig5_em_failure.png',dpi=400); check_figure(fig,'figs/fig5_em_failure.png',final_width_in=3.45,min_pt=6); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(3.6,1.95),gridspec_kw=dict(wspace=0.5))
ax=axs[0]
ax.plot(ROB.factor,ROB.PREVAIL_E,marker='o',ms=3,color='black',lw=1.0,label='PREVAIL')
ax.plot(ROB.factor,ROB.laglevel_E,marker='^',ms=3,color='#4d4d4d',lw=0.8,ls=(0,(4,2)),mfc='white',label='+ incidence level')
ax.plot(ROB.factor,ROB.levelmap_E,marker='s',ms=3,color='#8c8c8c',lw=0.8,ls=(0,(1,1)),mfc='white',label='Forecast level only')
ax.set_xscale('log',base=2); ax.set_xticks([0.25,0.5,1,2,4]); ax.set_xticklabels(['¼','½','1','2','4'])
ax.set_xlabel('Forecast scaling factor'); ax.set_ylabel('Weekly prior error $E_\\pi$'); ax.set_ylim(0,0.85); ax.set_title('Forecast error',loc='left')
ax=axs[1]
ax.plot(sb.L,sb.Eprior,marker='o',ms=3,color='black',lw=1.0,label='PREVAIL')
ax.plot(sb.L,sb.Eprior_lagged,marker='v',ms=3,color='#4d4d4d',lw=0.8,ls=(0,(4,2)),mfc='white',label='Delayed labels')
ax.set_xticks([4,8,12]); ax.set_xlabel('Label delay $L$ (weeks)'); ax.set_ylim(0,0.45); ax.set_title('Closure delay',loc='left')
h1,l1=axs[0].get_legend_handles_labels(); h2,l2=axs[1].get_legend_handles_labels()
fig.legend(h1+[h2[1]],l1+[l2[1]],loc='lower center',bbox_to_anchor=(0.5,-0.34),ncol=2,frameon=False,fontsize=7,handlelength=1.8,columnspacing=0.8)
panel_letter(axs[0],'a',dx=-0.42); panel_letter(axs[1],'b',dx=-0.42)
# Shows: (a) prior error vs multiplicative forecast error: PREVAIL stays 0.198–0.239 while level-based maps rise to 0.595–0.786; (b) prior error vs label delay (window 8 weeks): PREVAIL below delayed labels at every delay.
# Changed: legend moved below the axis labels.
# Methods:
# 1. Panel a: deployment-time forecast incidence multiplied by the factor; maps fitted once on unperturbed source forecasts; pooled test weeks, weighted by patients.
# 2. Panel b: delayed-label window of 8 weeks ending L weeks before the target week; map refitted for each L.
# 3. LightGBM seed 0, forecast horizon one week.
fig.savefig('figs/fig6_robustness.png',dpi=400); check_figure(fig,'figs/fig6_robustness.png',final_width_in=3.45,min_pt=6); plt.close(fig)

# ── cell 52 · run_mw4z9bv2sydspy53j65rhbz68p · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(1,2,figsize=(3.6,1.95),gridspec_kw=dict(wspace=0.5))
ax=axs[0]; al=np.array([0.05,0.10,0.15,0.20,0.25])
ax.plot([0,0.3],[0,0.3],color='#b0b0b0',lw=0.7,ls=(0,(2,2)))
for pool,mk_,ls_,fc in [('static','s',(0,(4,2)),'white'),('rolling','o','-','black')]:
    d=CRC[(CRC.pool==pool)&(CRC.year=='pooled')]; ax.plot(d.alpha,d.miss,marker=mk_,ms=3,ls=ls_,color='black',lw=0.9,mfc=fc,label=f'{pool.capitalize()} pool (pooled)')
for yr,mk_ in [(2022,'^'),(2024,'v'),(2025,'D')]:
    d=CRC[(CRC.pool=='rolling')&(CRC.year==yr)]; ax.scatter(d.alpha,d.miss,marker=mk_,s=9,facecolors='white',edgecolors='#6b6b6b',lw=0.5,label=f'Rolling, {yr}',zorder=3)
ax.set_xlim(0.02,0.28); ax.set_ylim(0,0.36); ax.set_xlabel('Target miss rate $\\alpha$'); ax.set_ylabel('Realised miss rate'); ax.set_title('Miss-rate control',loc='left')
ax=axs[1]
for pool,mk_,ls_,fc in [('static','s',(0,(4,2)),'white'),('rolling','o','-','black')]:
    d=CRC[(CRC.pool==pool)&(CRC.year=='pooled')]; ax.plot(d.alpha,d.home,marker=mk_,ms=3,ls=ls_,color='black',lw=0.9,mfc=fc)
ax.set_xlim(0.02,0.28); ax.set_ylim(0,0.5); ax.set_xlabel('Target miss rate $\\alpha$'); ax.set_ylabel('Share sent home (Group A)'); ax.set_title('Workload relief',loc='left')
h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.34),ncol=2,frameon=False,fontsize=7,handlelength=1.8,columnspacing=0.8)
panel_letter(axs[0],'a',dx=-0.42); panel_letter(axs[1],'b',dx=-0.42)
# Shows: Conformal triage on test years: (a) realised miss rate of hospital-care patients vs target α, pooled static and rolling pools near the diagonal (0.091 at α=0.10, rolling); per-year rolling points scatter around it; (b) share sent home rises from 0.088 to 0.447 (rolling).
# Methods:
# 1. Score = calibrated source probability of hospital-level care; patient sent home when score is below the conformal-risk-control threshold.
# 2. Static pool: closed class-2 cases of the source validation split and 2020–2021 (n = 227); rolling pool: all closed class-2 cases notified at least 8 weeks earlier, excluding classifier training rows.
# 3. Realised miss = share of test class-2 patients sent home; n = 634 pooled (50, 140, 444 per year).
fig.savefig('figs/fig7_crc.png',dpi=400); check_figure(fig,'figs/fig7_crc.png',final_width_in=3.45,min_pt=6); plt.close(fig)
fig,ax=plt.subplots(figsize=(3.4,2.2))
d=DC
ax.plot(d.pt,d.treat_all,color='#9e9e9e',lw=0.8,ls=(0,(1,1)),label='Refer all')
ax.axhline(0,color='#9e9e9e',lw=0.7,label='Refer none')
ax.plot(d.pt,d.Source,color='#6b6b6b',lw=0.9,ls=(0,(4,2)),marker='s',ms=2.5,mfc='white',label='Source')
ax.plot(d.pt,d['Lagged labels (no map)'],color='#4d4d4d',lw=0.9,ls=(0,(2,1)),marker='^',ms=2.5,mfc='white',label='Delayed labels')
ax.plot(d.pt,d.PREVAIL,color='black',lw=1.1,marker='o',ms=2.5,label='PREVAIL')
ax.plot(d.pt,d.Oracle,color='black',lw=0.7,ls=(0,(1,2)),label='Oracle prior')
ax.set_ylim(-0.006,0.024); ax.set_xlim(0,0.21); ax.set_xlabel('Referral risk threshold $p_r$'); ax.set_ylabel('Net benefit')
ax.set_title('Decision curve, hospital-level care',loc='left')
ax.legend(loc='upper right',fontsize=7,frameon=False,ncol=2,handlelength=1.8,columnspacing=0.8)
# Shows: Decision curves for referral by predicted hospital-care risk on pooled test years: corrected models add net benefit over refer-all/none at low thresholds; PREVAIL above source at 0.02–0.06, below it above about 0.07.
# Methods:
# 1. Net benefit = TP/n − FP/n · p/(1−p) for referring patients whose predicted class-2 probability is at least p.
# 2. Test years pooled (20 364 patients, 634 class-2); LightGBM seed 0.
# 3. Oracle prior uses the true weekly class mix and bounds what prior correction can reach.
fig.savefig('figs/fig8_decision_curve.png',dpi=400); check_figure(fig,'figs/fig8_decision_curve.png',final_width_in=3.45,min_pt=6); plt.close(fig)
print(len(yt))

# ── cell 53 · run_ca2bsytpxe61tb0a04nttzrf6h · succeeded ────────────────────────────────────────────
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
apply_figure_style(sizes=(8,7,7))
fig=plt.figure(figsize=(7.2,3.5)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-0.5,100.5); ax.set_ylim(-0.5,49); ax.axis('off')
G='#e9e9e9'
def box(x,y,w,h,title,sub,fc='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=1.0',fc=fc,ec='black',lw=0.9))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=7,fontweight='bold',linespacing=1.1)
    ax.text(x+w/2,y+2.0,sub,ha='center',va='bottom',fontsize=6.5,linespacing=1.25)
    return (x,y,w,h)
def arrow(p,q,ls='-'):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,lw=0.9,ls=ls,color='black',shrinkA=0,shrinkB=0))
ax.text(0,47.6,'Population level (municipality–week)',fontsize=7,style='italic',ha='left',va='center')
ax.text(0,22.4,'Patient level (first contact in week t)',fontsize=7,style='italic',ha='left',va='center')
ax.plot([0,100],[24.6,24.6],color='#8a8a8a',lw=0.6,ls=(0,(2,2)))
W_=15.2; gap=(100-6*W_)/5; xs_=[i*(W_+gap) for i in range(6)]
b1=box(0,29,21,15,'Surveillance\ninputs','cases, climate,\nNDVI, LST, ENSO')
b2=box(26,29,21,15,'Quantile\nforecaster','LightGBM, 9 quantiles,\nhorizon h = 1 week',fc=G)
b3=box(52,29,21,15,'Surveillance-anchored\nprior map','log-ratio inputs,\nlevel-free growth Δ',fc=G)
b4=box(79,29,21,15,'Delayed label\nstream','cases closed after\nL = 8 weeks')
c=[box(xs_[0],2,W_,17,'First-contact\nfeatures','symptoms, signs,\ncomorbidities,\nage, onset delay'),
   box(xs_[1],2,W_,17,'Calibrated\nclassifier','LightGBM, K = 3,\nbias-corrected\ntemperature scaling',fc=G),
   box(xs_[2],2,W_,17,'Prior\ncorrection','Bayes re-weighting\nwith the weekly\nmix estimate',fc=G),
   box(xs_[3],2,W_,17,'Conformal\nrisk control','rolling class-2 pool,\nmiss rate of\nhospital care ≤ α',fc=G),
   box(xs_[4],2,W_,17,'Guideline\nengine','WHO/PAHO groups,\nmax(rule, model),\nsafety filter',fc=G),
   box(xs_[5],2,W_,17,'Triage\noutput','Group A home,\nclinical review,\nGroup B/C referral')]
yt_=36.5
arrow((21.4,yt_),(25.6,yt_)); arrow((47.4,yt_),(51.6,yt_)); ax.text(49.5,yt_+1.0,'Δ',fontsize=6.6,ha='center',va='bottom')
arrow((78.6,yt_),(73.4,yt_),ls=(0,(3,2))); ax.text(76,yt_+1.0,'lagged mix',fontsize=6.5,ha='center',va='bottom')
for a_,b_ in zip(c[:-1],c[1:]): arrow((a_[0]+a_[2]+0.3,10.5),(b_[0]-0.3,10.5))
p_from=(58,28.6); p_to=(c[2][0]+c[2][2]*0.6,19.4); arrow(p_from,p_to)
ax.text(54.0,23.4,'weekly mix $\\hat{\\pi}_t$',fontsize=6.6,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=0.5))
q_from=(85,28.6); q_to=(c[3][0]+c[3][2]*0.7,19.4); arrow(q_from,q_to,ls=(0,(3,2)))
ax.text(81.2,23.4,'class-2 cases',fontsize=6.5,ha='left',va='center',bbox=dict(fc='white',ec='none',pad=0.5))
ax.text(100,0.2,'dashed arrows: labels available only after case closure',fontsize=6.3,ha='right',va='bottom',color='#555555')
# Shows: PREVAIL architecture schematic: forecaster and delayed labels feed a surveillance-anchored prior map (top); the patient branch applies calibrated classification, prior correction, rolling conformal risk control and the guideline engine (bottom).
# Changed: redrawn for the final design (surveillance-anchored prior, rolling conformal pool).
# Methods:
# 1. Schematic only; no data plotted.
# 2. Solid arrows carry information available at triage time; dashed arrows carry labels that exist only after case closure (at least L weeks).
fig.savefig('figs/fig1_architecture.png',dpi=400); check_figure(fig,'figs/fig1_architecture.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 54 · run_an8y0krq01s69gb7amy78605ms · succeeded ────────────────────────────────────────────
fig=plt.figure(figsize=(7.2,3.5)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-0.5,100.5); ax.set_ylim(-0.5,49); ax.axis('off')
ax.text(0,47.6,'Population level (municipality–week)',fontsize=7,style='italic',ha='left',va='center')
ax.text(0,22.4,'Patient level (first contact in week t)',fontsize=7,style='italic',ha='left',va='center')
ax.plot([0,100],[24.6,24.6],color='#8a8a8a',lw=0.6,ls=(0,(2,2)))
b1=box(0,29,21,15,'Surveillance\ninputs','cases, climate,\nNDVI, LST, ENSO')
b2=box(26,29,21,15,'Quantile\nforecaster','LightGBM, 9 quantiles,\nhorizon h = 1 week',fc=G)
b3=box(52,29,21,15,'Surveillance-anchored\nprior map','log-ratio inputs,\nlevel-free growth Δ',fc=G)
b4=box(79,29,21,15,'Delayed label\nstream','cases closed after\nL = 8 weeks')
c=[box(xs_[0],2,W_,17,'First-contact\nfeatures','symptoms, signs,\ncomorbidities,\nage, onset delay'),
   box(xs_[1],2,W_,17,'Calibrated\nclassifier','LightGBM, K = 3,\nbias-corrected\ntemperature scaling',fc=G),
   box(xs_[2],2,W_,17,'Prior\ncorrection','Bayes re-weighting\nwith the weekly\nmix estimate',fc=G),
   box(xs_[3],2,W_,17,'Conformal\nrisk control','rolling class-2 pool,\nmiss rate of\nhospital care ≤ α',fc=G),
   box(xs_[4],2,W_,17,'Guideline\nengine','WHO/PAHO groups,\nmax(rule, model),\nsafety filter',fc=G),
   box(xs_[5],2,W_,17,'Triage\noutput','Group A home,\nclinical review,\nGroup B/C referral')]
arrow((21.4,yt_),(25.6,yt_)); arrow((47.4,yt_),(51.6,yt_)); ax.text(49.5,yt_+1.0,'Δ',fontsize=6.6,ha='center',va='bottom')
arrow((78.6,yt_),(73.4,yt_),ls=(0,(3,2))); ax.text(76,yt_+1.0,'lagged\nmix',fontsize=6.2,ha='center',va='bottom',linespacing=1.0)
for a_,b_ in zip(c[:-1],c[1:]): arrow((a_[0]+a_[2]+0.3,10.5),(b_[0]-0.3,10.5))
arrow((58,28.6),(c[2][0]+c[2][2]*0.6,19.4)); ax.text(48.8,23.4,'weekly mix $\\hat{\\pi}_t$',fontsize=6.6,ha='right',va='center')
arrow((85,28.6),(c[3][0]+c[3][2]*0.7,19.4),ls=(0,(3,2))); ax.text(82.0,23.4,'class-2 cases',fontsize=6.5,ha='left',va='center')
ax.text(100,0.2,'dashed arrows: labels available only after case closure',fontsize=6.3,ha='right',va='bottom',color='#555555')
# Shows: PREVAIL architecture schematic: forecaster and delayed labels feed a surveillance-anchored prior map (top); the patient branch applies calibrated classification, prior correction, rolling conformal risk control and the guideline engine (bottom).
# Changed: arrow labels moved clear of box edges and arrows.
# Methods:
# 1. Schematic only; no data plotted.
# 2. Solid arrows carry information available at triage time; dashed arrows carry labels that exist only after case closure (at least L weeks).
fig.savefig('figs/fig1_architecture.png',dpi=400); check_figure(fig,'figs/fig1_architecture.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 55 · run_bbkb0r4kny5jfq4rx08grgf5m3 · succeeded ────────────────────────────────────────────
core=['Source','Lagged labels (no map)','BBSE','MLLS-EM','w/o delayed labels','PREVAIL','Oracle']
g=R[R.method.isin(core)].groupby(['method','year'])[['NLL','Brier','ECE0','ECE2','AUROC','Eprior']].mean()
print(g.round(4).to_string())
sd=R[R.method.isin(core)&(R.year=='pooled')].groupby('method')[['NLL','Brier','ECE0','ECE2','AUROC']].std()
print(sd.round(4).to_string())
abl=['PREVAIL','w/o forecast growth','with incidence level','w/o delayed labels','Lagged labels (no map)','MAP-EM fusion (κ0=640)','MAP-EM fusion (κ0=160)','w/o BCTS']
ga=R[R.method.isin(abl)&(R.year=='pooled')].groupby('method')[['NLL','Brier','ECE0','ECE2','AUROC','Eprior']].agg(['mean','std'])
print(ga.round(4).to_string())
print('pi_s seeds', [setup(('lgbm',s))['pi_s'].round(3) for s in range(2)], 'T,b', round(S0['T'],3), S0['b'].round(3))
print('sap coefficients'); d=P[trn].join(W0,on='wk'); X=gfeat2(d,SPEC); ok=np.isfinite(X).all(1); mm=LogisticRegression(max_iter=3000).fit(X[ok],d.y[ok]); print(mm.coef_.round(3), mm.intercept_.round(3))
print('fallback weeks in test (no labels in window):', int((lag0.loc[Tt.wk.unique()].round(4)==S0['pi_s'].round(4)).all(1).sum()))

# ── cell 56 · run_jb5tpw0hqa0pxns9dr9cx7degk · succeeded ────────────────────────────────────────────
print(CRC.pivot_table(index=['pool','alpha'],columns='year',values='miss').round(3).to_string())
print(CRC[CRC.year=='pooled'][['pool','alpha','miss','home','escalate']].round(3).to_string())

# ── cell 57 · run_9zs172yqgmn7z7xpcemn7g7eaj · succeeded ────────────────────────────────────────────
print([k for k in ('o','Tt','wks_t','tpw','weekly_nll','SELk','CRC','run_seed','PE') if k in globals()])
import os; print(sorted(os.listdir('/home/claude/code')))

# ── cell 58 · run_d7mawb686yyk39w0c4rqscytms · failed — left out: it did not succeed, so a re-run skips it ──

# ── cell 59 · run_0kkawwhbnf8xt2wam2rvbygeqa · succeeded ────────────────────────────────────────────
print(type(o), list(o.keys())[:12]); m0=list(o.keys())[0]; print(o[m0].keys() if hasattr(o[m0],'keys') else type(o[m0]))
print(Tt.columns.tolist()[:25], len(Tt))
import subprocess; print(subprocess.run(['grep','-n','def weekly_nll','-A12','/home/claude/code/prevail_run_all.py'],capture_output=True,text=True).stdout)

# ── cell 60 · run_v9pgk9rr76ebx24gh5jcvkjm09 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import numpy as np, pandas as pd
    yt=Tt.cls.values.astype(int)
    def wnll(p):
        ll=-np.log(np.clip(p[np.arange(len(p)),yt],1e-12,1)); return pd.Series(ll).groupby(Tt.wk.values).mean()
    W=pd.DataFrame({m:wnll(o[m]['p']) for m in ['Source','Lagged labels (no map)','PREVAIL','Oracle']})
except Exception:
    __import__("builtins").print("cell 60 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 61 · run_eyg132r4bcddvmsntqa4vrqjgg · succeeded ────────────────────────────────────────────
print([c for c in Tt.columns if c in ('y','label','target','tri','cls3','yk')], Tt.columns.tolist()[25:]); print(Tt.cls.value_counts().head())

# ── cell 62 · run_e5fwgyhp6bjcvmzhew5xvz49n2 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    yt=Tt.y.values.astype(int)
    W=pd.DataFrame({m:wnll(o[m]['p']) for m in ['Source','Lagged labels (no map)','PREVAIL','Oracle']})
    G=W.sub(W['Oracle'],axis=0).drop(columns='Oracle'); G['n']=n.values; G['year']=yr.values
except Exception:
    __import__("builtins").print("cell 62 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 63 · run_1s5vsga5mp692q1k8qe20mjczp · succeeded ────────────────────────────────────────────
nw=pd.Series(1,index=range(len(Tt))).groupby(Tt.wk.values).sum()
yrw=pd.Series(Tt.year.values).groupby(Tt.wk.values).first()
W=pd.DataFrame({m:wnll(o[m]['p']) for m in ['Source','Lagged labels (no map)','PREVAIL','Oracle']})
G=W.sub(W['Oracle'],axis=0).drop(columns='Oracle'); G['n']=nw.values; G['year']=yrw.values
G['disc']=pd.Series((yt==0).astype(float)).groupby(Tt.wk.values).mean().values
cols=['Source','Lagged labels (no map)','PREVAIL']
for y_ in (2022,2024,2025):
    g=G[G.year==y_]; print(y_, {c: round(np.average(g[c],weights=g.n),4) for c in cols}, 'weeks',len(g),'patients',g.n.sum())
print('pooled',{c: round(np.average(G[c],weights=G.n),4) for c in cols})
gg=G[(G.year==2024)&(G.n>=300)]; print('2024 weeks n>=300:',len(gg),'patients',gg.n.sum(),{c: round(np.average(gg[c],weights=gg.n),4) for c in cols}, 'disc share',round(np.average(gg.disc,weights=gg.n),3))
print('peak week', G.n.idxmax(), G.n.max())
tot=((G.Source-G.PREVAIL)*G.n).sum(); print('share of gain from 2024', round(((G.Source-G.PREVAIL)*G.n)[G.year==2024].sum()/tot,3))
print('weeks where PREVAIL gap < delayed gap', (G.PREVAIL<G['Lagged labels (no map)']).sum(), 'of', len(G))

# ── cell 64 · run_rw8067s6tdht1ex5k1qrgecs6d · succeeded ────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt, matplotlib.dates as mdates
apply_figure_style(sizes=(8,7,6))
Gi=G.copy(); Gi.index=pd.DatetimeIndex(Gi.index)
def roll(c):  # 4-week patient-weighted moving mean within each year
    out=[]
    for y_,g in Gi.groupby('year'):
        num=(g[c]*g.n).rolling(4,min_periods=1).sum(); den=g.n.rolling(4,min_periods=1).sum(); out.append(num/den)
    return pd.concat(out)
sty={'Source':dict(color='#8c8c8c',lw=0.9,ls=(0,(4,1.5)),label='Source (no correction)'),
     'Lagged labels (no map)':dict(color='#4d4d4d',lw=0.9,ls=(0,(1,1)),label='Delayed labels'),
     'PREVAIL':dict(color='black',lw=1.2,label='PREVAIL')}
fig,axs=plt.subplots(2,3,figsize=(7.2,3.0),sharey='row',gridspec_kw=dict(height_ratios=[2.2,1],hspace=0.18,wspace=0.06))
for c_,y_ in enumerate((2022,2024,2025)):
    ax=axs[0,c_]; g=Gi[Gi.year==y_]
    for m,s in sty.items(): ax.plot(g.index,roll(m)[g.index],**s)
    ax.axhline(0,color='#bdbdbd',lw=0.6)
    ax.set_title(str(y_),loc='left'); ax.set_xticklabels([])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12]))
    ax.set_xlim(g.index.min()-pd.Timedelta(days=5),g.index.max()+pd.Timedelta(days=5))
    b=axs[1,c_]; b.bar(g.index,g.n,width=5,color='#bdbdbd',edgecolor='none')
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12])); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    b.set_xlim(ax.get_xlim())
axs[0,0].set_ylabel('NLL gap to oracle'); axs[1,0].set_ylabel('Patients\nper week')
axs[0,0].set_ylim(-0.02,0.62); axs[1,0].set_ylim(0,760)
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.07),ncol=3,frameon=False,fontsize=7,handlelength=2.4)
panel_letter(axs[0,0],'a',dx=-0.30); panel_letter(axs[1,0],'b',dx=-0.30)
# Shows: Weekly NLL gap to the oracle prior over the three test years (a) with weekly patient counts (b); source gap peaks in the 2024 surge while delayed labels and PREVAIL stay low. Patient-weighted gap: source 0.216, delayed 0.066, PREVAIL 0.057.
# Methods:
# 1. Test patients of 2022, 2024 and 2025, LightGBM classifier seed 0, forecast horizon one week; weeks are notification weeks.
# 2. For each week, mean log-loss of each method minus that of the oracle prior (true weekly class mix).
# 3. Lines are 4-week patient-weighted moving means within each year; bars are patients per week.
fig.savefig('figs/fig9_weekly_gap.png',dpi=400); check_figure(fig,'figs/fig9_weekly_gap.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 65 · run_8r0nptd8mgdqv8kegba2xvfqn1 · succeeded ────────────────────────────────────────────
mx=max(roll(m).max() for m in sty); print(round(mx,3))
first2024=Gi[Gi.year==2024].head(9)[['PREVAIL','Source','n']].round(3); print(first2024)
fig,axs=plt.subplots(2,3,figsize=(7.2,3.0),sharey='row',gridspec_kw=dict(height_ratios=[2.2,1],hspace=0.18,wspace=0.06))
for c_,y_ in enumerate((2022,2024,2025)):
    ax=axs[0,c_]; g=Gi[Gi.year==y_]
    for m,s in sty.items(): ax.plot(g.index,roll(m)[g.index],**s)
    ax.axhline(0,color='#bdbdbd',lw=0.6)
    ax.set_title(str(y_),loc='left'); ax.set_xticklabels([])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12]))
    ax.set_xlim(g.index.min()-pd.Timedelta(days=5),g.index.max()+pd.Timedelta(days=5))
    b=axs[1,c_]; b.bar(g.index,g.n,width=5,color='#bdbdbd',edgecolor='none')
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12])); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    b.set_xlim(ax.get_xlim())
axs[0,1].annotate('no labels from 2023:\nsource prior used',xy=(Gi[Gi.year==2024].index[3],0.62),xytext=(pd.Timestamp('2024-05-01'),1.05),fontsize=6,color='#555555',
                  arrowprops=dict(arrowstyle='-',color='#8c8c8c',lw=0.6))
axs[0,0].set_ylabel('NLL gap to oracle'); axs[1,0].set_ylabel('Patients\nper week')
axs[0,0].set_ylim(-0.03,mx*1.06); axs[1,0].set_ylim(0,760)
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.07),ncol=3,frameon=False,fontsize=7,handlelength=2.4)
panel_letter(axs[0,0],'a',dx=-0.30); panel_letter(axs[1,0],'b',dx=-0.30)
# Shows: Weekly NLL gap to the oracle prior over the three test years (a) with weekly patient counts (b); source gap stays high through the 2024 surge while delayed labels and PREVAIL stay low after the first weeks. Patient-weighted gap: source 0.216, delayed 0.066, PREVAIL 0.057.
# Changed: y axis widened so no line is clipped; note on the early-2024 weeks without labels.
# Methods:
# 1. Test patients of 2022, 2024 and 2025, LightGBM classifier seed 0, forecast horizon one week; weeks are notification weeks.
# 2. For each week, mean log-loss of each method minus that of the oracle prior (true weekly class mix).
# 3. Lines are 4-week patient-weighted moving means within each year; bars are patients per week.
fig.savefig('figs/fig9_weekly_gap.png',dpi=400); check_figure(fig,'figs/fig9_weekly_gap.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 66 · run_hzk8bztpxnkn87eky4t6cfn5j6 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import lightgbm as lgb, sys
    cands={k:v for k,v in globals().items() if isinstance(v,(lgb.LGBMClassifier,lgb.LGBMRegressor))}
    for k,v in cands.items(): print(k, {p:v.get_params()[p] for p in ['n_estimators','learning_rate','num_leaves','min_child_samples','reg_lambda','subsample','colsample_bytree','subsample_freq','objective','alpha']})
except Exception:
    __import__("builtins").print("cell 66 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 67 · run_hc8cvmw3v6mtncq2shrc8p8m73 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    keys=['n_estimators','learning_rate','num_leaves','min_child_samples','reg_lambda','subsample','colsample_bytree','subsample_freq','objective']
    for k,v in globals().items():
        if isinstance(v,(lgb.LGBMClassifier,lgb.LGBMRegressor)): print(k,{p:v.get_params().get(p) for p in keys})
        elif isinstance(v,(dict,list)) and v:
            vals=list(v.values()) if isinstance(v,dict) else v
            if isinstance(vals[0],(lgb.LGBMClassifier,lgb.LGBMRegressor)): print('coll',k,len(vals),{p:vals[0].get_params().get(p) for p in keys})
except Exception:
    __import__("builtins").print("cell 67 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 68 · run_46rd731f5rfb2hqwdv53363tzn · succeeded ────────────────────────────────────────────
import sklearn, statsmodels
_g=dict(globals())
for k,v in _g.items():
    if isinstance(v,(lgb.LGBMClassifier,lgb.LGBMRegressor)): print(k,{p:v.get_params().get(p) for p in keys})
    elif isinstance(v,(dict,list)) and v:
        vals=list(v.values()) if isinstance(v,dict) else v
        if isinstance(vals[0],(lgb.LGBMClassifier,lgb.LGBMRegressor)): print('coll',k,len(vals),{p:vals[0].get_params().get(p) for p in keys})
print(sys.version.split()[0], lgb.__version__, sklearn.__version__, statsmodels.__version__)
print([k for k in _g if 'param' in k.lower() or (k.isupper() and len(k)<12)][:50])

# ── cell 69 · run_v1sqwbwpwhbxdcd31wrpc02m43 · succeeded ────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
for k,v in _g.items():
    if isinstance(v,LogisticRegression): print(k, getattr(v,'feature_names_in_',None), v.coef_.round(3).tolist(), v.intercept_.round(3).tolist(), v.C)
    elif isinstance(v,dict) and v and isinstance(list(v.values())[0],LogisticRegression):
        for kk,vv in v.items(): print(k,kk,getattr(vv,'feature_names_in_',None), vv.coef_.round(3).tolist())
import subprocess; print(subprocess.run(['grep','-n','def fit_prior_map','-A14','/home/claude/code/prevail_experiments.py'],capture_output=True,text=True).stdout)

# ── cell 70 · run_x8y3xe6288c1eq4hdykcfrz9a4 · succeeded ────────────────────────────────────────────
c=pd.read_parquet(os.environ['CS_WORKDIR']+'/.cache/cohort2.parquet')
cal=c[c.year.isin([2020,2021])]; print(len(cal), cal.y.value_counts(normalize=True).sort_index().round(4).tolist(), (cal.y==2).sum())

# ── cell 71 · run_04wpnjs62kz1px9rfzper8tx84 · succeeded ────────────────────────────────────────────
apply_figure_style(sizes=(8,7,6))
fig,axs=plt.subplots(2,3,figsize=(7.2,3.0),sharey='row',gridspec_kw=dict(height_ratios=[2.2,1],hspace=0.18,wspace=0.06))
for c_,y_ in enumerate((2022,2024,2025)):
    ax=axs[0,c_]; g=Gi[Gi.year==y_]
    for m,s in sty.items(): ax.plot(g.index,roll(m)[g.index],**s)
    ax.axhline(0,color='#bdbdbd',lw=0.6)
    ax.set_title(str(y_),loc='left'); ax.set_xticklabels([])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12]))
    ax.set_xlim(g.index.min()-pd.Timedelta(days=5),g.index.max()+pd.Timedelta(days=5))
    b=axs[1,c_]; b.bar(g.index,g.n,width=5,color='#bdbdbd',edgecolor='none')
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,6,9,12])); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    b.set_xlim(ax.get_xlim())
axs[0,1].annotate('no 2023 labels: delayed mix\nreplaced by source mix',xy=(Gi[Gi.year==2024].index[3],0.62),xytext=(pd.Timestamp('2024-05-01'),1.02),fontsize=6,color='#555555',
                  arrowprops=dict(arrowstyle='-',color='#8c8c8c',lw=0.6))
axs[0,0].set_ylabel('NLL gap to oracle'); axs[1,0].set_ylabel('Patients\nper week')
axs[0,0].set_ylim(-0.03,mx*1.06); axs[1,0].set_ylim(0,760)
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.07),ncol=3,frameon=False,fontsize=7,handlelength=2.4)
panel_letter(axs[0,0],'a',dx=-0.30); panel_letter(axs[1,0],'b',dx=-0.30)
# Shows: Weekly NLL gap to the oracle prior over the three test years (a) with weekly patient counts (b); source gap stays high through the 2024 surge while delayed labels and PREVAIL stay low after the first weeks. Patient-weighted gap: source 0.216, delayed 0.066, PREVAIL 0.057.
# Changed: annotation now says the delayed mix was replaced by the source mix in early 2024.
# Methods:
# 1. Test patients of 2022, 2024 and 2025, LightGBM classifier seed 0, forecast horizon one week; weeks are notification weeks.
# 2. For each week, mean log-loss of each method minus that of the oracle prior (true weekly class mix).
# 3. Lines are 4-week patient-weighted moving means within each year; bars are patients per week.
fig.savefig('figs/fig9_weekly_gap.png',dpi=400); check_figure(fig,'figs/fig9_weekly_gap.png',final_width_in=7.15,min_pt=6); plt.close(fig)

# ── cell 72 · run_0gk3955kv5942tfwf1x4br4yyw · succeeded ────────────────────────────────────────────
print(box.__code__.co_varnames[:box.__code__.co_argcount], box.__defaults__, arrow.__code__.co_varnames[:arrow.__code__.co_argcount], arrow.__defaults__, G)
print(box.__code__.co_consts)

# ── cell 73 · run_wc44zs4ee5afqyqp2g7bj1bs83 · succeeded ────────────────────────────────────────────
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
apply_figure_style()
GREY='#e8e8e8'
fig=plt.figure(figsize=(5.0,4.7)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-0.5,100.5); ax.set_ylim(-6,88); ax.axis('off')
def bx(x,y,w,h,title,sub,fc='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=1.0',fc=fc,ec='black',lw=0.9))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=7,fontweight='bold',linespacing=1.1)
    ax.text(x+w/2,y+1.8,sub,ha='center',va='bottom',fontsize=6.5,linespacing=1.25)
    return (x,y,w,h)
def arr(pts,ls='-'):
    for a,b in zip(pts[:-2],pts[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color='black',lw=0.8,ls=ls,solid_capstyle='butt')
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=7,color='black',lw=0.8,ls=ls,shrinkA=0,shrinkB=0))
X=[4,37,70]; Wb=26
ax.text(4,85,'Population level (municipality–week)',fontsize=7,style='italic',ha='left',va='center')
s1=bx(X[0],66,Wb,14,'Surveillance\ninputs','cases, climate,\nNDVI, LST, ENSO')
s2=bx(X[1],66,Wb,14,'Quantile\nforecaster','LightGBM, 9 quantiles,\nhorizon h = 1 week',fc=GREY)
s3=bx(X[2],66,Wb,14,'Surveillance-\nanchored prior map','log-ratio inputs,\nlevel-free growth Δ',fc=GREY)
d1=bx(X[0],46,Wb,14,'Delayed label\nstream','cases closed after\nL = 8 weeks')
ax.plot([0,100],[43,43],color='#8a8a8a',lw=0.6,ls=(0,(2,2)))
ax.text(4,41,'Patient level (first contact in week t)',fontsize=7,style='italic',ha='left',va='center')
p1=bx(X[0],22,Wb,16,'First-contact\nfeatures','symptoms, signs,\ncomorbidities,\nage, onset delay')
p2=bx(X[1],22,Wb,16,'Calibrated\nclassifier','LightGBM, K = 3,\nbias-corrected\ntemperature scaling',fc=GREY)
p3=bx(X[2],22,Wb,16,'Prior\ncorrection','Bayes re-weighting\nwith the weekly\nmix estimate',fc=GREY)
q1=bx(X[0],0,Wb,16,'Conformal\nrisk control','rolling class-2 pool,\nmiss rate of\nhospital care ≤ α',fc=GREY)
q2=bx(X[1],0,Wb,16,'Guideline\nengine','WHO/PAHO groups,\nmax(rule, model),\nsafety filter',fc=GREY)
q3=bx(X[2],0,Wb,16,'Triage\noutput','Group A home,\nclinical review,\nGroup B/C referral')
yt=73; arr([(30.4,yt),(36.6,yt)]); arr([(63.4,yt),(69.6,yt)]); ax.text(66.5,yt+0.8,'Δ',fontsize=6.6,ha='center',va='bottom')
# delayed labels -> prior map (dashed)
arr([(30.4,53),(78,53),(78,65.6)],ls=(0,(3,2))); ax.text(54,53.8,'lagged mix',fontsize=6.3,ha='center',va='bottom')
# prior map -> prior correction (solid)
arr([(90,65.6),(90,38.4)]); ax.text(91.2,52,'weekly\nmix $\\hat{\\pi}_t$',fontsize=6.5,ha='left',va='center',linespacing=1.1)
# patient row 1
arr([(30.4,30),(36.6,30)]); arr([(63.4,30),(69.6,30)])
# prior correction -> CRC (snake)
arr([(83,21.6),(83,19),(17,19),(17,16.4)])
# delayed labels -> CRC (dashed, left lane)
arr([(3.6,50),(1.2,50),(1.2,8),(3.6,8)],ls=(0,(3,2))); ax.text(2.4,46.6-3.2,'',fontsize=6)
ax.text(5.0,20.6,'class-2 cases',fontsize=6.3,ha='left',va='bottom',color='black')
# patient row 2
arr([(30.4,8),(36.6,8)]); arr([(63.4,8),(69.6,8)])
ax.text(100,-4.5,'dashed arrows: labels available only after case closure',fontsize=6.3,ha='right',va='bottom',color='#555555')
# Shows: PREVAIL architecture schematic at 5 in width: forecaster and delayed labels feed a surveillance-anchored prior map (top); the patient branch applies calibrated classification, prior correction, rolling conformal risk control and the guideline engine (bottom, snake order).
# Methods:
# 1. Schematic only; no data plotted. Same boxes, labels and connections as the full-width version, rearranged for a 5 in text block.
# 2. Solid arrows carry information available at triage time; dashed arrows carry labels that exist only after case closure (at least L weeks).
fig.savefig('figs/fig1_architecture_5in.png',dpi=400); check_figure(fig,'figs/fig1_architecture_5in.png',final_width_in=5.0,min_pt=6); plt.close(fig)

# ── cell 74 · run_d4wy4t1jeekg0sttzw916zm19e · succeeded ────────────────────────────────────────────
fig=plt.figure(figsize=(5.0,4.7)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(-0.5,100.5); ax.set_ylim(-6,88); ax.axis('off')
ax.text(4,85,'Population level (municipality–week)',fontsize=7,style='italic',ha='left',va='center')
bx(X[0],66,Wb,14,'Surveillance\ninputs','cases, climate,\nNDVI, LST, ENSO')
bx(X[1],66,Wb,14,'Quantile\nforecaster','LightGBM, 9 quantiles,\nhorizon h = 1 week',fc=GREY)
bx(X[2],66,Wb,14,'Surveillance-\nanchored prior map','log-ratio inputs,\nlevel-free growth Δ',fc=GREY)
bx(X[0],46,Wb,14,'Delayed label\nstream','cases closed after\nL = 8 weeks')
ax.plot([0,100],[43,43],color='#8a8a8a',lw=0.6,ls=(0,(2,2)))
ax.text(4,41,'Patient level (first contact in week t)',fontsize=7,style='italic',ha='left',va='center')
bx(X[0],22,Wb,16,'First-contact\nfeatures','symptoms, signs,\ncomorbidities,\nage, onset delay')
bx(X[1],22,Wb,16,'Calibrated\nclassifier','LightGBM, K = 3,\nbias-corrected\ntemperature scaling',fc=GREY)
bx(X[2],22,Wb,16,'Prior\ncorrection','Bayes re-weighting\nwith the weekly\nmix estimate',fc=GREY)
bx(X[0],0,Wb,16,'Conformal\nrisk control','rolling class-2 pool,\nmiss rate of\nhospital care ≤ α',fc=GREY)
bx(X[1],0,Wb,16,'Guideline\nengine','WHO/PAHO groups,\nmax(rule, model),\nsafety filter',fc=GREY)
bx(X[2],0,Wb,16,'Triage\noutput','Group A home,\nclinical review,\nGroup B/C referral')
arr([(30.4,yt),(36.6,yt)]); arr([(63.4,yt),(69.6,yt)]); ax.text(66.5,yt+0.8,'Δ',fontsize=6.6,ha='center',va='bottom')
arr([(30.4,53),(78,53),(78,65.6)],ls=(0,(3,2))); ax.text(54,53.8,'lagged mix',fontsize=6.3,ha='center',va='bottom')
arr([(90,65.6),(90,38.4)]); ax.text(91.2,52,'weekly\nmix $\\hat{\\pi}_t$',fontsize=6.5,ha='left',va='center',linespacing=1.1)
arr([(30.4,30),(36.6,30)]); arr([(63.4,30),(69.6,30)])
arr([(83,21.6),(83,19),(17,19),(17,16.4)])
arr([(3.6,50),(1.2,50),(1.2,8),(3.6,8)],ls=(0,(3,2)))
ax.text(2.6,19,'class-2 cases',fontsize=6.3,ha='left',va='center')
arr([(30.4,8),(36.6,8)]); arr([(63.4,8),(69.6,8)])
ax.text(100,-4.5,'dashed arrows: labels available only after case closure',fontsize=6.3,ha='right',va='bottom',color='#555555')
# Shows: PREVAIL architecture schematic at 5 in width: forecaster and delayed labels feed a surveillance-anchored prior map (top); the patient branch applies calibrated classification, prior correction, rolling conformal risk control and the guideline engine (bottom, snake order).
# Changed: 'class-2 cases' label moved off the box edge, into the gap between the two patient rows.
# Methods:
# 1. Schematic only; no data plotted. Same boxes, labels and connections as the full-width version, rearranged for a 5 in text block.
# 2. Solid arrows carry information available at triage time; dashed arrows carry labels that exist only after case closure (at least L weeks).
fig.savefig('figs/fig1_architecture_5in.png',dpi=400); check_figure(fig,'figs/fig1_architecture_5in.png',final_width_in=5.0,min_pt=6); plt.close(fig)

# ── cell 75 · run_zdvq4t39qdd5fmd18hfz9e6dx7 · succeeded ────────────────────────────────────────────
print([k for k in ('rec','ft','sh','yrs','xpos','styles','meth','labels') if k in globals()])

# ── cell 76 · run_6snrwaj2yetb2146q8kkytwgcv · succeeded ────────────────────────────────────────────
apply_figure_style(sizes=(8,7,6))
fig,axs=plt.subplots(2,1,figsize=(5.0,4.4),gridspec_kw=dict(height_ratios=[1.25,1],hspace=0.55))
ax=axs[0]
ax.plot(rec.index,rec.casos,color='black',lw=0.8,label='Notified cases')
for yr in (2022,2023,2024,2025):
    g=ft[ft.index.year==yr]
    ax.fill_between(g.index,np.expm1(g['q0.025']).clip(0),np.expm1(g['q0.975']),color='#bdbdbd',lw=0,label='95% forecast interval' if yr==2022 else None)
    ax.plot(g.index,np.expm1(g['q0.5']),color='black',lw=0.8,ls=(0,(3,1.5)),label='Forecast median (h = 1)' if yr==2022 else None)
ax.axvspan(pd.Timestamp('2022-01-01'),pd.Timestamp('2025-12-31'),color='#f2f2f2',zorder=-5,lw=0)
ax.text(pd.Timestamp('2023-12-25'),rec.casos.max()*0.97,'test period',ha='center',va='top',fontsize=7,color='#555555')
ax.set_ylabel('Weekly notified cases'); ax.set_xlabel('Notification week')
ax.set_title('Recife notifications and out-of-sample forecasts',loc='left')
ax.legend(loc='upper center',bbox_to_anchor=(0.43,0.93),fontsize=7,frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax.margins(x=0.01)
ax=axs[1]; bottom=np.zeros(len(yrs)); hs=[]
for k,(fc,hat,lab) in enumerate(styles):
    v=sh[k].fillna(0).values
    hs.append(ax.bar(xpos,v,bottom=bottom,color=fc,edgecolor='black',lw=0.5,width=0.62,label=lab)); bottom+=v
ax.text(7,0.5,'n.d.',ha='center',va='center',fontsize=7,rotation=90,color='#555555')
ax.set_xticks(xpos); ax.set_xticklabels([str(y_) for y_ in yrs]); ax.set_xlabel('Year')
ax.set_ylabel('Share of closed\nnotifications'); ax.set_ylim(0,1.0); ax.set_title('Yearly triage-class mix',loc='left')
ax.legend(handles=hs,loc='upper center',bbox_to_anchor=(0.5,-0.32),ncol=3,fontsize=7,frameon=False,handlelength=1.2,columnspacing=0.8)
panel_letter(axs[0],'a',dx=-0.12); panel_letter(axs[1],'b',dx=-0.12)
# Shows: Data overview at 5 in width: (a) line plot of Recife weekly notified cases 2016–2025 with h=1 forecast median and 95% interval over the 2022–2025 test period; (b) stacked bars of yearly class shares; discarded share ranges 0.295–0.753.
# Methods:
# 1. Weekly notified dengue cases for Recife from the nationwide multimodal municipal dataset (duplicated year-end weeks removed).
# 2. Forecasts are out of sample: quantile LightGBM refitted each year on all Pernambuco municipalities before that year, origin one week earlier.
# 3. Band is the 2.5–97.5% forecast quantiles; dashed line the median.
# 4. Panel b: share of each triage class among closed Recife notifications per year; 2023 file absent (n.d.).
fig.savefig('figs/fig2_data_5in.png',dpi=400); check_figure(fig,'figs/fig2_data_5in.png',final_width_in=5.0,min_pt=6); plt.close(fig)

# ── cell 77 · run_4m86mn5a5g725pmk55d4ezp876 · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(2,3,figsize=(5.0,3.7),sharey='row',gridspec_kw=dict(wspace=0.07,hspace=0.45))
for r,(k,ttl) in enumerate([(0,'Share discarded'),(2,'Share hospital-\nlevel care')]):
    for c,yr in enumerate((2022,2024,2025)):
        ax=axs[r,c]; ww_=[w for w in wks_t if (Tt.year.values[Tt.wk.values==w][0]==yr)]; x=pd.DatetimeIndex(ww_)
        ax.scatter(x,tpw.loc[ww_,k],s=4,color='black',facecolors='white',lw=0.45,zorder=3,label='Observed (weekly)')
        for m,stl in meth: ax.plot(x,o[m]['pdf'].loc[ww_,k],label=labels[m],**stl)
        if r==0: ax.set_title(str(yr),loc='left')
        ax.set_xlim(pd.Timestamp(f'{yr-1}-12-25'),pd.Timestamp(f'{yr}-12-31'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,7,11])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        if c==0: ax.set_ylabel(ttl)
    axs[r,0].set_ylim(*((-0.005,0.25) if k==2 else (0,1.02)))
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.10),ncol=3,frameon=False,fontsize=7,handlelength=2.4,columnspacing=1.0)
panel_letter(axs[0,0],'a',dx=-0.45); panel_letter(axs[1,0],'b',dx=-0.45)
# Shows: Weekly class-mix tracking in the three test years at 5 in width: points are observed weekly shares, lines are prior estimates (source, MLLS-EM, delayed labels, PREVAIL); top discarded share, bottom hospital-care share.
# Methods:
# 1. Observed share = fraction of closed notifications of each week in each class (labels used for scoring only).
# 2. Source prior = mean calibrated probability on the 2016–2019 validation split; MLLS-EM = EM on the week's unlabelled batch.
# 3. Delayed labels = class mix of cases notified 8–15 weeks earlier; PREVAIL = surveillance-anchored multinomial map of delayed-label log-ratios and forecast growth.
# 4. LightGBM classifier seed 0; forecast horizon one week. MLLS-EM leaves the lower axes in many weeks (clipped on purpose).
fig.savefig('figs/fig3_prior_tracking_5in.png',dpi=400); check_figure(fig,'figs/fig3_prior_tracking_5in.png',final_width_in=5.0,min_pt=6); plt.close(fig)

# ── cell 78 · run_wthvb0gb9nyq2306ff69fx540n · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(2,3,figsize=(5.0,2.9),sharey='row',gridspec_kw=dict(height_ratios=[2.2,1],hspace=0.2,wspace=0.07))
for c_,y_ in enumerate((2022,2024,2025)):
    ax=axs[0,c_]; g=Gi[Gi.year==y_]
    for m,s in sty.items(): ax.plot(g.index,roll(m)[g.index],**s)
    ax.axhline(0,color='#bdbdbd',lw=0.6)
    ax.set_title(str(y_),loc='left'); ax.set_xticklabels([])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,7,11]))
    ax.set_xlim(g.index.min()-pd.Timedelta(days=5),g.index.max()+pd.Timedelta(days=5))
    b=axs[1,c_]; b.bar(g.index,g.n,width=5,color='#bdbdbd',edgecolor='none')
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,7,11])); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    b.set_xlim(ax.get_xlim())
axs[0,1].annotate('no 2023 labels:\ndelayed mix replaced\nby source mix',xy=(Gi[Gi.year==2024].index[3],0.62),xytext=(pd.Timestamp('2024-05-15'),1.0),fontsize=6,color='#555555',va='top',
                  arrowprops=dict(arrowstyle='-',color='#8c8c8c',lw=0.6))
axs[0,0].set_ylabel('NLL gap to oracle'); axs[1,0].set_ylabel('Patients\nper week')
axs[0,0].set_ylim(-0.03,mx*1.06); axs[1,0].set_ylim(0,760)
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.08),ncol=3,frameon=False,fontsize=7,handlelength=2.2,columnspacing=1.0)
panel_letter(axs[0,0],'a',dx=-0.42); panel_letter(axs[1,0],'b',dx=-0.42)
# Shows: Weekly NLL gap to the oracle prior over the three test years at 5 in width (a) with weekly patient counts (b); source gap stays high through the 2024 surge while delayed labels and PREVAIL stay low after the first weeks. Patient-weighted gap: source 0.216, delayed 0.066, PREVAIL 0.057.
# Methods:
# 1. Test patients of 2022, 2024 and 2025, LightGBM classifier seed 0, forecast horizon one week; weeks are notification weeks.
# 2. For each week, mean log-loss of each method minus that of the oracle prior (true weekly class mix).
# 3. Lines are 4-week patient-weighted moving means within each year; bars are patients per week.
fig.savefig('figs/fig9_weekly_gap_5in.png',dpi=400); check_figure(fig,'figs/fig9_weekly_gap_5in.png',final_width_in=5.0,min_pt=6); plt.close(fig)

# ── cell 79 · run_dtka8pfmarw6trx7x34szk8y0g · succeeded ────────────────────────────────────────────
fig,axs=plt.subplots(2,3,figsize=(5.0,2.9),sharey='row',gridspec_kw=dict(height_ratios=[2.2,1],hspace=0.2,wspace=0.07))
for c_,y_ in enumerate((2022,2024,2025)):
    ax=axs[0,c_]; g=Gi[Gi.year==y_]
    for m,s in sty.items(): ax.plot(g.index,roll(m)[g.index],**s)
    ax.axhline(0,color='#bdbdbd',lw=0.6)
    ax.set_title(str(y_),loc='left'); ax.set_xticklabels([])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,7,11]))
    ax.set_xlim(g.index.min()-pd.Timedelta(days=5),g.index.max()+pd.Timedelta(days=5))
    b=axs[1,c_]; b.bar(g.index,g.n,width=5,color='#bdbdbd',edgecolor='none')
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3,7,11])); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    b.set_xlim(ax.get_xlim())
axs[0,1].annotate('no 2023 labels:\ndelayed mix\nreplaced by\nsource mix',xy=(Gi[Gi.year==2024].index[3],0.62),xytext=(pd.Timestamp('2024-04-20'),1.0),fontsize=6,color='#555555',va='top',
                  arrowprops=dict(arrowstyle='-',color='#8c8c8c',lw=0.6))
axs[0,0].set_ylabel('NLL gap to oracle'); axs[1,0].set_ylabel('Patients\nper week')
axs[0,0].set_ylim(-0.03,mx*1.06); axs[1,0].set_ylim(0,760)
h_,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h_,l_,loc='lower center',bbox_to_anchor=(0.5,-0.08),ncol=3,frameon=False,fontsize=7,handlelength=2.2,columnspacing=1.0)
panel_letter(axs[0,0],'a',dx=-0.42); panel_letter(axs[1,0],'b',dx=-0.42)
# Shows: Weekly NLL gap to the oracle prior over the three test years at 5 in width (a) with weekly patient counts (b); source gap stays high through the 2024 surge while delayed labels and PREVAIL stay low after the first weeks. Patient-weighted gap: source 0.216, delayed 0.066, PREVAIL 0.057.
# Changed: annotation wrapped onto four lines so it stays inside the 2024 panel.
# Methods:
# 1. Test patients of 2022, 2024 and 2025, LightGBM classifier seed 0, forecast horizon one week; weeks are notification weeks.
# 2. For each week, mean log-loss of each method minus that of the oracle prior (true weekly class mix).
# 3. Lines are 4-week patient-weighted moving means within each year; bars are patients per week.
fig.savefig('figs/fig9_weekly_gap_5in.png',dpi=400); check_figure(fig,'figs/fig9_weekly_gap_5in.png',final_width_in=5.0,min_pt=6); plt.close(fig)

