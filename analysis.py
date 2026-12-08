from pathlib import Path
import json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import Ridge
from scipy.stats import norm, chi2
from arch import arch_model
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'; OUT = ROOT / 'outputs'
DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
START='2010-01-01'; END=None
TICKERS=['^NSEI','^INDIAVIX']
raw = yf.download(TICKERS, start=START, end=END, auto_adjust=False, progress=False, threads=False)
if isinstance(raw.columns, pd.MultiIndex):
    close = raw['Close'].copy()
else:
    close = raw[['Close']]
close.columns=[str(c) for c in close.columns]
close = close.dropna(how='all')
close.to_csv(DATA/'yahoo_close_raw.csv')

nifty = close['^NSEI'].dropna(); vix = close['^INDIAVIX'].dropna()
df = pd.concat({'price':nifty, 'vix':vix}, axis=1).dropna()
df['ret'] = np.log(df['price']).diff()
df['absret'] = df['ret'].abs()
df['sqret'] = df['ret']**2
df['lvix'] = np.log(df['vix'])
df['rv5'] = df['sqret'].rolling(5).mean()
df['rv22'] = df['sqret'].rolling(22).mean()
df['rv66'] = df['sqret'].rolling(66).mean()
df = df.dropna().copy()

# Use a fixed 750-observation rolling estimation window.
W=750; alpha=.05; z=norm.ppf(alpha)
rows=[]
last_garch_sig=np.nan
for i in range(W, len(df)-1):
    hist=df.iloc[i-W:i]
    y=df['ret'].iloc[i]
    # Historical simulation: empirical one-day VaR and ES.
    hret=hist['ret'].values
    q=np.quantile(hret, alpha); es=hret[hret<=q].mean()
    rows.append({'date':df.index[i], 'ret':y, 'actual_abs':abs(y), 'actual_sq':y*y,
                 'hist_var':q, 'hist_es':es})
    # EWMA sigma using only information available at time i.
    lam=.94
    ewvar=(lam**np.arange(len(hret)-1,-1,-1)*hret*hret).sum()*(1-lam)/(1-lam**len(hret))
    sig=np.sqrt(ewvar)
    rows[-1].update(ewma_sig=sig, ewma_var=z*sig, ewma_es=-sig*norm.pdf(z)/alpha)
    # GARCH(1,1) with a zero mean, refit every five observations to control runtime.
    if i == W or i % 5 == 0:
        try:
            gm=arch_model(hret*100, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
            fit=gm.fit(disp='off', show_warning=False, options={'maxiter':300})
            last_garch_sig=float(np.sqrt(fit.forecast(horizon=1, reindex=False).variance.iloc[-1,0])/100)
        except Exception:
            last_garch_sig=sig
    rows[-1].update(garch_sig=last_garch_sig, garch_var=z*last_garch_sig, garch_es=-last_garch_sig*norm.pdf(z)/alpha)
    # VIX-augmented rolling HAR-style model for log absolute returns.
    train=df.iloc[i-W:i].copy()
    train['target']=np.log(train['absret'].clip(lower=1e-8)).shift(-1)
    train['lret1']=np.log(train['absret'].clip(lower=1e-8))
    train['lrv5']=np.log(train['rv5'].clip(lower=1e-8))
    train['lrv22']=np.log(train['rv22'].clip(lower=1e-8))
    train['lrv66']=np.log(train['rv66'].clip(lower=1e-8))
    train=train.dropna()
    Xcols=['lret1','lrv5','lrv22','lrv66','lvix']
    xnext=pd.DataFrame([{
        'lret1':np.log(df['absret'].iloc[i]).clip(min=-20),
        'lrv5':np.log(df['rv5'].iloc[i]), 'lrv22':np.log(df['rv22'].iloc[i]),
        'lrv66':np.log(df['rv66'].iloc[i]), 'lvix':df['lvix'].iloc[i]
    }])[Xcols]
    model=Ridge(alpha=1e-3).fit(train[Xcols], train['target'])
    pred=float(model.predict(xnext)[0])
    # E|N(0,sigma^2)| = sigma*sqrt(2/pi); convert absolute-return forecast to sigma.
    # Log-scale forecasts require a smearing correction before returning to levels.
    smear=np.exp(0.5*float(np.var(train['target']-model.predict(train[Xcols]))))
    sig_vix=np.exp(pred)*smear/np.sqrt(2/np.pi)
    rows[-1].update(vix_sig=sig_vix, vix_var=z*sig_vix, vix_es=-sig_vix*norm.pdf(z)/alpha)

res=pd.DataFrame(rows).set_index('date')
res.to_csv(OUT/'forecast_panel.csv')

# Metrics.
def metrics(g, varcol, escol, sigcol):
    r=g['ret']; var=g[varcol]; es=g[escol]; sig=g[sigcol]
    hit=(r<var).astype(int); n=len(r); rate=hit.mean()
    # Kupiec unconditional coverage likelihood-ratio test.
    p=alpha; phat=max(min(rate,1-1e-12),1e-12)
    lr=-2*((n-rate*n)*np.log((1-p)/(1-phat))+rate*n*np.log(p/phat)) if 0<rate<1 else np.nan
    kup_p=1-chi2.cdf(lr,1) if np.isfinite(lr) else np.nan
    tail=r[hit.astype(bool)]
    return pd.Series({'n':n,'violations':int(hit.sum()),'violation_rate':rate,
                      'kupiec_LR':lr,'kupiec_p':kup_p,
                      'mean_return':r.mean(),'rmse_abs':np.sqrt(np.mean((r.abs()-sig*np.sqrt(2/np.pi))**2)),
                      'qlike':np.mean(r*r/(sig*sig)+np.log(sig*sig)),
                      'mean_exceedance':(-tail).mean() if len(tail) else np.nan,
                      'mean_ES_forecast':(-es).mean(),'avg_sig':sig.mean()})

m=pd.concat({
    'Historical simulation':metrics(res,'hist_var','hist_es','ewma_sig'),
    'EWMA':metrics(res,'ewma_var','ewma_es','ewma_sig'),
    'GARCH(1,1)':metrics(res,'garch_var','garch_es','garch_sig'),
    'VIX-augmented HAR':metrics(res,'vix_var','vix_es','vix_sig')
},axis=1).T
m.to_csv(OUT/'metrics.csv')

# Regime split by median India VIX in the evaluation sample.
threshold=df.loc[res.index,'vix'].median(); res['vix_level']=df.loc[res.index,'vix']; res['regime']=np.where(res['vix_level']>=threshold,'high VIX','low VIX')
reg=[]
for regime,g in res.groupby('regime'):
    for name,var,es,sig in [('Historical simulation','hist_var','hist_es','ewma_sig'),('EWMA','ewma_var','ewma_es','ewma_sig'),('GARCH(1,1)','garch_var','garch_es','garch_sig'),('VIX-augmented HAR','vix_var','vix_es','vix_sig')]:
        zrow=metrics(g,var,es,sig); zrow['regime']=regime; zrow['model']=name; reg.append(zrow)
pd.DataFrame(reg).set_index(['regime','model']).to_csv(OUT/'regime_metrics.csv')

# Plot cumulative return and forecast sigmas.
fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True)
ax[0].plot(res.index,res['vix_level'],color='black',lw=.7); ax[0].axhline(threshold,color='red',ls='--',lw=.8); ax[0].set_ylabel('India VIX')
ax[1].plot(res.index,res['ewma_sig']*100,label='EWMA',lw=.8); ax[1].plot(res.index,res['vix_sig']*100,label='VIX-augmented HAR',lw=.8); ax[1].set_ylabel('Forecast daily sigma (%)'); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT/'vix_and_forecasts.png',dpi=220); plt.close(fig)

meta={'source':'Yahoo Finance chart API via yfinance','tickers':TICKERS,'start':str(df.index.min().date()),'end':str(df.index.max().date()),'observations_clean':int(len(df)),'evaluation_observations':int(len(res)),'window':W,'alpha':alpha,'retrieved_utc':pd.Timestamp.utcnow().isoformat()}
(ROOT/'data_manifest.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2)); print('\nMETRICS\n',m.round(5).to_string()); print('\nREGIME\n',pd.DataFrame(reg).set_index(['regime','model']).round(5).to_string())
