# Seeds: R2_OS block bootstrap numpy default_rng(42) (see README, "Seeds").
"""LSTM Diebold-Mariano tests inside the enlarged Holm family (Table A10).
usage: lstm_dm.py <preds_panel_csv> <lstm_preds_csv> <label> <outdir>
The fourteen comparisons of dm_panel.py plus three LSTM comparisons (vs Naive, vs Ridge-LR, regime feature vs pooled)
form one Holm family of 17 per panel and horizon. Same HLN-corrected statistic, Newey-West lags and t(T-1) as dm_panel.py.
R2_OS block bootstrap: default_rng(42), mean block 20, 1,000 resamples."""
import sys, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
pf, lf, label, outdir = sys.argv[1:5]
P = pd.concat([pd.read_csv(pf, parse_dates=["date"]), pd.read_csv(lf, parse_dates=["date"])]); rng = np.random.default_rng(42)
def nw(x,lag):
    n=len(x); x=x-x.mean(); v=x@x/n
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/n
    return v/n
def loss(s,m,mode): g=s[(s.model==m)&(s["mode"]==mode)]; return ((g.y_true-g.y_pred)**2).groupby(g.date).mean()
rows=[]; rr=[]
for h in (1,5):
    s=P[P.horizon==h]; lag=5 if h==1 else 10
    comps=[(("Ridge-LR","pooled"),("Naive","pooled")),(("SVR","pooled"),("Naive","pooled")),(("LightGBM","pooled"),("Naive","pooled")),
           (("SVR","pooled"),("Ridge-LR","pooled")),(("LightGBM","pooled"),("Ridge-LR","pooled"))]
    for m in ("Ridge-LR","SVR","LightGBM"):
        for mode in ("regime_feature","liq_regime_feature","per_regime"): comps.append(((m,mode),(m,"pooled")))
    comps += [(("LSTM","pooled"),("Naive","pooled")),(("LSTM","pooled"),("Ridge-LR","pooled")),(("LSTM","regime_feature"),("LSTM","pooled"))]
    for a,b in comps:
        la,lb=loss(s,*a),loss(s,*b); i=la.index.intersection(lb.index); d=(la[i]-lb[i]).values; T=len(d)
        st=d.mean()/np.sqrt(nw(d,lag))*np.sqrt((T+1-2*h+h*(h-1)/T)/T)
        rows.append(dict(panel=label,horizon=h,candidate=f"{a[0]} ({a[1]})",benchmark=f"{b[0]} ({b[1]})",dm_hln=st,p=2*stats.t.sf(abs(st),T-1),T=T))
    for mode in ("pooled","regime_feature"):
        g=s[(s.model=="LSTM")&(s["mode"]==mode)]; nv=s[s.model=="Naive"]
        num=((g.y_true-g.y_pred)**2).groupby(g.date).sum(); den=(nv.y_true**2).groupby(nv.date).sum(); i=num.index.intersection(den.index)
        num,den=num[i].values,den[i].values; T=len(i); bs=[]
        for _ in range(1000):
            ix=[]
            while len(ix)<T:
                st0=rng.integers(T); ix.extend([(st0+k)%T for k in range(rng.geometric(1/20))])
            ix=np.array(ix[:T]); bs.append(1-num[ix].sum()/den[ix].sum())
        da=(np.sign(g.y_pred)==np.sign(g.y_true))[g.y_true!=0].mean()
        rr.append(dict(panel=label,horizon=h,mode=mode,rmse=np.sqrt(((g.y_true-g.y_pred)**2).mean()),r2=1-num.sum()/den.sum(),
                       lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),diracc_nonzero=da))
t=pd.DataFrame(rows)
t["p_holm17"]=t.groupby("horizon").p.transform(lambda x: multipletests(x,method="holm")[1])
t["p_holm14"]=np.nan
for h in (1,5):
    m=(t.horizon==h)&~t.candidate.str.startswith("LSTM")&~t.benchmark.str.startswith("LSTM")
    t.loc[m,"p_holm14"]=multipletests(t.loc[m,"p"],method="holm")[1]
t.to_csv(f"{outdir}/lstm_dm_{label}.csv",index=False); pd.DataFrame(rr).to_csv(f"{outdir}/lstm_r2_{label}.csv",index=False)
pd.set_option("display.width",220); print(t.round(3).to_string()); print(pd.DataFrame(rr).round(5).to_string())
