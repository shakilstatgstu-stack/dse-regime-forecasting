# Seeds: R2_OS block bootstrap numpy default_rng(42) (see README, "Seeds").
import sys, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
predf, label, outdir = sys.argv[1:4]
P = pd.read_csv(predf, parse_dates=["date"]); rng = np.random.default_rng(42)
def nw(x,lag):
    n=len(x); x=x-x.mean(); v=x@x/n
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/n
    return v/n
def loss(s,m,mode): g=s[(s.model==m)&(s["mode"]==mode)]; return ((g.y_true-g.y_pred)**2).groupby(g.date).mean()
rows=[]
for h in (1,5):
    s=P[P.horizon==h]; lag=5 if h==1 else 10
    comps=[(("Ridge-LR","pooled"),("Naive","pooled")),(("SVR","pooled"),("Naive","pooled")),(("LightGBM","pooled"),("Naive","pooled")),
           (("SVR","pooled"),("Ridge-LR","pooled")),(("LightGBM","pooled"),("Ridge-LR","pooled"))]
    for m in ("Ridge-LR","SVR","LightGBM"):
        for mode in ("regime_feature","liq_regime_feature","per_regime"): comps.append(((m,mode),(m,"pooled")))
    for a,b in comps:
        la,lb=loss(s,*a),loss(s,*b); i=la.index.intersection(lb.index); d=(la[i]-lb[i]).values; T=len(d)
        st=d.mean()/np.sqrt(nw(d,lag))*np.sqrt((T+1-2*h+h*(h-1)/T)/T)
        rows.append(dict(panel=label,horizon=h,candidate=f"{a[0]} ({a[1]})",benchmark=f"{b[0]} ({b[1]})",dm_hln=st,p=2*stats.t.sf(abs(st),T-1),T=T))
t=pd.DataFrame(rows); t["p_holm"]=t.groupby("horizon").p.transform(lambda x: multipletests(x,method="holm")[1])
t.to_csv(f"{outdir}/dm_{label}.csv",index=False)
# R2_OS with block bootstrap CI, pooled models
def r2(s,m):
    g=s[(s.model==m)&(s["mode"]=="pooled")]; n=s[(s.model=="Naive")]
    num=((g.y_true-g.y_pred)**2).groupby(g.date).sum(); den=(n.y_true**2).groupby(n.date).sum(); i=num.index.intersection(den.index)
    num,den=num[i].values,den[i].values; T=len(i); bs=[]
    for _ in range(1000):
        ix=[]
        while len(ix)<T:
            st=rng.integers(T); ix.extend([(st+k)%T for k in range(rng.geometric(1/20))])
        ix=np.array(ix[:T]); bs.append(1-num[ix].sum()/den[ix].sum())
    return 1-num.sum()/den.sum(), *np.percentile(bs,[2.5,97.5])
rr=[]
for h in (1,5):
    s=P[P.horizon==h]; z=(s[s.model=="Naive"].y_true==0).mean()
    for m in ("Ridge-LR","SVR","LightGBM"):
        e,lo,hi=r2(s,m); rr.append(dict(panel=label,horizon=h,model=m,r2=e,lo=lo,hi=hi,zero_share=z))
pd.DataFrame(rr).to_csv(f"{outdir}/r2_{label}.csv",index=False)
pd.set_option("display.width",200); print(t.round(3).to_string()); print(pd.DataFrame(rr).round(4).to_string())
