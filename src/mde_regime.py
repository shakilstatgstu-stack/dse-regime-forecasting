import sys, numpy as np, pandas as pd
P = pd.read_csv(sys.argv[1], parse_dates=["date"])
def nw(x,lag):
    n=len(x); x=x-x.mean(); v=x@x/n
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/n
    return v/n
K = 1.96+0.8416
for h in (1,5):
    s=P[P.horizon==h]; lag=5 if h==1 else 10
    nv=s[s.model=="Naive"]; den=(nv.y_true**2).groupby(nv.date).mean(); reg=nv.groupby("date").regime.first()
    for m in ("Ridge-LR","SVR","LightGBM"):
        def L(mode): g=s[(s.model==m)&(s["mode"]==mode)]; return ((g.y_true-g.y_pred)**2).groupby(g.date).mean()
        lp=L("pooled")
        for mode in ("regime_feature","per_regime"):
            la=L(mode); i=la.index.intersection(lp.index); d=(lp[i]-la[i]); T=len(d)
            mde=K*np.sqrt(nw(d.values,lag))/den[i].mean()
            st=reg[i]==2; ds=d[st]; ns=int(st.sum())
            mde_s=K*ds.std(ddof=1)/np.sqrt(ns)/den[i][st].mean() if ns>1 else np.nan
            print(h,m,mode,T,"obs_gain%",round(100*d.mean()/den[i].mean(),3),"MDE_all%",round(100*mde,2),"nStress",ns,"MDE_stress%",round(100*mde_s,1))
