import sys, numpy as np, pandas as pd
from scipy import stats
P = pd.read_csv(sys.argv[1], parse_dates=["date"])
def nw(x,lag):
    n=len(x); x=x-x.mean(); v=x@x/n
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/n
    return v/n
for h in (1,5):
    s=P[P.horizon==h]; L={m:((g.y_true-g.y_pred)**2).groupby(g.date).mean() for m,g in s.groupby("model")}
    for m in ("Ridge-LR","SVR","LightGBM"):
        d=(L[m]-L["Naive"]).values; T=len(d); st=d.mean()/np.sqrt(nw(d,5 if h==1 else 10))*np.sqrt((T+1-2*h+h*(h-1)/T)/T)
        n=s[s.model=="Naive"]; r2=1-((s[s.model==m].y_true-s[s.model==m].y_pred)**2).sum()/(n.y_true**2).sum()
        print(sys.argv[2], h, m, "DM_HLN", round(st,2), "p", round(2*stats.t.sf(abs(st),T-1),4), "R2_OS", round(100*r2,2))
