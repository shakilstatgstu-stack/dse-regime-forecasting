import sys, numpy as np, pandas as pd
from scipy import stats
P = pd.read_csv(sys.argv[1], parse_dates=["date"])
def nw(x, lag):
    n=len(x); x=x-x.mean(); v=x@x/n
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/n
    return v/n
for h in (1,5):
    for m in ("Ridge-LR","SVR","LightGBM"):
        g = P[(P.horizon==h)&(P.model==m)&(P.y_true!=0)&(P.y_pred!=0)].copy()
        y, x = g.y_true>0, g.y_pred>0
        ps = y.mean()*x.mean()+(1-y.mean())*(1-x.mean())
        g["exc"] = (y==x).astype(float) - ps
        d = g.groupby("date").exc.mean().values
        t = d.mean()/np.sqrt(nw(d, 5 if h==1 else 10))
        print(h, m, round((y==x).mean(),4), round(ps,4), "date-clustered HAC t", round(t,2), "p", round(2*stats.norm.sf(abs(t)),4))
