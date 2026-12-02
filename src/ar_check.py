# Seed: none needed (ridge regression, no randomness).
"""Diagnostic: Ridge on the same 10-return sequence as the LSTM, same folds and test rows (h=1).
usage: ar_check.py <panel_csv> <preds_panel_csv>"""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from scipy import stats
src, pf = sys.argv[1:3]
df = pd.read_csv(src, parse_dates=["Date"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
df = df[(df.Date >= "2018-01-01") & (df.Date <= "2025-12-31")]
def eng(g):
    g = g.copy(); lc = np.log(g.Close); g["y"] = lc.shift(-1)-lc; r = lc.diff()
    for l in range(0,11): g[f"s{l}"] = r.shift(l)
    return g
D = pd.concat([eng(g) for _, g in df.groupby("Ticker", sort=False)], ignore_index=True)
dates = np.sort(df.Date.unique()); n = len(dates)
P = pd.read_csv(pf, parse_dates=["date"]); P = P[(P.horizon==1)&(P.model=="Naive")][["date","ticker","y_true"]]
T = P.merge(D, left_on=["date","ticker"], right_on=["Date","Ticker"], how="left")
def nw(x,lag):
    m=len(x); x=x-x.mean(); v=x@x/m
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/m
    return v/m
for name, cols in (("AR10 to t", [f"s{l}" for l in range(0,10)]), ("AR10 to t-1", [f"s{l}" for l in range(1,11)]), ("r_t only", ["s0"])):
    pred = np.full(len(T), np.nan)
    for ti in range(500, n-10, 150):
        tr = D[D.Date.isin(dates[ti-500:ti])].dropna(subset=cols+["y"]); m = T.date.isin(dates[ti+1:min(ti+151,n)]).values
        if m.sum(): pred[m] = Ridge(alpha=1.0).fit(tr[cols].values, tr.y.values).predict(T.loc[m, cols].values)
    d = ((T.y_true-pred)**2 - T.y_true**2).groupby(T.date).mean().values; k=len(d)
    st = d.mean()/np.sqrt(nw(d,5))*np.sqrt((k-1)/k)
    print(src.split("/")[-1], name, "R2_OS %.3f%%" % (100*(1-((T.y_true-pred)**2).sum()/(T.y_true**2).sum())), "DM %.2f p %.4f" % (st, 2*stats.t.sf(abs(st),k-1)), "nan", np.isnan(pred).sum())
