# Seed: LinearSVR and LightGBM random_state=1 (see README, "Seeds").
import sys, numpy as np, pandas as pd, lightgbm as lgb, importlib.util
from scipy import stats
# reuse feature building by running rerun_fixed's engineering inline
src=sys.argv[1]
df=pd.read_csv(src,parse_dates=["Date"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
def eng(g):
    g=g.copy(); lc=np.log(g.Close); g["y"]=lc.shift(-1)-lc; r=lc.diff()
    for l in [1,2,3,5,10]: g[f"l{l}"]=r.shift(l)
    g["m10"]=lc.diff(10); g["m20"]=lc.diff(20); g["p20"]=g.Close/g.Close.rolling(20).mean()-1; g["p50"]=g.Close/g.Close.rolling(50).mean()-1
    v=g.Volume.where(g.Volume>0); g["vz"]=(v-v.rolling(20).mean())/v.rolling(20).std()
    g["v20"]=r.rolling(20).std(); g["v60"]=r.rolling(60).std()
    d=g.Close.diff(); gn=d.clip(lower=0).rolling(14).mean(); ls=(-d.clip(upper=0)).rolling(14).mean(); g["rsi"]=(100-100/(1+gn/ls)); g["rsi"]=g["rsi"].ffill()
    return g
df=pd.concat([eng(g) for _,g in df.groupby("Ticker")])
A=["l1","l2","l3","l5","l10","m10","m20","p20","p50","rsi"]; S={"A":A,"B":A+["vz"],"C":A+["vz","v20","v60"]}
allf=S["C"]; df["ok"]=df[allf].notna().all(axis=1)&df.y.notna()
dates=np.sort(df.Date.unique()); n=len(dates); L={k:[] for k in S}
for ti in range(500,n-10,150):
    tr=df[df.Date.isin(dates[ti-500:ti])&df.ok]; te=df[df.Date.isin(dates[ti+1:min(ti+151,n)])&df.ok]
    for k,c in S.items():
        p=lgb.LGBMRegressor(n_estimators=150,max_depth=4,learning_rate=0.05,verbosity=-1,random_state=1).fit(tr[c],tr.y).predict(te[c])
        L[k].append(((te.y-p)**2).groupby(te.Date).mean())
L={k:pd.concat(v) for k,v in L.items()}
def nw(x,lag):
    m=len(x); x=x-x.mean(); v=x@x/m
    for l in range(1,lag+1): v+=2*(1-l/(lag+1))*(x[l:]@x[:-l])/m
    return v/m
for a,b in [("B","A"),("C","B")]:
    d=(L[a]-L[b]).values; T=len(d); t=d.mean()/np.sqrt(nw(d,5))*np.sqrt((T+1-2)/T)
    print(f"stage {a} vs {b}: DM_HLN={t:.2f} p={2*stats.t.sf(abs(t),T-1):.3f}")
