"""TreeSHAP check of the regime feature's importance (LightGBM, Fixed panel, 1-day horizon, 14 features).
Uses LightGBM's built-in TreeSHAP (predict(pred_contrib=True)), so the base value is in the same units as
the prediction (identity link, regression objective); additivity is checked explicitly.
usage: shap_check.py <panel_fixed.csv> <dsex_regime.csv>   (seed: LightGBM random_state=1)"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
src, regf = sys.argv[1:3]
df = pd.read_csv(src, parse_dates=["Date"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
def eng(g):
    g = g.copy(); lc = np.log(g.Close); g["y"] = lc.shift(-1)-lc; r = lc.diff()
    for l in [1,2,3,5,10]: g[f"l{l}"] = r.shift(l)
    g["m10"] = lc.diff(10); g["m20"] = lc.diff(20); g["p20"] = g.Close/g.Close.rolling(20).mean()-1; g["p50"] = g.Close/g.Close.rolling(50).mean()-1
    v = g.Volume.where(g.Volume > 0); g["vz"] = (v-v.rolling(20).mean())/v.rolling(20).std()
    g["v20"] = r.rolling(20).std(); g["v60"] = r.rolling(60).std()
    d = g.Close.diff(); gn = d.clip(lower=0).rolling(14).mean(); ls = (-d.clip(upper=0)).rolling(14).mean(); g["rsi"] = (100-100/(1+gn/ls)); g["rsi"] = g["rsi"].ffill()
    return g
df = pd.concat([eng(g) for _, g in df.groupby("Ticker")])
reg = pd.read_csv(regf, parse_dates=["Date"])[["Date","regime"]]
df = df.merge(reg, on="Date", how="left"); df["regime"] = df.groupby("Ticker").regime.ffill()
F = ["l1","l2","l3","l5","l10","m10","m20","p20","p50","rsi","vz","v20","v60","regime"]
df["ok"] = df[F].notna().all(axis=1) & df.y.notna()
dates = np.sort(df.Date.unique()); n = len(dates); C = []; maxerr = 0
for ti in range(500, n-10, 150):
    tr = df[df.Date.isin(dates[ti-500:ti]) & df.ok]; te = df[df.Date.isin(dates[ti+1:min(ti+151, n)]) & df.ok]
    m = lgb.LGBMRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, verbosity=-1, random_state=1).fit(tr[F], tr.y)
    c = m.predict(te[F], pred_contrib=True); p = m.predict(te[F])
    maxerr = max(maxerr, np.abs(c.sum(axis=1)-p).max()); C.append(np.abs(c[:, :-1]))
imp = pd.Series(np.vstack(C).mean(axis=0), index=F).sort_values(ascending=False)
print("additivity: max |sum(SHAP)+base - prediction| =", maxerr)
print(pd.DataFrame({"rank": range(1, len(F)+1), "mean_abs_shap": imp.values}, index=imp.index).to_string())
