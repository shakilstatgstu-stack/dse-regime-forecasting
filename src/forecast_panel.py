# Seed: LinearSVR and LightGBM random_state=1 (see README, "Seeds").
"""General walk-forward forecaster (Code Appendix steps 6, 7, 10) with regime modes.
usage: forecast_panel.py <panel_csv> <regime_csv> <liq_regime_csv> <out_preds_csv>
panel_csv columns: Sector,Ticker,Date,Open,High,Low,Close,Volume"""
import sys, numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
src, reg_f, liq_f, out = sys.argv[1:5]
df = pd.read_csv(src, parse_dates=["Date"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
df = df[(df.Date >= "2018-01-01") & (df.Date <= "2025-12-31")]
def eng(g):
    g = g.copy(); lc = np.log(g.Close)
    g["target_ret_1d"] = lc.shift(-1)-lc; g["target_ret_5d"] = lc.shift(-5)-lc; r = lc.diff()
    for l in [1,2,3,5,10]: g[f"lag_ret_{l}"] = r.shift(l)
    g["momentum_10d"] = lc.diff(10); g["momentum_20d"] = lc.diff(20)
    g["price_to_ma20"] = g.Close/g.Close.rolling(20).mean()-1; g["price_to_ma50"] = g.Close/g.Close.rolling(50).mean()-1
    g["volume_zscore"] = (g.Volume-g.Volume.rolling(20).mean())/g.Volume.rolling(20).std()
    g["volatility_20d"] = r.rolling(20).std(); g["volatility_60d"] = r.rolling(60).std()
    d = g.Close.diff(); gn = d.clip(lower=0).rolling(14).mean(); ls = (-d.clip(upper=0)).rolling(14).mean()
    g["rsi_14"] = 100-100/(1+gn/ls); return g
df = pd.concat([eng(g) for _, g in df.groupby("Ticker", sort=False)], ignore_index=True)
tm = df[["Open","High","Low","Close"]].min(axis=1); m = df.Low > tm; df.loc[m,"Low"] = tm[m]
zv = df.Volume == 0; df.loc[zv,["Volume","volume_zscore"]] = np.nan
df["rsi_14"] = df.groupby("Ticker").rsi_14.ffill()
reg = pd.read_csv(reg_f, parse_dates=["Date"])[["Date","regime"]]
liq = pd.read_csv(liq_f, parse_dates=["Date"]).rename(columns={"liq_regime":"liqreg"})
df = df.merge(reg, on="Date", how="left").merge(liq, on="Date", how="left")
df[["regime","liqreg"]] = df.groupby("Ticker")[["regime","liqreg"]].ffill()
TECH = ["lag_ret_1","lag_ret_2","lag_ret_3","lag_ret_5","lag_ret_10","momentum_10d","momentum_20d",
        "price_to_ma20","price_to_ma50","volume_zscore","volatility_20d","volatility_60d","rsi_14"]
df["fc"] = df[TECH+["regime","liqreg"]].notna().all(axis=1)
for h in (1,5): df[f"use{h}"] = df.fc & df[f"target_ret_{h}d"].notna()
dates = np.sort(df.Date.unique()); n = len(dates)
def fit_predict(tr, te, cols, h):
    sc = StandardScaler().fit(tr[cols].values); Xtr, Xte = sc.transform(tr[cols].values), sc.transform(te[cols].values)
    y = tr[f"target_ret_{h}d"].values; P = {}
    ar = [0,1,2,3] + ([len(cols)-1] if cols[-1] in ("regime","liqreg") else [])
    P["Ridge-LR"] = Ridge(alpha=1.0).fit(Xtr[:,ar], y).predict(Xte[:,ar])
    P["SVR"] = LinearSVR(C=1.0, epsilon=0.001, max_iter=3000, random_state=1).fit(Xtr, y).predict(Xte)
    P["LightGBM"] = lgb.LGBMRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, verbosity=-1, random_state=1).fit(Xtr, y).predict(Xte)
    return P
rows = []
for h in (1,5):
    for ti in range(500, n-10, 150):
        tr = df[df.Date.isin(dates[ti-500:ti]) & df[f"use{h}"]]; te = df[df.Date.isin(dates[ti+h:min(ti+h+150,n)]) & df[f"use{h}"]]
        if len(te) == 0: continue
        base = dict(horizon=h, date=te.Date.values, ticker=te.Ticker.values, y_true=te[f"target_ret_{h}d"].values, regime=te.regime.values)
        rows.append(pd.DataFrame(dict(base, model="Naive", mode="pooled", y_pred=0.0)))
        for mode, cols in [("pooled", TECH), ("regime_feature", TECH+["regime"]), ("liq_regime_feature", TECH+["liqreg"])]:
            for k, yh in fit_predict(tr, te, cols, h).items(): rows.append(pd.DataFrame(dict(base, model=k, mode=mode, y_pred=yh)))
        # per-regime: separate models for Normal vs High-Vol/Stress days (3 states too sparse in Stress)
        pr = {k: np.zeros(len(te)) for k in ("Ridge-LR","SVR","LightGBM")}
        for grp in (0, 1):
            trg = tr[(tr.regime > 0) == bool(grp)]; mask = ((te.regime > 0) == bool(grp)).values
            if mask.sum() == 0: continue
            if len(trg) < 200: trg = tr   # fall back to pooled if a state has too few training rows
            for k, yh in fit_predict(trg, te[mask], TECH, h).items(): pr[k][mask] = yh
        for k, yh in pr.items(): rows.append(pd.DataFrame(dict(base, model=k, mode="per_regime", y_pred=yh)))
P = pd.concat(rows); P.to_csv(out, index=False)
P["se"] = (P.y_true-P.y_pred)**2
print(P.groupby(["horizon","mode","model"]).se.mean().pow(.5).round(6).to_string())
