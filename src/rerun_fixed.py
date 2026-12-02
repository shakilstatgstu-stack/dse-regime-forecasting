# Seed: LinearSVR and LightGBM random_state=1 (see README, "Seeds").
"""Reproduce the Fixed-panel walk-forward (pooled mode) from the Code Appendix, steps 6, 7, 10."""
import sys, numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
src, out = sys.argv[1], sys.argv[2]
variant = sys.argv[3] if len(sys.argv) > 3 else "base"   # base | rsi50 | volscaled
df = pd.read_csv(src, parse_dates=["Date"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
def engineer(g):
    g = g.sort_values("Date").reset_index(drop=True).copy()
    g["log_close"] = np.log(g["Close"])
    g["target_ret_1d"] = g["log_close"].shift(-1) - g["log_close"]
    g["target_ret_5d"] = g["log_close"].shift(-5) - g["log_close"]
    g["ret_1d"] = g["log_close"].diff()
    for lag in [1,2,3,5,10]: g[f"lag_ret_{lag}"] = g["ret_1d"].shift(lag)
    g["momentum_10d"] = g["log_close"].diff(10); g["momentum_20d"] = g["log_close"].diff(20)
    g["ma_20"] = g["Close"].rolling(20).mean(); g["ma_50"] = g["Close"].rolling(50).mean()
    g["price_to_ma20"] = g["Close"]/g["ma_20"]-1; g["price_to_ma50"] = g["Close"]/g["ma_50"]-1
    g["vol_ma20"] = g["Volume"].rolling(20).mean(); g["vol_std20"] = g["Volume"].rolling(20).std()
    g["volume_zscore"] = (g["Volume"]-g["vol_ma20"])/g["vol_std20"]
    g["volatility_20d"] = g["ret_1d"].rolling(20).std(); g["volatility_60d"] = g["ret_1d"].rolling(60).std()
    d = g["Close"].diff(); gain = d.clip(lower=0).rolling(14).mean(); loss = (-d.clip(upper=0)).rolling(14).mean()
    g["rsi_14"] = 100 - 100/(1+gain/loss)
    return g
df = pd.concat([engineer(g) for _, g in df.groupby("Ticker", sort=False)], ignore_index=True)
true_min = df[["Open","High","Low","Close"]].min(axis=1); m = df["Low"] > true_min; df.loc[m,"Low"] = true_min[m]
zv = df["Volume"] == 0; df.loc[zv,"Volume"] = np.nan; df.loc[zv,"volume_zscore"] = np.nan
if variant == "rsi50":
    flat = (df["rsi_14"].isna()) & df.groupby("Ticker").cumcount().ge(14)
    df.loc[flat,"rsi_14"] = 50.0
df["rsi_14"] = df.groupby("Ticker")["rsi_14"].ffill()
TECH = ["lag_ret_1","lag_ret_2","lag_ret_3","lag_ret_5","lag_ret_10","momentum_10d","momentum_20d",
        "price_to_ma20","price_to_ma50","volume_zscore","volatility_20d","volatility_60d","rsi_14"]
df["fc"] = df[TECH].notna().all(axis=1)
for h in (1,5): df[f"use{h}"] = df["fc"] & df[f"target_ret_{h}d"].notna()
dates = np.sort(df["Date"].unique()); n = len(dates)
WINDOW, STEP = 500, 150
starts = list(range(WINDOW, n - 5 - 5, STEP))
rows = []
for h in (1,5):
    for ti in starts:
        tr_d = dates[max(0,ti-WINDOW):ti]; te_d = dates[ti+h:min(ti+h+STEP,n)]
        tr = df[df.Date.isin(tr_d) & df[f"use{h}"]]; te = df[df.Date.isin(te_d) & df[f"use{h}"]]
        if len(te)==0: continue
        sc = StandardScaler().fit(tr[TECH].values); Xtr, Xte = sc.transform(tr[TECH].values), sc.transform(te[TECH].values)
        ytr = tr[f"target_ret_{h}d"].values; yte = te[f"target_ret_{h}d"].values
        if variant == "volscaled":
            s_tr = tr["volatility_60d"].values; s_te = te["volatility_60d"].values
            ytr_fit = ytr/np.maximum(s_tr,0.005)
        else:
            ytr_fit = ytr
        P = {"Naive": np.zeros(len(yte))}
        r = Ridge(alpha=1.0).fit(Xtr[:,[0,1,2,3]], ytr_fit); P["Ridge-LR"] = r.predict(Xte[:,[0,1,2,3]])
        P["SVR"] = LinearSVR(C=1.0, epsilon=0.001, max_iter=3000, random_state=1).fit(Xtr, ytr_fit).predict(Xte)
        P["LightGBM"] = lgb.LGBMRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, verbosity=-1, random_state=1).fit(Xtr, ytr_fit).predict(Xte)
        if variant == "volscaled":
            for k in ("Ridge-LR","SVR","LightGBM"): P[k] = P[k]*np.maximum(s_te,0.005)
        for k,yh in P.items():
            rows.append(pd.DataFrame({"horizon":h,"model":k,"date":te.Date.values,"ticker":te.Ticker.values,
                                      "y_true":yte,"y_pred":yh,"close":te.Close.values,"volume":te.Volume.values}))
pd.concat(rows).to_csv(out, index=False)
p = pd.concat(rows)
print(p.assign(se=lambda x:(x.y_true-x.y_pred)**2).groupby(["horizon","model"]).se.mean().pow(0.5).round(6))
