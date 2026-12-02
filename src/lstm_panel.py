# Seeds: torch.manual_seed(1) and numpy default_rng(1) before each fold and mode (see README, "Seeds").
"""LSTM re-estimation on the same walk-forward folds and rows as forecast_panel.py.
usage: lstm_panel.py <panel_csv> <regime_csv> <liq_regime_csv> <out_preds_csv>
Architecture as in the original study: a 10-day trailing sequence of daily log returns
(plus a regime channel scaled to [0,1] in regime mode) -> LSTM(16) -> Dense(8, ReLU) -> linear output,
trained from scratch at every fold for 15 epochs. The original optimizer and batch size were not recorded;
here: Adam (lr 1e-3), batch 256, MSE loss, inputs and target standardized on the training window.
Seed: torch.manual_seed(1) before each fold and mode."""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn
torch.set_num_threads(4)
src, reg_f, liq_f, out = sys.argv[1:5]
SHIFT = int(sys.argv[5]) if len(sys.argv) > 5 else 0   # 1: sequence ends at t-1 (diagnostic)
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 1
HS = tuple(int(x) for x in sys.argv[7].split(",")) if len(sys.argv) > 7 else (1,5)
df = pd.read_csv(src, parse_dates=["Date"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
df = df[(df.Date >= "2018-01-01") & (df.Date <= "2025-12-31")]
# --- identical feature/row construction to forecast_panel.py (needed to reproduce the use{h} masks) ---
def eng(g):
    g = g.copy(); lc = np.log(g.Close)
    g["target_ret_1d"] = lc.shift(-1)-lc; g["target_ret_5d"] = lc.shift(-5)-lc; r = lc.diff(); g["r0"] = r
    for l in [1,2,3,5,10]: g[f"lag_ret_{l}"] = r.shift(l)
    for l in range(1,11): g[f"seq_{l}"] = r.shift(l)
    g["momentum_10d"] = lc.diff(10); g["momentum_20d"] = lc.diff(20)
    g["price_to_ma20"] = g.Close/g.Close.rolling(20).mean()-1; g["price_to_ma50"] = g.Close/g.Close.rolling(50).mean()-1
    g["volume_zscore"] = (g.Volume-g.Volume.rolling(20).mean())/g.Volume.rolling(20).std()
    g["volatility_20d"] = r.rolling(20).std(); g["volatility_60d"] = r.rolling(60).std()
    d = g.Close.diff(); gn = d.clip(lower=0).rolling(14).mean(); ls = (-d.clip(upper=0)).rolling(14).mean()
    g["rsi_14"] = 100-100/(1+gn/ls); return g
df = pd.concat([eng(g) for _, g in df.groupby("Ticker", sort=False)], ignore_index=True)
zv = df.Volume == 0; df.loc[zv,["Volume","volume_zscore"]] = np.nan
df["rsi_14"] = df.groupby("Ticker").rsi_14.ffill()
reg = pd.read_csv(reg_f, parse_dates=["Date"])[["Date","regime"]]
liq = pd.read_csv(liq_f, parse_dates=["Date"]).rename(columns={"liq_regime":"liqreg"})
df = df.merge(reg, on="Date", how="left").merge(liq, on="Date", how="left")
df[["regime","liqreg"]] = df.groupby("Ticker")[["regime","liqreg"]].ffill()
TECH = ["lag_ret_1","lag_ret_2","lag_ret_3","lag_ret_5","lag_ret_10","momentum_10d","momentum_20d",
        "price_to_ma20","price_to_ma50","volume_zscore","volatility_20d","volatility_60d","rsi_14"]
SEQ = ([f"seq_{l}" for l in range(9,0,-1)] + ["r0"]) if SHIFT == 0 else [f"seq_{l}" for l in range(10,0,-1)]   # oldest -> newest
df["fc"] = df[TECH+["regime","liqreg"]].notna().all(axis=1) & df[SEQ].notna().all(axis=1)
for h in (1,5): df[f"use{h}"] = df.fc & df[f"target_ret_{h}d"].notna()
dates = np.sort(df.Date.unique()); n = len(dates)
class Net(nn.Module):
    def __init__(s, k):
        super().__init__(); s.l = nn.LSTM(k, 16, batch_first=True); s.d = nn.Sequential(nn.Linear(16,8), nn.ReLU(), nn.Linear(8,1))
    def forward(s, x): o,_ = s.l(x); return s.d(o[:,-1]).squeeze(-1)
def tensor(g, regime):
    x = g[SEQ].values[:,:,None]
    if regime: x = np.concatenate([x, np.repeat((g.regime.values/2.0)[:,None,None], 10, axis=1)], axis=2)
    return x.astype(np.float32)
def fit_predict(tr, te, h, regime):
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    Xtr, Xte = tensor(tr, regime), tensor(te, regime); sd = Xtr[:,:,0].std()
    Xtr[:,:,0] /= sd; Xte[:,:,0] /= sd
    y = tr[f"target_ret_{h}d"].values; mu, sy = y.mean(), y.std(); yt = ((y-mu)/sy).astype(np.float32)
    net = Net(Xtr.shape[2]); opt = torch.optim.Adam(net.parameters(), lr=1e-3); X, Y = torch.from_numpy(Xtr), torch.from_numpy(yt)
    for ep in range(15):
        perm = rng.permutation(len(Y))
        for b in range(0, len(Y), 256):
            ix = perm[b:b+256]; opt.zero_grad(); l = ((net(X[ix])-Y[ix])**2).mean(); l.backward(); opt.step()
    with torch.no_grad(): return net(torch.from_numpy(Xte)).numpy()*sy+mu
rows = []
for h in HS:
    for ti in range(500, n-10, 150):
        tr = df[df.Date.isin(dates[ti-500:ti]) & df[f"use{h}"]]; te = df[df.Date.isin(dates[ti+h:min(ti+h+150,n)]) & df[f"use{h}"]]
        if len(te) == 0: continue
        base = dict(horizon=h, date=te.Date.values, ticker=te.Ticker.values, y_true=te[f"target_ret_{h}d"].values, regime=te.regime.values)
        for mode, rg in (("pooled", False), ("regime_feature", True)):
            rows.append(pd.DataFrame(dict(base, model="LSTM", mode=mode, y_pred=fit_predict(tr, te, h, rg))))
        print(h, ti, len(tr), len(te), flush=True)
P = pd.concat(rows); P.to_csv(out, index=False)
P["se"] = (P.y_true-P.y_pred)**2
print(P.groupby(["horizon","mode"]).se.mean().pow(.5).round(6).to_string())
