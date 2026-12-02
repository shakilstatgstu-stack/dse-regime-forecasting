# Seed: Sharpe-difference block bootstrap numpy default_rng(7) (see README, "Seeds").
"""Backtests (Code Appendix steps 13-19) with the revisions requested by the reviewers.
usage: backtest.py <panel_csv> <preds_csv> <regime_csv> <outdir> <label> [aligned]
Default timing (as in the original code): the position formed at the close of day t earns the return from t+1 to t+2.
With "aligned" it earns the return from t to t+1, the return being forecast (Appendix Table A13)."""
import sys, numpy as np, pandas as pd
panel, predf, regf, outdir, label = sys.argv[1:6]
LAG = 0 if (len(sys.argv) > 6 and sys.argv[6] == "aligned") else 1
rng = np.random.default_rng(7)
D = pd.read_csv(panel, parse_dates=["Date"]); D = D[(D.Date>="2018-01-01")&(D.Date<="2025-12-31")].sort_values(["Ticker","Date"])
D["r"] = D.groupby("Ticker").Close.transform(lambda c: np.log(c).shift(-1)-np.log(c))
R = D.pivot(index="Date", columns="Ticker", values="r")
C = D.pivot(index="Date", columns="Ticker", values="Close"); V = D.pivot(index="Date", columns="Ticker", values="Volume")
DV = (C*V).reindex(R.index)
S = list(R.columns)
P = pd.read_csv(predf, parse_dates=["date"]); P = P[(P.horizon==1)&(P["mode"]=="pooled")]
REG = pd.read_csv(regf, parse_dates=["Date"]).set_index("Date")
CAP, LIQ = 5_000_000, 0.10; FEE = 0.0035*1.15+0.000125; K, SCAP = 0.10, 0.005; RF = 0.07
first_fc = P.date.min()
def signal(model, eb=0.0, xb=0.0, hold=0, thr=0.0):
    pw = P[P.model==model].pivot(index="date", columns="ticker", values="y_pred").reindex(columns=S)
    hv = pw.quantile(0.75, axis=1); pos = pd.DataFrame(0.0, index=pw.index, columns=S)
    cur = {s:0 for s in S}; hc = {s:0 for s in S}
    for dt in pw.index:
        reg = REG.regime_name.get(dt, None); row = pw.loc[dt]
        for s in S:
            p = row[s]
            if reg is None or pd.isna(p) or reg == "Stress": cur[s]=0; hc[s]=0; continue
            base = (0.0 if reg=="Normal" else hv[dt]) + thr
            if cur[s]==0 and p > base+eb: cur[s]=1; hc[s]=hold
            elif cur[s]==1:
                if hc[s]>0: hc[s]-=1
                elif p < base-xb: cur[s]=0
        pos.loc[dt] = [cur[s] for s in S]
    conf = REG.confidence.reindex(pos.index).fillna(0)
    w = pos.mul(conf, axis=0); w = w.div(w.sum(axis=1).replace(0,np.nan), axis=0).fillna(0)
    return w.reindex(R.index).fillna(0)
def ma():
    s, l = C.rolling(10).mean(), C.rolling(50).mean(); p = (s>l).astype(float)
    return p.div(p.sum(axis=1).replace(0,np.nan), axis=0).fillna(0).reindex(R.index).fillna(0)
def bh(): return pd.DataFrame(1/len(S), index=R.index, columns=S).where(R.notna() | True)
def run(w, start=None, cash_rf=False):
    idx = R.index if start is None else R.index[R.index>=start]
    w = w.reindex(idx).fillna(0); r = R.reindex(idx).fillna(0); dv = DV.reindex(idx).fillna(0)
    act = np.zeros(len(S)); W = np.zeros((len(idx),len(S))); capped = 0; desired_nz = 0
    for i in range(len(idx)):
        des = w.values[i]-act; mx = np.clip(LIQ*dv.values[i]/CAP, 0, None)
        ch = np.clip(des, -mx, mx); capped += int((np.abs(ch-des)>1e-12).sum()); desired_nz += int((np.abs(des)>1e-12).sum())
        act = act+ch; W[i] = act
    W = pd.DataFrame(W, index=idx, columns=S)
    run.W = W   # actual (post-cap) weights of the last run, used for exposure and trade counts
    gross = (W.shift(LAG).fillna(0)*r).sum(axis=1)
    if cash_rf: gross = gross + (1-W.shift(LAG).fillna(0).sum(axis=1)).clip(lower=0)*RF/252
    dw = W.diff().fillna(W.iloc[0]).abs(); turn = dw.sum(axis=1)
    part = (dw*CAP/dv.replace(0,np.nan)).fillna(0); slip = (dw*(K*np.sqrt(part)).clip(upper=SCAP)).sum(axis=1)
    cost = turn*FEE + slip; net = gross-cost
    return net, gross, cost, turn, capped/max(desired_nz,1)
def stats(net, gross, cost, turn):
    n = len(net); yrs = n/252; tw = (1+net.clip(lower=-0.99)).cumprod().iloc[-1]
    vol = net.std()*np.sqrt(252)
    return dict(gross_ann=gross.mean()*252, cost_drag_ann=cost.mean()*252, net_ann=net.mean()*252,
                cagr=tw**(1/yrs)-1 if tw>0 else -1, wealth=tw, sharpe=(net.mean()*252-RF)/vol if vol>0 else np.nan, turnover=turn.mean())
def sharpe(x): v = x.std()*np.sqrt(252); return (x.mean()*252-RF)/v if v>0 else np.nan
def boot_diff(a, b, B=2000, block=20):
    a, b = a.values, b.values; T = len(a); out = []
    for _ in range(B):
        i = []
        while len(i) < T:
            st = rng.integers(T); i.extend([(st+k)%T for k in range(rng.geometric(1/block))])
        i = np.array(i[:T]); out.append(sharpe(pd.Series(a[i]))-sharpe(pd.Series(b[i])))
    return np.percentile(out, [2.5, 97.5])
strategies = {f"{m} Regime-Cond.": signal(m) for m in ("Ridge-LR","SVR","LightGBM")}
strategies["MA-Crossover (10/50)"] = ma(); strategies["Buy-and-Hold"] = bh()
rows = []; nets = {}
for name, w in strategies.items():
    for spec, kw in [("original (full window, cash 0)", dict()), ("revised (common window, cash at Rf)", dict(start=first_fc, cash_rf=True))]:
        net, gross, cost, turn, capsh = run(w, **kw); nets[(name,spec)] = net
        rows.append(dict(panel=label, strategy=name, spec=spec, **stats(net,gross,cost,turn), capped_share=capsh))
T1 = pd.DataFrame(rows)
bhn = nets[("Buy-and-Hold","revised (common window, cash at Rf)")]
ci = {name: boot_diff(nets[(name,"revised (common window, cash at Rf)")], bhn) for name in strategies if name!="Buy-and-Hold"}
T1["sharpe_diff_vs_BH_CI"] = [str(np.round(ci[r.strategy],2)) if (r.strategy in ci and r.spec.startswith("revised")) else "" for r in T1.itertuples()]
T1.to_csv(f"{outdir}/backtest_main_{label}.csv", index=False)
REV = "revised (common window, cash at Rf)"
daily = pd.DataFrame({name: nets[(name, REV)] for name in strategies})   # daily net returns, common window (Figure 3)
# ---- hysteresis + cost-calibrated thresholds, selection on pre-2023 only ----
cfgs = {"none": (0,0,0), "small (3-day)": (0.005,0.005,3), "wide (10-day)": (0.015,0.015,10), "very wide (20-day)": (0.025,0.025,20)}
thrs = {"0": 0.0, "round-trip cost (0.83%)": 2*FEE}
hy = []; hy_nets = {}
for m in ("Ridge-LR","SVR","LightGBM"):
    for cn,(eb,xb,h) in cfgs.items():
        for tn,t in thrs.items():
            w = signal(m, eb, xb, h, t); net, gross, cost, turn, _ = run(w, start=first_fc, cash_rf=True)
            hy_nets[(m, cn, tn)] = net
            expo = run.W.sum(axis=1).mean()
            sel, hold = net[net.index<"2023-01-01"], net[net.index>="2023-01-01"]
            trades_sel = (w.reindex(sel.index).diff().abs().sum(axis=1)>1e-9).sum()
            hy.append(dict(panel=label, model=m, hysteresis=cn, threshold=tn, **stats(net,gross,cost,turn), exposure=expo,
                           sel_sharpe=sharpe(sel), sel_trades=int(trades_sel), hold_sharpe=sharpe(hold),
                           hold_cagr=(1+hold).prod()**(252/len(hold))-1, bh_hold_sharpe=sharpe(bhn[bhn.index>="2023-01-01"]),
                           diff_ci=str(np.round(boot_diff(net, bhn, B=500),2))))
H = pd.DataFrame(hy); H.to_csv(f"{outdir}/hysteresis_{label}.csv", index=False)
elig = H[H.sel_trades>0]; best = elig.loc[elig.sel_sharpe.idxmax()]
pd.DataFrame([best]).to_csv(f"{outdir}/oos_selected_{label}.csv", index=False)
# ---- selection vs holdout detail for the selected rule and Buy-and-Hold (Table 5) ----
def period_stats(net, W, lo, hi):
    m = (net.index >= lo) & (net.index < hi); x = net[m]; Wp = W.loc[m]
    return dict(days=int(m.sum()), cagr=(1+x).prod()**(252/len(x))-1, sharpe=sharpe(x),
                turnover=Wp.diff().abs().sum(axis=1).mean(), exposure=Wp.sum(axis=1).mean(),
                trade_days=int((Wp.diff().abs().sum(axis=1) > 1e-9).sum()))
det = []
wsel = signal(best.model, *cfgs[best.hysteresis], thrs[best.threshold]); nsel, *_ = run(wsel, start=first_fc, cash_rf=True); Wsel = run.W
nbh, *_ = run(bh(), start=first_fc, cash_rf=True); Wbh = run.W
for nm, n_, W_ in [(f"{best.model}, {best.hysteresis}, thr {best.threshold}", nsel, Wsel), ("Buy-and-Hold", nbh, Wbh)]:
    for per, lo, hi in [("selection", "1900-01-01", "2023-01-01"), ("holdout", "2023-01-01", "2100-01-01")]:
        det.append(dict(panel=label, rule=nm, period=per, **period_stats(n_, W_, lo, hi)))
pd.DataFrame(det).to_csv(f"{outdir}/oos_detail_{label}.csv", index=False)
bf = H.loc[H.sharpe.idxmax()]   # best full-sample configuration by Sharpe (reported in Table 4)
daily[f"Best hysteresis ({bf.model}, {bf.hysteresis}, thr {bf.threshold})"] = hy_nets[(bf.model, bf.hysteresis, bf.threshold)]
daily.to_csv(f"{outdir}/daily_net_{label}.csv")
pd.set_option("display.width",250)
print(T1.round(3).to_string()); print(H[["model","hysteresis","threshold","sharpe","cagr","turnover","sel_sharpe","sel_trades","hold_sharpe","diff_ci"]].round(3).to_string()); print("SELECTED:", best[["model","hysteresis","threshold","sel_sharpe","hold_sharpe","hold_cagr","bh_hold_sharpe"]].to_dict())
