# Seeds: R2_OS block bootstrap numpy default_rng(42) (see README, "Seeds").
import sys, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
pred_file, data_file, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
P = pd.read_csv(pred_file, parse_dates=["date"])
D = pd.read_csv(data_file, parse_dates=["Date"]).sort_values(["Ticker","Date"])
rng = np.random.default_rng(42)
HAC = {1: 5, 5: 10}

# ---- floor-binding proxy: stock-day inside a run of >=5 consecutive unchanged closes ----
def flat_runs(g):
    g = g.copy(); same = g["Raw_Close"].diff().eq(0)
    run_id = (~same).cumsum(); run_len = same.groupby(run_id).transform("sum") + 1
    g["flat_run"] = np.where(run_len >= 5, run_len, 0); g["flat_day"] = g["flat_run"] > 0
    return g
D = pd.concat([flat_runs(g) for _, g in D.groupby("Ticker")])
flat = D.set_index(["Ticker","Date"])["flat_day"]
P = P.join(flat.rename("flat_day"), on=["ticker","date"])
P["flat_day"] = P["flat_day"].fillna(False)

def nw_var(x, lag):
    n = len(x); x = x - x.mean(); v = x @ x / n
    for l in range(1, lag+1): v += 2*(1-l/(lag+1))*(x[l:] @ x[:-l])/n
    return v / n
def dm(da, h):
    T = len(da); dbar = da.mean(); v = nw_var(da, HAC[h])
    s = dbar/np.sqrt(v); hln = np.sqrt((T + 1 - 2*h + h*(h-1)/T)/T)
    s2 = s*hln; p = 2*stats.t.sf(abs(s2), df=T-1)
    return s, s2, p, np.sqrt(v), T
def daily_loss(sub, model):
    g = sub[sub.model == model]; return ((g.y_true-g.y_pred)**2).groupby(g.date).mean()

COMPS = [("Ridge-LR","Naive"),("SVR","Naive"),("LightGBM","Naive"),("SVR","Ridge-LR"),("LightGBM","Ridge-LR")]
def dm_table(sub, label):
    rows = []
    for h in (1,5):
        s = sub[sub.horizon == h]
        for a,b in COMPS:
            la, lb = daily_loss(s,a), daily_loss(s,b); idx = la.index.intersection(lb.index)
            d = (la[idx]-lb[idx]).values
            st, st_hln, p, se, T = dm(d, h)
            ybar2 = (s[s.model=="Naive"].y_true**2).groupby(s[s.model=="Naive"].date).mean()[idx].mean()
            rows.append(dict(sample=label, horizon=h, comparison=f"{a} vs {b}", dm=st, dm_hln=st_hln, p=p, T=T,
                             mde_r2=2.8*se/ybar2 if b=="Naive" else np.nan))
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby("horizon")["p"].transform(lambda x: multipletests(x, method="holm")[1])
    return t

samples = {"All test observations": P,
           "Excluding zero-return observations": P[P.y_true != 0],
           "Excluding floor-proxy days (flat runs >=5 days)": P[~P.flat_day],
           "Sub-period 2020-2021": P[P.date.dt.year.isin([2020,2021])],
           "Sub-period 2022-2023": P[P.date.dt.year.isin([2022,2023])],
           "Sub-period 2024-2025": P[P.date.dt.year.isin([2024,2025])]}
dmall = pd.concat([dm_table(v,k) for k,v in samples.items()])
dmall.to_csv(f"{outdir}/dm_tests.csv", index=False)

# ---- OOS R2 with stationary block bootstrap over dates ----
def r2_boot(s, model, B=1000, block=20):
    g = s[s.model==model]; n = s[s.model=="Naive"]
    num = ((g.y_true-g.y_pred)**2).groupby(g.date).sum(); den = (n.y_true**2).groupby(n.date).sum()
    idx = num.index.intersection(den.index); num, den = num[idx].values, den[idx].values; T = len(idx)
    est = 1 - num.sum()/den.sum(); bs = []
    for _ in range(B):
        i = []; 
        while len(i) < T:
            st = rng.integers(T); L = rng.geometric(1/block); i.extend([(st+k)%T for k in range(L)])
        i = np.array(i[:T]); bs.append(1 - num[i].sum()/den[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return est, lo, hi
r2rows = []
for lab in ["All test observations","Excluding zero-return observations"]:
    s0 = samples[lab]
    for h in (1,5):
        for m in ("Ridge-LR","SVR","LightGBM"):
            e, lo, hi = r2_boot(s0[s0.horizon==h], m); r2rows.append(dict(sample=lab, horizon=h, model=m, r2_os=e, ci_lo=lo, ci_hi=hi))
pd.DataFrame(r2rows).to_csv(f"{outdir}/oos_r2.csv", index=False)

# ---- Pesaran-Timmermann on non-zero realized returns ----
def pt(y, yh):
    y, yh = np.sign(y), np.sign(yh); keep = (y!=0)&(yh!=0); y, yh = y[keep]>0, yh[keep]>0; n = len(y)
    py, px = y.mean(), yh.mean(); ph = (y==yh).mean(); ps = py*px + (1-py)*(1-px)
    vph = ps*(1-ps)/n; vps = ((2*py-1)**2*px*(1-px) + (2*px-1)**2*py*(1-py))/n + 4*py*px*(1-py)*(1-px)/n**2
    stat = (ph-ps)/np.sqrt(vph-vps); return ph, ps, stat, 2*stats.norm.sf(abs(stat)), n
ptrows = []
for h in (1,5):
    s = P[(P.horizon==h)]
    for m in ("Ridge-LR","SVR","LightGBM"):
        g = s[s.model==m]; ph, ps, st, p, n = pt(g.y_true.values, g.y_pred.values)
        ptrows.append(dict(horizon=h, model=m, hit_rate=ph, expected=ps, pt_stat=st, p=p, n=n))
pd.DataFrame(ptrows).to_csv(f"{outdir}/pt_tests.csv", index=False)

# ---- zero-return and floor-proxy shares by year (test sample, h=1) ----
n1 = P[(P.horizon==1)&(P.model=="Naive")]
sh = n1.groupby(n1.date.dt.year).agg(obs=("y_true","size"), zero_share=("y_true", lambda x:(x==0).mean()), flat_share=("flat_day","mean"))
sh.loc["All"] = [len(n1), (n1.y_true==0).mean(), n1.flat_day.mean()]
sh.to_csv(f"{outdir}/zero_flat_shares.csv")
# daily share of panel stocks in a flat run (whole 2018-2025 sample)
daily = D.groupby("Date").flat_day.mean()
daily.groupby(daily.index.year).agg(["mean","max"]).to_csv(f"{outdir}/daily_flat_share_by_year.csv")
print(dmall.round(3).to_string()); print(pd.DataFrame(r2rows).round(5)); print(pd.DataFrame(ptrows).round(4)); print(sh.round(3))
