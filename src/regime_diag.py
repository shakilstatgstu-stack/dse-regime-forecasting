# Seed: hmmlearn GaussianHMM random_state=1 (see README, "Seeds").
import sys, numpy as np, pandas as pd, warnings
sys.path.insert(0, sys.argv[4]); from regime import load_dsex, walk_forward
from hmmlearn.hmm import GaussianHMM
warnings.filterwarnings("ignore"); import logging; logging.getLogger("hmmlearn").setLevel(logging.ERROR)
dsex_path, fixed_path, liq_path = sys.argv[1], sys.argv[2], sys.argv[3]; out = sys.argv[5]
d = load_dsex(dsex_path); X = d.ret.values.reshape(-1,1); dates = d.Date
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); ks = np.union1d(a, b); n = len(a)
    po = (a == b).mean(); pe = sum((a == k).mean()*(b == k).mean() for k in ks); return po, pe, (po-pe)/(1-pe)
res = {}
# ---- 1. common parameters: filtered vs smoothed from ONE full-sample fit ----
m = GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, random_state=1).fit(X)
order = np.argsort(m.covars_[:,0,0]); inv = {old:new for new,old in enumerate(order)}
sm = m.predict_proba(X); sm_lab = np.array([inv[i] for i in sm.argmax(1)])
filt_lab = np.array([inv[int(np.argmax(m.predict_proba(X[:t+1])[-1]))] for t in range(len(X))])
vit = np.array([inv[i] for i in m.predict(X)])
win = (dates >= "2018-01-01") & (dates <= "2025-12-31")
for lab, mask in [("full history", np.ones(len(X), bool)), ("2018-2025", win.values)]:
    po, pe, k = kappa(filt_lab[mask], sm_lab[mask]); res[f"common params filtered vs smoothed, {lab}"] = (po, k)
# original comparison reproduced: rolling filtered vs full-sample Viterbi
wf, _ = walk_forward(X)
v = wf >= 0
po, pe, k = kappa(wf[v], vit[v]); res["rolling filtered vs full-sample Viterbi (original Fig. 2)"] = (po, k)
pd.crosstab(pd.Series(vit[v], name="viterbi"), pd.Series(wf[v], name="filtered")).to_csv(f"{out}/fig2_counts.csv")   # Figure 2 cells (0 Normal, 1 High-Vol, 2 Stress)
po, pe, k = kappa(wf[v], filt_lab[v]); res["rolling filtered vs full-sample filtered"] = (po, k)
# ---- 2. refit stability: label overlapping days with consecutive refits ----
_, _, models = walk_forward(X, return_models=True)
agree = []
for (t1, m1, o1), (t2, m2, o2) in zip(models[:-1], models[1:]):
    ov = X[t2-500:t1]   # days in both training windows
    l1 = np.array([o1[i] for i in m1.predict_proba(ov).argmax(1)]); l2 = np.array([o2[i] for i in m2.predict_proba(ov).argmax(1)])
    agree.append(((l1 == l2).mean(), kappa(l1, l2)[2]))
agree = np.array(agree); res["consecutive refits, same overlapping days: mean agreement, mean kappa"] = tuple(agree.mean(0))
res["consecutive refits: min agreement"] = (agree[:,0].min(), np.nan)
# ---- 3. spells and sensitivity (2018-2025 window) ----
def spells(l):
    s = pd.Series(l); r = (s != s.shift()).cumsum(); g = s.groupby(r).agg(["first","size"])
    return g.groupby("first")["size"].agg(["count","mean","median","max"])
sens = []
for K in (2,3,4):
    for W in (250,500,750):
        lab, _ = walk_forward(X, n_states=K, window=W)
        w = lab[win.values]; w = w[w >= 0]
        sh = [(w == k).mean() for k in range(K)]
        sp = spells(w); base_ag = (lab[win.values] == wf[win.values]).mean() if K == 3 else np.nan
        sens.append(dict(K=K, window=W, **{f"share_state{k}": sh[k] for k in range(K)}, n_spells=int(sp["count"].sum()),
                         median_spell=float(np.median(np.concatenate([[x]*0 for x in []]) if False else sp["median"].min())),
                         mean_spell=float(len(w)/sp["count"].sum()), agree_with_base=base_ag))
pd.DataFrame(sens).to_csv(f"{out}/regime_sensitivity.csv", index=False)
spells(wf[win.values]).to_csv(f"{out}/regime_spells_2018_2025.csv")
# ---- 4. floor cross-tab ----
F = pd.read_csv(fixed_path, parse_dates=["Date"]).sort_values(["Ticker","Date"])
def fr(g):
    same = g.Raw_Close.diff().eq(0); rid = (~same).cumsum(); L = same.groupby(rid).transform("sum")+1
    return g.assign(flat=L >= 5)
F = pd.concat([fr(g) for _, g in F.groupby("Ticker")])
share = F.groupby("Date").flat.mean()
R = pd.DataFrame({"Date": dates, "regime": wf}).set_index("Date")
R = R[(R.index >= "2018-01-01") & (R.index <= "2025-12-31")].join(share.rename("floor_share"))
R["floor_day"] = R.floor_share >= 0.5
ct = pd.crosstab(R.regime.map({0:"Normal",1:"High-Volatility",2:"Stress"}), R.floor_day, margins=True); ct.to_csv(f"{out}/regime_vs_floor.csv")
# ---- 5. liquidity-augmented HMM ----
L = pd.read_csv(liq_path, parse_dates=["Date"]).set_index("Date")
Z = d.set_index("Date")[["ret"]].join(L[["zero_share","log_value"]]).dropna()
Zx = Z.values; Zs = (Zx - Zx.mean(0))/Zx.std(0)   # global scaling only for numerical conditioning
n = len(Zs); lab = np.full(n, -1); mdl = None
for t in range(500, n):
    if (t-500) % 60 == 0 or mdl is None:
        mdl = GaussianHMM(n_components=3, covariance_type="diag", n_iter=150, random_state=1).fit(Zs[t-500:t])
        o = {old:new for new,old in enumerate(np.argsort(mdl.means_[:,1]))}   # order by mean zero-return share
    lab[t] = o[int(np.argmax(mdl.predict_proba(Zs[t-500:t])[-1]))]
LQ = pd.DataFrame({"liq_regime": lab}, index=Z.index); LQ.to_csv(f"{out}/liquidity_regime.csv")
R = R.join(LQ)
ct2 = pd.crosstab(R.liq_regime.map({0:"Liquid",1:"Intermediate",2:"Illiquid"}), R.floor_day, margins=True); ct2.to_csv(f"{out}/liqregime_vs_floor.csv")
ct3 = pd.crosstab(R.regime, R.liq_regime); ct3.to_csv(f"{out}/regime_vs_liqregime.csv")
yr = R.groupby(R.index.year).agg(floor_share=("floor_share","mean"), hv_or_stress=("regime", lambda x:(x>0).mean()), illiquid=("liq_regime", lambda x:(x==2).mean()))
yr.to_csv(f"{out}/regimes_by_year.csv")
for k,v in res.items(): print(k, np.round(v,3))
print(pd.DataFrame(sens).round(3).to_string()); print(spells(wf[win.values])); print(ct); print(ct2); print(ct3); print(yr.round(3))
pd.DataFrame(res, index=["agreement","kappa"]).T.to_csv(f"{out}/regime_agreement.csv")
