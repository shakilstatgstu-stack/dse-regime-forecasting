# Seed: hmmlearn GaussianHMM random_state=1 (see README, "Seeds").
"""HMM state persistence (Appendix Table A7): transition matrix averaged over the rolling refits
(states ordered by variance), its range across refits, and the empirical transition frequencies of the
daily filtered labels in 2018-2025. usage: regime_transitions.py <00DSEX.csv> <dsex_regime.csv> <out.csv>"""
import sys, numpy as np, pandas as pd, warnings, logging
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from regime import load_dsex, walk_forward
warnings.filterwarnings("ignore"); logging.getLogger("hmmlearn").setLevel(logging.ERROR)
d = load_dsex(sys.argv[1]); X = d.ret.values.reshape(-1, 1)
_, _, models = walk_forward(X, return_models=True)
A = []
for t, m, o in models:
    inv = np.array([old for new, old in sorted((nw, od) for od, nw in o.items())])   # new index -> old index
    A.append(m.transmat_[np.ix_(inv, inv)])
A = np.array(A); names = ["Normal", "High-Volatility", "Stress"]
R = pd.read_csv(sys.argv[2], parse_dates=["Date"]); R = R[(R.Date >= "2018-01-01") & (R.Date <= "2025-12-31")]
lab = R.regime.values; E = np.zeros((3, 3))
for a, b in zip(lab[:-1], lab[1:]): E[a, b] += 1
E = E / E.sum(axis=1, keepdims=True)
rows = []
for i in range(3):
    for j in range(3):
        rows.append(dict(from_state=names[i], to_state=names[j], model_mean=A[:, i, j].mean(), model_min=A[:, i, j].min(),
                         model_max=A[:, i, j].max(), empirical_2018_2025=E[i, j]))
out = pd.DataFrame(rows); out.to_csv(sys.argv[3], index=False)
print(f"{len(A)} refits"); print(out.round(3).to_string(index=False))
for i in range(3): print(names[i], "expected duration (model mean p_ii):", round(1/(1-A[:, i, i].mean()), 1), "days; empirical:", round(1/(1-E[i, i]), 2))
