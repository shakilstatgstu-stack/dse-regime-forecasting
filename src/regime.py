# Seed: hmmlearn GaussianHMM random_state=1 (see README, "Seeds").
"""Walk-forward 3-state Gaussian HMM on DSEX returns (Code Appendix step 5), plus extras."""
import sys, numpy as np, pandas as pd, warnings
from hmmlearn.hmm import GaussianHMM
warnings.filterwarnings("ignore")
def load_dsex(path):
    d = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    d["ret"] = d["Close"].pct_change(); return d.dropna(subset=["ret"]).reset_index(drop=True)
def walk_forward(X, n_states=3, window=500, refit=60, seed=1, return_models=False):
    n = len(X); lab = np.full(n, -1); prob = np.full((n, n_states), np.nan); models = []
    model = None
    for t in range(window, n):
        if (t - window) % refit == 0 or model is None:
            tr = X[t-window:t]
            model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=150, random_state=seed).fit(tr)
            # order states by variance of first emission (returns)
            order = {old: new for new, old in enumerate(np.argsort(model.covars_[:, 0, 0] if model.covars_.ndim == 3 else model.covars_[:, 0]))}
            models.append((t, model, order))
        p = model.predict_proba(X[t-window:t])[-1]   # forward-filtered prob of last obs in window = smoothed at endpoint
        pr = np.zeros(n_states)
        for old, new in order.items(): pr[new] = p[old]
        prob[t] = pr; lab[t] = int(np.argmax(pr))
    return (lab, prob, models) if return_models else (lab, prob)
if __name__ == "__main__":
    d = load_dsex(sys.argv[1]); X = d["ret"].values.reshape(-1, 1)
    lab, prob = walk_forward(X)
    d["regime"] = lab; d["confidence"] = prob.max(axis=1)
    out = d[d.regime >= 0][["Date", "Close", "ret", "regime", "confidence"]]
    out["regime_name"] = out.regime.map({0: "Normal", 1: "High-Volatility", 2: "Stress"})
    out.to_csv(sys.argv[2], index=False)
    w = out[(out.Date >= "2018-01-01") & (out.Date <= "2025-12-31")]
    print(w.regime_name.value_counts()); print(len(out))
