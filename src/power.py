"""Power of the Sharpe-ratio and out-of-sample R^2 tests (Section 4.5, first part).
usage: power.py <preds_fixed.csv>      (no random numbers)"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
P = pd.read_csv(sys.argv[1], parse_dates=["date"]); P = P[(P.horizon == 1) & (P["mode"] == "pooled")]
T = P.date.nunique(); yrs = T/252; z = norm.ppf(0.975); zb = norm.ppf(0.80)
se = np.sqrt(1/yrs)   # SE of an annualized Sharpe ratio near zero (Lo 2002)
print(f"test days {T}, years {yrs:.2f}, SE(Sharpe) {se:.3f}, Sharpe detectable with 80% power {(z+zb)*se:.2f}")
for s in (0.5, 1.0):
    print(f"power at Sharpe {s}: {norm.cdf(s/se - z) + norm.cdf(-s/se - z):.2f}")
n_st = P[P.model == "Naive"].groupby("date").ticker.nunique().median()
print(f"R2_OS detectable with 80% power: one stock {(z+zb)**2/T:.4%}, {int(n_st)} independent stocks {(z+zb)**2/(T*n_st):.4%}")
