# Seed: none needed (deterministic rule).
"""Rule-based (non-HMM) regime label: percentile rank of trailing 20-day realized DSEX volatility within the
expanding, point-in-time distribution of all values up to and including that day.
Normal: bottom 70%; High-Volatility: next 25%; Stress: top 5%. No randomness.
usage: rule_regime.py <00DSEX.csv> <out_csv> [start_date]"""
import sys, numpy as np, pandas as pd
src, out = sys.argv[1:3]; start = sys.argv[3] if len(sys.argv) > 3 else None
d = pd.read_csv(src, parse_dates=["Date"]).sort_values("Date")
if start: d = d[d.Date >= start]
r = np.log(d.Close).diff(); v = r.rolling(20).std()
pct = v.expanding().apply(lambda x: (x <= x[-1]).mean(), raw=True)
d["regime"] = np.select([pct > 0.95, pct > 0.70], [2, 1], 0); d.loc[v.isna(), "regime"] = np.nan
d = d.dropna(subset=["regime"]); d["regime"] = d.regime.astype(int)
d[["Date","regime"]].to_csv(out, index=False)
w = d[(d.Date >= "2018-01-01") & (d.Date <= "2025-12-31")]
print(w.regime.value_counts().sort_index().to_string(), len(w))
