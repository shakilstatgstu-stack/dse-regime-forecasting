"""Daily market-wide liquidity measures from all equity tickers (adjusted data)."""
import sys, os, numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]
meta = pd.read_csv(os.path.join(root, "metadata", "company_metadata.csv"))
eq = meta[meta.Instrument_Type == "Equity"].Ticker
parts = []
for t in eq:
    f = os.path.join(root, "Company Separated Adjusted Data", f"{t}.csv")
    if not os.path.exists(f): continue
    d = pd.read_csv(f, parse_dates=["Date"]).sort_values("Date")
    d = d[(d.Date >= "2012-01-01")]
    d["r"] = np.log(d.Close).diff(); d["val"] = d.Close * d.Volume
    d["amihud"] = d.r.abs() / d.val.where(d.val > 0) * 1e6
    parts.append(d[["Date", "r", "val", "amihud"]].assign(T=t))
A = pd.concat(parts).dropna(subset=["r"])
g = A.groupby("Date")
M = pd.DataFrame({"n": g.size(), "zero_share": g.r.apply(lambda x: (x == 0).mean()),
                  "log_amihud": np.log(g.amihud.median()), "log_value": np.log(g.val.sum())})
M.to_csv(out); print(M.describe().round(3)); print(M.loc["2023"].mean().round(3))
