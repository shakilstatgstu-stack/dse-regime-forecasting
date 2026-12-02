# Seed: none needed.
"""Add unadjusted prices (Raw_Open..Raw_Close) to a panel, for the floor-price proxy in the other-panel robustness checks.
usage: add_raw.py <panel_csv> <UnAdjusted data folder> <out_csv>"""
import sys, os, pandas as pd
src, unadj, out = sys.argv[1:4]
P = pd.read_csv(src, parse_dates=["Date"])
raw = pd.concat([pd.read_csv(os.path.join(unadj, f"{t}.csv"), parse_dates=["Date"]).assign(Ticker=t) for t in P.Ticker.unique()])
raw = raw.rename(columns={c: f"Raw_{c}" for c in ["Open","High","Low","Close"]})[["Ticker","Date","Raw_Open","Raw_High","Raw_Low","Raw_Close"]]
P.merge(raw, on=["Ticker","Date"], how="left").to_csv(out, index=False)
