# Seed: none needed; the Random panel is the fixed ticker list from the original seed-42 draw.
import sys, os, pandas as pd
adj, outdir = sys.argv[1:3]
FIXED = {"BSRMLTD":"Engineering/Steel","BSRMSTEEL":"Engineering/Steel","DHAKABANK":"Banking","EBL":"Banking","GP":"Telecommunications",
 "IBNSINA":"Pharmaceuticals","NBL":"Banking","OLYMPIC":"Food & Allied","RENATA":"Pharmaceuticals","ROBI":"Telecommunications","SQURPHARMA":"Pharmaceuticals","TITASGAS":"Fuel & Power"}
RANDOM = {"ONEBANKPLC":"Banking","RAKCERAMIC":"Ceramics","IFIC":"Banking","SHYAMPSUG":"Food & Allied","ILFSL":"Financial Institutions","APEXTANRY":"Tannery"}
SCOPE = {"Banking":"BRACBANK CITYBANK DUTCHBANGL ISLAMIBANK","Pharmaceuticals":"BXPHARMA ACMELAB","Cement":"LHB CONFIDCEM HEIDELBCEM",
 "Insurance":"DELTALIFE RUPALILIFE MEGHNALIFE GREENDELT","Fuel & Power":"UPGDCL SUMITPOWER POWERGRID","Financial Institutions":"IDLC LANKABAFIN",
 "Consumer Goods":"RECKITTBEN MARICO","Conglomerate/Tobacco":"BATBC BEXIMCO","Ceramics":"SPCERAMICS","IT/Technology":"AAMRANET"}
NEW = {t:s for s,ts in SCOPE.items() for t in ts.split()}
def load(tmap):
    parts = []
    for t, s in tmap.items():
        d = pd.read_csv(os.path.join(adj, f"{t}.csv"), parse_dates=["Date"])
        d = d[(d.Date >= "2018-01-01") & (d.Date <= "2025-12-31")]
        parts.append(d.assign(Ticker=t, Sector=s))
    return pd.concat(parts)[["Sector","Ticker","Date","Open","High","Low","Close","Volume"]]
R = load(RANDOM); N = load(NEW)
F = load(FIXED)
# unadjusted prices (sibling folder) are needed by the floor-price proxy
unadj = os.path.join(os.path.dirname(os.path.normpath(adj)), "Company Separated UnAdjusted Data")
raw = pd.concat([pd.read_csv(os.path.join(unadj, f"{t}.csv"), parse_dates=["Date"]).assign(Ticker=t) for t in FIXED])
raw = raw.rename(columns={c: f"Raw_{c}" for c in ["Open","High","Low","Close"]})[["Ticker","Date","Raw_Open","Raw_High","Raw_Low","Raw_Close"]]
F = F.merge(raw, on=["Ticker","Date"], how="left")
F.to_csv(f"{outdir}/panel_fixed.csv", index=False)
R.to_csv(f"{outdir}/panel_random.csv", index=False); N.to_csv(f"{outdir}/panel_new24.csv", index=False)
pd.concat([F[R.columns], R, N]).to_csv(f"{outdir}/panel_scope42.csv", index=False)
A = pd.concat([F[R.columns].assign(Panel="Fixed"), R.assign(Panel="Random"), N.assign(Panel="Scope-Expansion (new)")])
adtv = A.assign(v=A.Close*A.Volume).groupby(["Ticker","Sector","Panel"]).v.mean().div(1e6).round(1).reset_index()
adtv.to_csv(f"{outdir}/adtv.csv", index=False); print(adtv.to_string()); print(R.groupby("Ticker").size(), N.groupby("Ticker").size().describe())
