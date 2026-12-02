"""Appendix Tables A4 (RMSE levels) and A5 (zero-return and floor-proxy shares by year). Usage: python src/appendix_tables.py <outdir>"""
import sys, pandas as pd, numpy as np
OUT = sys.argv[1]
P={'fixed':'Fixed (12)','random':'Random (6)','new24':'New 24','scope42':'Scope-Exp. (42)'}
# RMSE levels (x100), pooled models and Naive, plus regime modes
rows=[]
for p,lab in P.items():
    d=pd.read_csv(f'{OUT}/preds_{p}.csv',usecols=['horizon','model','mode','y_true','y_pred'])
    g=d.groupby(['horizon','model','mode']).apply(lambda x: np.sqrt(((x.y_true-x.y_pred)**2).mean())*100).rename(lab)
    rows.append(g)
R=pd.concat(rows,axis=1); R.to_csv(f'{OUT}/rmse_levels.csv'); print(R.round(3).to_string())
# zero-return and floor-proxy share by year and panel
out={}
for p,lab in P.items():
    D=pd.read_csv(f'{OUT}/panel_{p}.csv',parse_dates=['Date']).sort_values(['Ticker','Date'])
    c='Raw_Close' if 'Raw_Close' in D else 'Close'
    D['z']=D.groupby('Ticker')[c].diff().eq(0)
    def runflag(g):
        same=g[c].diff().eq(0); rid=(~same).cumsum(); L=same.groupby(rid).transform('sum')+1
        return (L>=5)
    D['fl']=D.groupby('Ticker',group_keys=False).apply(runflag)
    D=D[D.Date>='2018-01-02']
    out[(lab,'zero')]=D.groupby(D.Date.dt.year).z.mean()*100
    out[(lab,'floor')]=D.groupby(D.Date.dt.year).fl.mean()*100
Z=pd.DataFrame(out); Z.to_csv(f'{OUT}/zero_floor_by_year.csv'); print(Z.round(0).to_string())
