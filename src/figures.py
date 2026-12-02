"""Figures 1-3 of the manuscript, at 300 DPI.
usage: figures.py <dsex_regime.csv> <daily_net_fixed.csv> <fig2_counts.csv> <outdir>
Figure 2 cross-tabulates the rolling filtered labels against a separate full-history Viterbi fit
(cell counts written by regime_diag.py to fig2_counts.csv)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
regf, dailyf, cntf, out = sys.argv[1:5]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Normal": "#3f8f5f", "High-Volatility": "#f0a05a", "Stress": "#b0283c"}
DPI = 300
import os; os.makedirs(out, exist_ok=True)
# ---- Figure 1: DSEX coloured by filtered regime ----
R = pd.read_csv(regf, parse_dates=["Date"]); R = R[(R.Date >= "2018-01-01") & (R.Date <= "2025-12-31")]
fig, ax = plt.subplots(2, 1, figsize=(11, 7))
for a, d, s, title in [(ax[0], R, 6, "DSEX index coloured by filtered regime, 2018–2025"),
                       (ax[1], R[(R.Date >= "2019-11-01") & (R.Date <= "2020-11-30")], 18, "COVID-19 episode, November 2019 – November 2020")]:
    a.plot(d.Date, d.Close, color="0.75", lw=0.6, zorder=1)
    for k, c in COL.items():
        m = d.regime_name == k; a.scatter(d.Date[m], d.Close[m], s=s, color=c, label=f"{k} ({int(m.sum())} days)", zorder=2)
    a.set_title(title); a.set_ylabel("DSEX level"); a.grid(alpha=0.3); a.legend(loc="upper left", fontsize=8, markerscale=1.5)
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(); fig.savefig(f"{out}/01_regime_price_chart.png", dpi=DPI); plt.close(fig)
# ---- Figure 2: rolling filtered vs full-history Viterbi labels (full DSEX history, 2,671 days) ----
lab = ["High-Volatility", "Normal", "Stress"]
ct = pd.read_csv(cntf, index_col=0); ct.index = ct.index.astype(int); ct.columns = ct.columns.astype(int)
M = ct.reindex(index=[1, 0, 2], columns=[1, 0, 2], fill_value=0).values   # rows: Viterbi; columns: filtered (HV, Normal, Stress)
n = M.sum(); po = np.trace(M) / n; pe = (M.sum(0) * M.sum(1)).sum() / n**2; kappa = (po - pe) / (1 - pe)
fig, a = plt.subplots(figsize=(5.6, 4.6))
im = a.imshow(M, cmap="Blues")
for i in range(3):
    for j in range(3): a.text(j, i, f"{M[i,j]:,}", ha="center", va="center", color="white" if M[i, j] > 600 else "black", fontsize=11)
a.set_xticks(range(3), lab); a.set_yticks(range(3), lab)
a.set_xlabel("Rolling filtered label (point in time)"); a.set_ylabel("Full-history Viterbi label (separate fit)")
a.set_title(f"Label agreement, full DSEX history\n({n:,} days; Cohen's κ = {kappa:.2f})", fontsize=10)
fig.colorbar(im, ax=a, fraction=0.046, pad=0.04); fig.tight_layout(); fig.savefig(f"{out}/04_filtered_vs_smoothed.png", dpi=DPI); plt.close(fig)
print("Figure 2 kappa", round(kappa, 3), "agreement", round(po, 3))
# ---- Figure 3: wealth and drawdown, Fixed panel, common window, cash at the risk-free rate ----
D = pd.read_csv(dailyf, index_col=0, parse_dates=True)
names = {c: c.replace(" Regime-Cond.", " regime-conditioned").replace(", thr 0)", ", no threshold)") for c in D.columns}
style = {"Buy-and-Hold": ("black", "-"), "MA-Crossover (10/50)": ("0.5", "--")}
pal = ["#1f77b4", "#d62728", "#9467bd", "#2ca02c"]
W = (1 + D.clip(lower=-0.99)).cumprod(); DD = W / W.cummax() - 1
fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
i = 0
for c in D.columns:
    col, ls = style.get(c, (None, "-"))
    if col is None: col = pal[i]; i += 1
    ax[0].plot(W.index, W[c], color=col, ls=ls, lw=1.3, label=names[c]); ax[1].plot(DD.index, 100 * DD[c], color=col, ls=ls, lw=1.0)
ax[0].set_yscale("log"); ax[0].set_ylabel("Wealth per unit invested (log scale)"); ax[0].axhline(1, color="0.6", lw=0.6)
ax[0].set_title("Fixed panel, common window (Feb 2020 – Dec 2025), net of costs, cash at the 7% risk-free rate")
ax[0].legend(fontsize=8, loc="lower left"); ax[0].grid(alpha=0.3)
ax[1].set_ylabel("Drawdown (%)"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{out}/02_equity_drawdown.png", dpi=DPI); plt.close(fig)
print((W.iloc[-1]).round(4).to_string())
