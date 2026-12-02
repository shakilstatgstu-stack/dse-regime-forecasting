#!/usr/bin/env python3
"""Regenerate every table and figure of the paper from the Mendeley dataset.

usage:  python run_all.py "<Mendeley dataset folder>" [outdir]

Seeds (all fixed; no other source of randomness is used):
  HMM (hmmlearn GaussianHMM)          random_state=1   src/regime.py, src/regime_diag.py, src/regime_transitions.py
  LinearSVR, LightGBM                 random_state=1   src/forecast_panel.py, src/rerun_fixed.py, src/ablation.py, src/shap_check.py
  R2_OS block bootstrap               default_rng(42)  src/dm_panel.py, src/analyses_fixed.py
  Sharpe-difference block bootstrap   default_rng(7)   src/backtest.py
  LSTM (torch)                        torch.manual_seed(1), numpy default_rng(1)   src/lstm_panel.py (seeds 2 and 3: diagnostic)
  Random panel                        fixed ticker list from the original seed-42 draw (src/build_panels.py)
Steps run one at a time: LightGBM/OpenMP jobs in parallel thrash the CPU.
"""
import os, sys, subprocess, shutil, time
if len(sys.argv) < 2: sys.exit(__doc__)
MEND = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
ADJ = os.path.join(MEND, "Company Separated Adjusted Data"); DSEX = os.path.join(ADJ, "00DSEX.csv")
for d in ("diag", "dm", "bt", "fixed", "figs", "lstm", "rob", "rule", "bt_aligned"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"), PYTHONHASHSEED="0")
o = lambda *p: os.path.join(OUT, *p)
def run(*args, stdout=None, append=False):
    t = time.time(); print("$ python", " ".join(args), flush=True)
    with (open(stdout, "a" if append else "w") if stdout else open(os.devnull, "w")) as fh:
        subprocess.run([sys.executable, *args], check=True, env=env, stdout=fh if stdout else None)
    print(f"  done in {time.time()-t:.0f}s", flush=True)
# 1-4. Regimes, market liquidity, panels, regime diagnostics (filtered vs smoothed, 250/750-day windows,
#      2/4 states, spells, floor proxy, liquidity-augmented HMM, Figure 2 counts)
run("src/regime.py", DSEX, o("dsex_regime.csv"))
run("src/market_liquidity.py", MEND, o("market_liq.csv"))
run("src/build_panels.py", ADJ, OUT)
run("src/regime_diag.py", DSEX, o("panel_fixed.csv"), o("market_liq.csv"), "src", o("diag"))
shutil.copy(o("diag", "liquidity_regime.csv"), o("liq_regime.csv"))
run("src/regime_transitions.py", DSEX, o("dsex_regime.csv"), o("diag", "regime_transitions.csv"), stdout=o("diag", "regime_transitions.txt"))   # Table A7
# 5-7. Per panel: forecasts (pooled, regime feature, liquidity-regime feature, per regime), DM/Holm/R2_OS (Table 1, A3),
#      backtests over the common window, hysteresis grid, selection-period-only out-of-sample test (Table 4)
for p in ("fixed", "random", "new24", "scope42"):
    run("src/forecast_panel.py", o(f"panel_{p}.csv"), o("dsex_regime.csv"), o("liq_regime.csv"), o(f"preds_{p}.csv"))
    run("src/dm_panel.py", o(f"preds_{p}.csv"), p, o("dm"))
    run("src/backtest.py", o(f"panel_{p}.csv"), o(f"preds_{p}.csv"), o("dsex_regime.csv"), o("bt"), p, stdout=o("bt", f"log_{p}.txt"))
# 8. Fixed-panel reproduction of the original pipeline: Table 2, ablation (Table 3), PT tests, RSI-50 and vol-scaled variants, SHAP
F = o("panel_fixed.csv")
run("src/rerun_fixed.py", F, o("fixed", "preds_base.csv"))
run("src/analyses_fixed.py", o("fixed", "preds_base.csv"), F, o("fixed"))
run("src/pt_clustered.py", o("fixed", "preds_base.csv"), stdout=o("fixed", "pt_clustered.txt"))
run("src/ablation.py", F, stdout=o("fixed", "ablation_dm.txt"))
if os.path.exists(o("fixed", "robustness_dm.txt")): os.remove(o("fixed", "robustness_dm.txt"))
for v in ("rsi50", "volscaled"):
    run("src/rerun_fixed.py", F, o("fixed", f"preds_{v}.csv"), v)
    run("src/dm_only.py", o("fixed", f"preds_{v}.csv"), v, stdout=o("fixed", "robustness_dm.txt"), append=True)
run("src/shap_check.py", F, o("dsex_regime.csv"), stdout=o("fixed", "shap_ranking.txt"))
# 9. Power (Section 4.5): Sharpe and R2_OS thresholds; minimum detectable effect of the regime test
run("src/power.py", o("preds_fixed.csv"), stdout=o("fixed", "power.txt"))
run("src/mde_regime.py", o("preds_fixed.csv"), stdout=o("fixed", "mde_regime.txt"))
# 10. Appendix Tables A4 (RMSE levels) and A5 (zero-return and floor-proxy shares)
run("src/appendix_tables.py", OUT)
# 11. Figures 1-3 at 300 dpi
run("src/figures.py", o("dsex_regime.csv"), o("bt", "daily_net_fixed.csv"), o("diag", "fig2_counts.csv"), o("figs"))
# 12. LSTM on every panel (Table A10) with the 17-comparison Holm family; diagnostics: sequence ending at t-1,
#     seeds 2 and 3, and a ridge regression on the same return sequence (Section 4.2)
UNADJ = os.path.join(MEND, "Company Separated UnAdjusted Data")
for p in ("fixed", "random", "new24", "scope42"):
    run("src/lstm_panel.py", o(f"panel_{p}.csv"), o("dsex_regime.csv"), o("liq_regime.csv"), o("lstm", f"lstm_{p}.csv"), stdout=o("lstm", f"log_{p}.txt"))
    run("src/lstm_dm.py", o(f"preds_{p}.csv"), o("lstm", f"lstm_{p}.csv"), p, o("lstm"), stdout=o("lstm", f"dm_{p}.txt"))
for p in ("random", "new24", "scope42"):
    run("src/lstm_panel.py", o(f"panel_{p}.csv"), o("dsex_regime.csv"), o("liq_regime.csv"), o("lstm", f"shift1_{p}.csv"), "1", "1", "1", stdout=o("lstm", f"shift1_{p}.txt"))
    for sd in ("2", "3"):
        run("src/lstm_panel.py", o(f"panel_{p}.csv"), o("dsex_regime.csv"), o("liq_regime.csv"), o("lstm", f"seed{sd}_{p}.csv"), "0", sd, "1", stdout=o("lstm", f"seed{sd}_{p}.txt"))
    run("src/ar_check.py", o(f"panel_{p}.csv"), o(f"preds_{p}.csv"), stdout=o("lstm", f"ar_check_{p}.txt"))
# 13. The Fixed-panel robustness checks of Table 2 on the other panels (Table A11)
for p in ("random", "new24", "scope42"):
    d = o("rob", p); os.makedirs(d, exist_ok=True); PR = o("rob", f"panel_{p}_raw.csv")
    run("src/add_raw.py", o(f"panel_{p}.csv"), UNADJ, PR)
    run("src/rerun_fixed.py", PR, os.path.join(d, "preds_base.csv"))
    run("src/analyses_fixed.py", os.path.join(d, "preds_base.csv"), PR, d, stdout=os.path.join(d, "analyses.txt"))
    run("src/pt_clustered.py", os.path.join(d, "preds_base.csv"), stdout=os.path.join(d, "pt_clustered.txt"))
    if os.path.exists(os.path.join(d, "robustness_dm.txt")): os.remove(os.path.join(d, "robustness_dm.txt"))
    for v in ("rsi50", "volscaled"):
        run("src/rerun_fixed.py", PR, os.path.join(d, f"preds_{v}.csv"), v)
        run("src/dm_only.py", os.path.join(d, f"preds_{v}.csv"), v, stdout=os.path.join(d, "robustness_dm.txt"), append=True)
# 14. Rule-based (non-HMM) regime detector in place of the HMM label (Table A12)
run("src/rule_regime.py", DSEX, o("rule", "rule_regime.csv"), stdout=o("rule", "composition.txt"))
for p in ("fixed", "random", "new24", "scope42"):
    run("src/forecast_panel.py", o(f"panel_{p}.csv"), o("rule", "rule_regime.csv"), o("liq_regime.csv"), o("rule", f"preds_{p}.csv"))
    run("src/dm_panel.py", o("rule", f"preds_{p}.csv"), p, o("rule"))
# 15. Backtest timing check: positions aligned to the forecast day (Table A13)
for p in ("fixed", "random", "new24", "scope42"):
    run("src/backtest.py", o(f"panel_{p}.csv"), o(f"preds_{p}.csv"), o("dsex_regime.csv"), o("bt_aligned"), p, "aligned", stdout=o("bt_aligned", f"log_{p}.txt"))
print("all outputs in", OUT)
