# Regime-conditioned ML forecasts and trading rules on the Dhaka Stock Exchange

Analysis code for the paper *Regime Conditioned Machine Learning Forecasts and Trading Rules on the Dhaka Stock Exchange* (revision submitted to *Discover Artificial Intelligence*).

## Data

Raw prices are **not** included in this repository. Download the *Dhaka Stock Exchange End-of-Day Financial Dataset* from Mendeley Data:

> https://doi.org/10.17632/23553sm4tn.4

The scripts use the `Company Separated Adjusted Data/` folder, which includes the DSEX index as `00DSEX.csv`, and `metadata/company_metadata.csv`.

All four panels (Fixed 12, Random 6, New 24 and Scope 42 securities, 2018–2025) are built from that dataset by `src/build_panels.py`. The Fixed panel also takes unadjusted closes from `Company Separated UnAdjusted Data/`, which the floor-price proxy uses; step 13 adds them to the other panels for the same purpose.

## Environment

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code was tested with Python 3.13.18 on Linux (x86-64), with the exact package versions pinned in `requirements.txt`. Results can differ in the last decimal on other platforms or BLAS builds.

## Seeds

Every source of randomness has a fixed seed, stated at the top of each script that uses one:

| Component | Seed | Scripts |
|---|---|---|
| Gaussian HMM (hmmlearn) | `random_state=1` | `regime.py`, `regime_diag.py`, `regime_transitions.py` |
| LinearSVR, LightGBM | `random_state=1` | `forecast_panel.py`, `rerun_fixed.py`, `ablation.py`, `shap_check.py` |
| Stationary block bootstrap of R²_OS | `numpy.random.default_rng(42)` | `dm_panel.py`, `analyses_fixed.py` |
| Stationary block bootstrap of Sharpe-ratio differences | `numpy.random.default_rng(7)` | `backtest.py` |
| LSTM (PyTorch) | `torch.manual_seed(1)`, `numpy.random.default_rng(1)` before each fold and mode (seeds 2 and 3 in the diagnostic runs) | `lstm_panel.py` |
| Stationary block bootstrap of the LSTM's R²_OS | `numpy.random.default_rng(42)` | `lstm_dm.py` |
| Random panel | fixed ticker list from the original seed-42 draw | `build_panels.py` |

`run_all.py` also sets `PYTHONHASHSEED=0` and `OMP_NUM_THREADS=4`.

## Run order

`python run_all.py "<Mendeley dataset folder>" [outdir]` runs everything, one step at a time (running LightGBM jobs in parallel causes OpenMP thrashing), in this order:

| Step | Script | What it does | Output (in `outdir`) |
|---|---|---|---|
| 1 | `src/regime.py` | Walk-forward 3-state Gaussian HMM on DSEX daily returns (500-day window, refit every 60 days, states ordered by variance, filtered label) | `dsex_regime.csv` |
| 2 | `src/market_liquidity.py` | Daily market zero-return share, Amihud illiquidity and log traded value | `market_liq.csv` |
| 3 | `src/build_panels.py` | Fixed (12), Random (6), New (24) and Scope (42) panels; ADTV table | `panel_*.csv`, `adtv.csv` |
| 4 | `src/regime_diag.py` | Filtered vs smoothed label agreement (Cohen's kappa) and Figure 2 counts, stability across refits, 250- and 750-day windows and 2- and 4-state models, regime spells, floor-price proxy (a run of 5 or more unchanged closes), liquidity-augmented HMM | `diag/*.csv`, `liq_regime.csv` |
| 4b | `src/regime_transitions.py` | Fitted transition matrices averaged over the rolling refits and empirical label transitions (Table A7) | `diag/regime_transitions.csv` |
| 5 | `src/forecast_panel.py` | Walk-forward Naive, Ridge-LR, LinearSVR and LightGBM at h = 1 and 5 in four modes: pooled, regime feature, liquidity-regime feature, per regime | `preds_*.csv` |
| 6 | `src/dm_panel.py` | Diebold-Mariano tests on the date-averaged loss (Newey-West HAC, HLN correction, Holm correction within each panel and horizon); OOS R² with block-bootstrap CIs | `dm/dm_*.csv`, `dm/r2_*.csv` |
| 7 | `src/backtest.py` | Long/flat backtests with DSE costs, square-root slippage and a liquidity cap, over the common window with cash at the risk-free rate (Table 4) and under the original specification (Table A6); hysteresis × cost-threshold grid; out-of-sample selection using pre-2023 data only, with selection and holdout CAGR, Sharpe, turnover, exposure and trading days for the selected rule and Buy-and-Hold (Table 5); daily net returns for Figure 3 | `bt/*.csv` |
| 8 | `src/rerun_fixed.py`, `analyses_fixed.py`, `pt_clustered.py`, `ablation.py`, `dm_only.py`, `shap_check.py` | Reproduction of the original Fixed-panel pipeline and its tests (Table 2): DM, OOS R², date-clustered Pesaran–Timmermann, feature ablation (Table 3), RSI-50 and volatility-scaled target variants, TreeSHAP ranking | `fixed/*` |
| 9 | `src/power.py`, `src/mde_regime.py` | Power of the Sharpe and R²_OS tests; minimum detectable effect of the regime-versus-pooled test, over all test days and over Stress days only (Section 4.5) | `fixed/power.txt`, `fixed/mde_regime.txt` |
| 10 | `src/appendix_tables.py` | RMSE levels for every model, mode, panel and horizon (Table A4); zero-return and floor-proxy shares by panel and year (Table A5) | `rmse_levels.csv`, `zero_floor_by_year.csv` |
| 11 | `src/figures.py` | Figures 1–3 at 300 dpi | `figs/*.png` |
| 12 | `src/lstm_panel.py`, `lstm_dm.py`, `ar_check.py` | LSTM (10-day return sequence, LSTM(16), Dense(8, ReLU), linear output, 15 epochs per fold, Adam, batch 256) on the folds and test rows of step 5; DM tests in a 17-comparison Holm family and R²_OS (Table A10); diagnostics with the sequence ending one day earlier, seeds 2 and 3, and a ridge regression on the same returns (Section 4.2) | `lstm/*` |
| 13 | `src/add_raw.py` and the step 8 scripts | The Fixed-panel checks of Table 2 (zero-return and floor-proxy exclusion, sub-periods, RSI-50, volatility-scaled targets, date-clustered Pesaran–Timmermann) on the Random, New 24 and Scope 42 panels (Table A11) | `rob/*` |
| 14 | `src/rule_regime.py`, `forecast_panel.py`, `dm_panel.py` | Rule-based regime label (expanding percentile of 20-day DSEX volatility: 70/25/5) in place of the HMM label (Table A12) | `rule/*` |
| 15 | `src/backtest.py ... aligned` | Backtests with positions aligned to the forecast day (Table A13) | `bt_aligned/*` |

The LSTM figures quoted in the paper for the original submission (caption of Table A10) are not regenerated; all other LSTM results are.

The panel labels used in file names are `fixed`, `random`, `new24` and `scope42`.

## Licence

MIT (see `LICENSE`).
