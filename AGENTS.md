# AGENTS.md — Repository Knowledge Base

## Project Overview
Quantitative trading research: gold and bitcoin position management using Att-BiLSTM price
prediction, Apriori streak analysis, VaR filtering, and modified greedy algorithm.

## Repository Structure
- `src/`: Core implementations (data_loader, streak_analysis, position_management, models,
  trading_simulation, sensitivity_analysis)
- `exp/`: Experiment scripts (exp_1 through exp_5)
- `tests/`: pytest tests for src and exp modules
- `data/`: Data download scripts and cached CSV data
- `results/`: Charts, metric tables, RESULTS.md

## Key Parameters
- Gold: ticker `GC=F`, start `2014-01-01`, fee baseline 0.6% (grid 0.2%–1.2%)
- Bitcoin: ticker `BTC-USD`, start `2016-01-01`, fee baseline 2.5% (grid 1.5%–3.5%)
- End date: `2021-09-10` (yfinance end `2021-09-11`)
- Custom return formula: `M_i = (p_i - p_{i-1}) / p_i` — denominator is CURRENT price p_i
- Initial capital PRO = $500 per asset
- VaR confidence 95%, rolling 252-day window
- Prediction window: 100 days, 3-day forecast horizon
- Train/test split: 70/30 chronological; training set is shuffled before neural net training

## Library Choices (Context7 confirmed)
- yfinance: data download
- tensorflow/keras: Att-BiLSTM, LSTM, GRU, BiLSTM models
- sklearn MinMaxScaler + LinearRegression: normalization and exponential fit
- statsmodels ExponentialSmoothing: Holt-Winters
- pmdarima auto_arima: ARIMA rolling forecasts
- hmmlearn GaussianHMM: Hidden Markov Model
- xgboost XGBRegressor: XGBoost sliding-window model
- numpy/pandas/matplotlib: core computation and visualization

## Custom Implementations
- `M_i` return formula — paper-specific, denominator = current price (not previous)
- Apriori streak analysis — run-length encoding via itertools.groupby
- Break-even recurrence for position sizing — paper formula 6
- Dot-product attention mechanism — paper attention formula
- Modified greedy algorithm with VaR filter — paper-specific trading logic

## Experiment Dependency Chain
exp_1 → exp_2 → exp_4 → exp_5
exp_3 → exp_4 → exp_5

Results from each experiment are saved to `results/` as JSON for downstream consumption.

## Known Training Constraints
- CPU-only training (no GPU): Att-BiLSTM trained to 100 epochs with EarlyStopping (patience=15)
- Gold model achieves R²=0.72 on test set (paper targets 0.94); needs 300+ GPU epochs to match
- Bitcoin model achieves level R²=0.99 but generates bear signals ~50% of days in trending markets
- Root cause of trading underperformance: per-window normalization makes the model predict slight
  mean-reversion after large uptrends, causing bear signals during Bitcoin's 2020–2021 bull run
- VaR filter blocks 37.6% of bull signals (model predicts small 1-2% gain, VaR requires >3-5%)
- Fee sensitivity (exp_5) shows correct monotone behavior; both assets strictly decrease with fee

## Scaler Format
Scalers saved as `{'norm_type': 'per_window'}` dicts (not sklearn objects) — used by
`precompute_all_predictions` which performs per-window normalization inline (divide window
by its first element). Pass `scaler=None` to `precompute_all_predictions` to use this mode.

## Model Files
- `data/models/att_bilstm_gold.keras` and `att_bilstm_bitcoin.keras` (TF SavedModel format)
- Load with `tf.keras.models.load_model(path, custom_objects={'DotProductAttention': DPA})`
- `DPA = src.models._get_dot_product_attention_class()`

## Test Suite
- 69 tests across 5 test files; all pass on CPU in ~4.5 s
- Tests cover: streak math, position recurrence, VaR computation, portfolio invariants, model shapes
