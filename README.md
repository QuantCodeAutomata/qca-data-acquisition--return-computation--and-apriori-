# QCA: Gold & Bitcoin Trading with Att-BiLSTM and Modified Greedy Algorithm

## Overview

This repository implements a quantitative trading strategy combining:
- **Apriori-based consecutive streak analysis** to parameterise position management
- **Att-BiLSTM** (Bidirectional LSTM with dot-product attention) for price prediction
- **Modified greedy algorithm** with 95% historical VaR filtering for trade execution
- **Break-even recurrence** for optimal add-position sizing across consecutive decline streaks

Assets: Gold (XAU/USD) and Bitcoin (BTC/USD), daily data ending 2021-09-10.

## Repository Structure

```
├── data/               # Data download scripts and cached CSVs
├── src/                # Core implementations
│   ├── data_loader.py          # yfinance download + M_i computation
│   ├── streak_analysis.py      # Apriori streak analysis
│   ├── position_management.py  # Break-even recurrence + exponential fit
│   ├── models.py               # Att-BiLSTM, LSTM, GRU, BiLSTM, HW, ARIMA, HMM, XGB
│   ├── trading_simulation.py   # Modified greedy algorithm + VaR filter
│   └── sensitivity_analysis.py # Fee sensitivity utilities
├── exp/                # Experiment scripts
│   ├── exp_1_streak_analysis.py
│   ├── exp_2_position_management.py
│   ├── exp_3_price_prediction.py
│   ├── exp_4_trading_simulation.py
│   └── exp_5_fee_sensitivity.py
├── tests/              # pytest tests
├── results/            # Plots, metrics, RESULTS.md
└── AGENTS.md           # Repository knowledge base
```

## Experiments

| Exp | Description |
|-----|-------------|
| 1   | Data acquisition, M_i returns, Apriori streak analysis |
| 2   | Break-even recurrence, exponential fitting, capital allocation |
| 3   | Att-BiLSTM vs LSTM/GRU/BiLSTM/HW/ARIMA/HMM/XGB price prediction |
| 4   | Full trading simulation with VaR filter and add-position logic |
| 5   | Transaction fee sensitivity analysis (gold: 0.2%–1.2%, BTC: 1.5%–3.5%) |

## Key Formula

Custom return: **M_i = (p_i − p_{i-1}) / p_i** (denominator = current price, not previous)

## Usage

```bash
# Install dependencies
pip install yfinance tensorflow pmdarima statsmodels hmmlearn xgboost scikit-learn

# Run all experiments
python exp/exp_1_streak_analysis.py
python exp/exp_2_position_management.py
python exp/exp_3_price_prediction.py
python exp/exp_4_trading_simulation.py
python exp/exp_5_fee_sensitivity.py

# Run tests
pytest tests/ -v
```

## Environment

Set `MASSIVE_TOKEN` if using the Massive API (optional, yfinance is the default source).

## Expected Results

- Gold final portfolio: ~$646 from $500 initial
- Bitcoin final portfolio: ~$215,487 from $500 initial
- Combined: ~$216,133
- Att-BiLSTM Gold R²: ~0.94, Bitcoin R²: ~0.99
