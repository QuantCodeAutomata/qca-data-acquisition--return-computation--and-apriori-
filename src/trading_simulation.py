"""Full trading simulation: modified greedy algorithm with VaR filter and Att-BiLSTM signals."""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_historical_var(
    prices: np.ndarray,
    current_idx: int,
    confidence: float = 0.95,
    window: int = 252,
) -> float:
    """Compute 95% historical VaR using rolling window of M_i returns.

    Custom — Context7 found no library equivalent (uses custom M_i formula).
    VaR = percentile((1-confidence)*100) of M_i return distribution.

    Parameters
    ----------
    prices : Full price array
    current_idx : Current day index (VaR computed from prices[:current_idx])
    confidence : Confidence level (0.95 for 95%)
    window : Rolling lookback window in days

    Returns
    -------
    VaR value (negative number; e.g., -0.02 = 2% expected max daily loss)
    """
    start = max(0, current_idx - window)
    hist = prices[start:current_idx]
    if len(hist) < 10:
        return -0.02  # default fallback
    returns = (hist[1:] - hist[:-1]) / hist[1:]  # M_i formula
    return float(np.percentile(returns, (1.0 - confidence) * 100.0))


def predict_next_days(
    model,
    price_window: np.ndarray,
    scaler=None,
    n_days: int = 3,
) -> List[float]:
    """Generate n_days iterative price predictions using trained Att-BiLSTM.

    Uses per-window normalization: divides each window by its first price before
    feeding to the model, then multiplies by the first price to recover absolute
    prices. This matches the training scheme from exp_3 (per_window_normalize).

    Parameters
    ----------
    model : Trained Keras model
    price_window : Array of 100 consecutive prices (un-scaled)
    scaler : Ignored (kept for API compatibility; per-window norm is used instead)
    n_days : Number of future days to predict (default: 3 for directional signal)

    Returns
    -------
    List of predicted prices for the next n_days
    """
    window_size = len(price_window)
    w = price_window.copy().astype(float)
    predictions = []

    for _ in range(n_days):
        base = w[0]  # first price of current window (normalization anchor)
        if base <= 0:
            base = 1.0
        x_norm = (w / base).reshape(1, window_size, 1)
        pred_norm = float(model.predict(x_norm, verbose=0)[0, 0])
        pred_price = pred_norm * base  # denormalize
        predictions.append(pred_price)
        w = np.append(w[1:], pred_price)

    return predictions


def precompute_all_predictions(
    prices: np.ndarray,
    model,
    scaler=None,
    window_size: int = 100,
    n_forecast: int = 3,
    batch_size: int = 512,
) -> List[List[float]]:
    """Pre-compute all Att-BiLSTM predictions using vectorised batch inference.

    Makes only n_forecast batch model.predict() calls (vs N×n_forecast sequential
    calls), reducing total inference time from minutes to seconds on CPU.

    Per-window normalisation: each 100-step window is divided by its first price
    before inference, then multiplied back for absolute-price predictions. This
    matches the training scheme from exp_3.

    Run once; reuse across all fee-level simulations since fees don't affect
    model output.

    Parameters
    ----------
    prices : Full price series
    model : Trained Keras model
    scaler : Ignored (per-window normalization used internally)
    window_size : Input window length (100)
    n_forecast : Number of days to predict per step
    batch_size : Number of windows per keras predict batch (tune for RAM)

    Returns
    -------
    List of length (N - window_size), each element is a list of n_forecast predictions
    """
    n_steps = len(prices) - window_size  # total simulation time-steps

    # Build all initial windows: current_windows[i] = prices[i : i+window_size]
    # Window for simulation day T=window_size+i starts at index i.
    current_windows = np.stack(
        [prices[i: i + window_size] for i in range(n_steps)], axis=0
    ).astype(float)  # (n_steps, window_size)

    # anchor prices for per-window normalisation (first price of each window)
    anchors = current_windows[:, 0]  # (n_steps,)

    # Container: all_preds[step] = [pred_day1, pred_day2, pred_day3]
    all_preds_array = np.zeros((n_steps, n_forecast), dtype=float)

    for day in range(n_forecast):
        # Normalise: divide each window by its anchor
        x_norm = (current_windows / anchors[:, None]).reshape(n_steps, window_size, 1)

        # Batch inference — far fewer calls than per-sample predict
        pred_norm = model.predict(x_norm, batch_size=batch_size, verbose=0).reshape(-1)  # (n_steps,)

        # Denormalise: multiply by each window's own anchor
        pred_prices = pred_norm * anchors  # (n_steps,)
        all_preds_array[:, day] = pred_prices

        # Roll windows forward: drop oldest price, append predicted price
        current_windows = np.concatenate(
            [current_windows[:, 1:], pred_prices[:, None]], axis=1
        )  # (n_steps, window_size)
        # Update anchors for the next window
        anchors = current_windows[:, 0]

    return [list(all_preds_array[i]) for i in range(n_steps)]


def run_trading_simulation(
    prices: np.ndarray,
    y_alloc: np.ndarray,
    u_n: int,
    a_fee: float,
    PRO: float,
    model,
    scaler,
    asset_name: str = "Asset",
    window_size: int = 100,
    var_window: int = 252,
    var_confidence: float = 0.95,
    n_forecast: int = 3,
    precomputed_preds: Optional[List[List[float]]] = None,
) -> Tuple[float, List[float]]:
    """Run full daily trading simulation using modified greedy algorithm.

    Algorithm logic per paper:
      - Bull signal: all n_forecast predicted prices > current price
      - Bear signal: first predicted price < current price
      - VaR filter: only buy if expected_return > abs(VaR)
      - Add-position: when k consecutive declines observed, invest y_alloc[k-1]
      - Consecutive decline cap at u_n (paper formula 8 threshold)

    Custom — Context7 found no library equivalent (paper-specific greedy algorithm).

    Parameters
    ----------
    prices : Full daily price series (numpy array)
    y_alloc : Dollar allocation array of length u_n
    u_n : Max consecutive decline threshold
    a_fee : Transaction fee rate (e.g., 0.006 for 0.6%)
    PRO : Initial capital in dollars
    model : Trained Att-BiLSTM Keras model
    scaler : Fitted MinMaxScaler for input normalization
    asset_name : Asset label for print output
    window_size : Sliding window length (100)
    var_window : VaR rolling lookback (252 days)
    var_confidence : VaR confidence level (0.95)
    n_forecast : Days ahead for directional signal (3)
    precomputed_preds : Optional precomputed predictions list (speeds up fee sensitivity)

    Returns
    -------
    final_value : Final portfolio value in dollars after liquidating all positions
    portfolio_values : Daily portfolio values throughout simulation
    """
    cash = float(PRO)
    shares_held = 0.0
    consecutive_decline_count = 0
    portfolio_values: List[float] = []

    for T_idx, T in enumerate(range(window_size, len(prices))):
        current_price = float(prices[T])

        # Generate 3-day predictions
        if precomputed_preds is not None:
            preds = precomputed_preds[T_idx]
        else:
            window = prices[T - window_size:T]
            preds = predict_next_days(model, window, scaler, n_forecast)

        # Directional signals
        bull_signal = all(p > current_price for p in preds)
        bear_signal = preds[0] < current_price

        # Historical VaR (95%)
        var = compute_historical_var(prices, T, var_confidence, var_window)

        # Expected 1-day return using M_i formula
        exp_return = (preds[0] - current_price) / preds[0] if preds[0] > 0 else 0.0

        # Modified greedy decision
        if bull_signal and exp_return > abs(var):
            # Buy signal passes VaR filter
            if consecutive_decline_count == 0 and shares_held == 0 and cash > 0:
                # Initial entry: invest all available cash
                invest = cash
                shares_bought = invest * (1.0 - a_fee) / current_price
                shares_held += shares_bought
                cash = 0.0
            elif 0 < consecutive_decline_count <= u_n and cash > 0:
                # Add-position: invest y_alloc[k-1] after k consecutive declines
                k = min(consecutive_decline_count, len(y_alloc))
                invest = min(float(y_alloc[k - 1]), cash)
                if invest > 0:
                    shares_bought = invest * (1.0 - a_fee) / current_price
                    shares_held += shares_bought
                    cash -= invest
            consecutive_decline_count = 0

        elif bear_signal:
            # Sell and liquidate all holdings
            if shares_held > 0:
                proceeds = shares_held * current_price * (1.0 - a_fee)
                cash += proceeds
                shares_held = 0.0
            consecutive_decline_count += 1

        # else: Hold — no action taken

        portfolio_value = cash + shares_held * current_price
        portfolio_values.append(portfolio_value)

    # Final liquidation at last observed price
    if shares_held > 0:
        final_price = float(prices[-1])
        proceeds = shares_held * final_price * (1.0 - a_fee)
        cash += proceeds
        shares_held = 0.0

    final_value = cash
    ret_pct = (final_value - PRO) / PRO * 100.0
    print(f"{asset_name}: Final portfolio = ${final_value:,.2f}  |  Return = {ret_pct:.2f}%")

    return final_value, portfolio_values
