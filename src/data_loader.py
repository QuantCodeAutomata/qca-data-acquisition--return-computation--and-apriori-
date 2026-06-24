"""Data loading and preprocessing for gold and bitcoin price series."""
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

GOLD_TICKER = 'GC=F'
BTC_TICKER = 'BTC-USD'
GOLD_START = '2014-01-01'
BTC_START = '2016-01-01'
END_DATE = '2021-09-11'  # exclusive upper bound for yfinance


def download_prices(
    ticker: str,
    start: str,
    end: str = END_DATE,
    cache_dir: Optional[str] = None,
) -> pd.Series:
    """Download daily closing prices via yfinance and return clean Series.

    Parameters
    ----------
    ticker : Yahoo Finance ticker symbol
    start : Start date string 'YYYY-MM-DD'
    end : End date string 'YYYY-MM-DD' (exclusive)
    cache_dir : If provided, cache CSV to this directory

    Returns
    -------
    pd.Series of daily closing prices indexed by date
    """
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir, f"{ticker.replace('=', '_').replace('-', '_')}.csv"
        )
        if os.path.exists(cache_path):
            prices = pd.read_csv(cache_path, index_col=0, parse_dates=True).squeeze()
            prices.name = ticker
            return prices

    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    # Handle MultiIndex columns (yfinance >= 0.2)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    prices = raw['Close'].dropna()
    prices.name = ticker
    assert (prices > 0).all(), f"Non-positive prices found for {ticker}"
    assert prices.index.is_monotonic_increasing, "Prices not sorted chronologically"

    if cache_dir:
        prices.to_csv(cache_path)

    return prices


def download_gold(cache_dir: Optional[str] = None) -> pd.Series:
    """Download gold (GC=F) daily closing prices."""
    return download_prices(GOLD_TICKER, GOLD_START, END_DATE, cache_dir)


def download_btc(cache_dir: Optional[str] = None) -> pd.Series:
    """Download bitcoin (BTC-USD) daily closing prices."""
    return download_prices(BTC_TICKER, BTC_START, END_DATE, cache_dir)


def compute_M(prices: pd.Series) -> pd.Series:
    """Compute custom return M_i = (p_i - p_{i-1}) / p_i.

    Note: denominator is current price p_i, not previous price p_{i-1}.
    This differs from conventional simple and log returns.

    Parameters
    ----------
    prices : pd.Series of closing prices (chronologically ordered)

    Returns
    -------
    pd.Series of M_i values aligned with the dates of p_i (index 1 onward)
    """
    p = prices.values.astype(float)
    # Custom formula: denominator = p_i (current price), not p_{i-1}
    M = (p[1:] - p[:-1]) / p[1:]
    return pd.Series(M, index=prices.index[1:], name='M_i')


def create_sliding_windows(
    prices: pd.Series, window_size: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding window features and labels from price series.

    Parameters
    ----------
    prices : pd.Series of closing prices
    window_size : Length of each input window

    Returns
    -------
    X : np.ndarray of shape (N - window_size, window_size)
    y : np.ndarray of shape (N - window_size,)
    """
    p = prices.values.astype(float)
    N = len(p)
    X = np.array([p[i:i + window_size] for i in range(N - window_size)])
    y = np.array([p[i + window_size] for i in range(N - window_size)])
    return X, y


def train_test_split_windows(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    shuffle_train: bool = True,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological train/test split with optional train shuffle.

    Parameters
    ----------
    X : Feature windows array
    y : Labels array
    train_ratio : Fraction used for training (70% default)
    shuffle_train : If True, shuffle training indices (paper methodology)
    random_seed : Random seed for reproducibility

    Returns
    -------
    X_train, y_train, X_test, y_test
    """
    split_idx = int(train_ratio * len(X))
    X_train, y_train = X[:split_idx].copy(), y[:split_idx].copy()
    X_test, y_test = X[split_idx:].copy(), y[split_idx:].copy()

    if shuffle_train:
        rng = np.random.default_rng(random_seed)
        shuffled_idx = rng.permutation(len(X_train))
        X_train = X_train[shuffled_idx]
        y_train = y_train[shuffled_idx]

    return X_train, y_train, X_test, y_test


def per_window_normalize(
    X: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize each sliding window by its first price (scale-invariant).

    Dividing by the first price of each window makes the model scale-invariant:
    test prices can be far higher than training prices without OOD issues.
    The model learns relative price paths rather than absolute levels.

    Parameters
    ----------
    X : np.ndarray of shape (n_windows, window_size) — raw prices
    y : np.ndarray of shape (n_windows,) — raw next-day prices

    Returns
    -------
    X_norm : Relative price windows (each row starts at 1.0)
    y_norm : Relative target prices (y / X[:,0])
    base   : First price of each window (for denormalization)
    """
    base = X[:, 0].copy()                     # first price of each window
    X_norm = X / base[:, np.newaxis]           # shape (n_windows, window_size)
    y_norm = y / base                          # shape (n_windows,)
    return X_norm, y_norm, base


def per_window_denormalize(y_norm: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Inverse of per_window_normalize: recover absolute prices.

    Parameters
    ----------
    y_norm : Relative predicted prices (model output)
    base   : First price of each corresponding window

    Returns
    -------
    np.ndarray of absolute predicted prices
    """
    return y_norm * base


def predict_window(
    model,
    price_window: np.ndarray,
    n_days: int = 3,
) -> list:
    """Predict n_days ahead using per-window normalization (no stored scaler needed).

    Each forecasting step:
      1. Normalize current 100-day window by its first price.
      2. Run the model to get a relative predicted price.
      3. Denormalize → absolute predicted price.
      4. Append to window and slide forward.

    Parameters
    ----------
    model      : Trained Keras model expecting input (1, window_size, 1)
    price_window : 1D array of 100 consecutive closing prices
    n_days     : Number of days to forecast ahead

    Returns
    -------
    List of absolute predicted prices for the next n_days days
    """
    window = price_window.astype(float).copy()
    predictions = []
    for _ in range(n_days):
        base = window[0]
        x_norm = (window / base).reshape(1, len(window), 1)
        y_norm = float(model.predict(x_norm, verbose=0)[0, 0])
        y_abs = y_norm * base
        predictions.append(y_abs)
        window = np.append(window[1:], y_abs)
    return predictions
