"""Tests for src/data_loader.py — data download, M_i computation, windowing."""
import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    compute_M,
    create_sliding_windows,
    train_test_split_windows,
    per_window_normalize,
    per_window_denormalize,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_prices() -> pd.Series:
    """Synthetic price series for deterministic testing."""
    rng = np.random.default_rng(0)
    prices = 1000.0 + np.cumsum(rng.normal(0, 5, 200))
    prices = np.abs(prices)  # ensure positive
    return pd.Series(prices, name="test_prices")


@pytest.fixture
def constant_prices() -> pd.Series:
    """Constant price series — M_i should be all zeros."""
    return pd.Series(np.ones(50) * 100.0, name="constant")


# ─── compute_M tests ─────────────────────────────────────────────────────────

def test_compute_M_length(sample_prices):
    """M_i series must have N-1 observations for N prices."""
    M = compute_M(sample_prices)
    assert len(M) == len(sample_prices) - 1


def test_compute_M_formula(sample_prices):
    """Verify M_i = (p_i - p_{i-1}) / p_i — denominator is current price."""
    p = sample_prices.values
    M = compute_M(sample_prices)
    expected_first = (p[1] - p[0]) / p[1]  # denominator = p_i (current)
    assert abs(M.iloc[0] - expected_first) < 1e-12


def test_compute_M_differs_from_simple_return(sample_prices):
    """M_i must differ from conventional simple return (p_i - p_{i-1})/p_{i-1}."""
    p = sample_prices.values
    M = compute_M(sample_prices)
    simple = (p[1] - p[0]) / p[0]  # conventional simple return
    custom = M.iloc[0]
    assert abs(custom - simple) > 1e-10  # should differ


def test_compute_M_constant_prices(constant_prices):
    """M_i is zero for constant price series."""
    M = compute_M(constant_prices)
    assert np.allclose(M.values, 0.0)


def test_compute_M_positive_for_rising_prices():
    """M_i > 0 when prices strictly increase."""
    rising = pd.Series([100.0, 110.0, 120.0])
    M = compute_M(rising)
    assert all(m > 0 for m in M)


def test_compute_M_negative_for_falling_prices():
    """M_i < 0 when prices strictly decrease."""
    falling = pd.Series([120.0, 110.0, 100.0])
    M = compute_M(falling)
    assert all(m < 0 for m in M)


# ─── create_sliding_windows tests ─────────────────────────────────────────────

def test_sliding_windows_shape(sample_prices):
    """X shape must be (N - window, window), y shape (N - window,)."""
    window = 10
    X, y = create_sliding_windows(sample_prices, window_size=window)
    expected_n = len(sample_prices) - window
    assert X.shape == (expected_n, window)
    assert y.shape == (expected_n,)


def test_sliding_windows_labels_correct(sample_prices):
    """Label y[i] must equal price at position i + window_size."""
    window = 10
    X, y = create_sliding_windows(sample_prices, window_size=window)
    p = sample_prices.values
    assert abs(y[0] - p[window]) < 1e-10
    assert abs(y[-1] - p[-1]) < 1e-10


def test_sliding_windows_single_step():
    """Minimal case: N=5, window=4 → 1 window."""
    prices = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    X, y = create_sliding_windows(prices, window_size=4)
    assert X.shape == (1, 4)
    assert y[0] == 50.0


# ─── train_test_split tests ───────────────────────────────────────────────────

def test_split_sizes(sample_prices):
    """70/30 split must produce correct counts."""
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_tr, y_tr, X_te, y_te = train_test_split_windows(
        X, y, train_ratio=0.70, shuffle_train=False
    )
    n_total = len(X)
    expected_train = int(0.70 * n_total)
    assert len(X_tr) == expected_train
    assert len(X_te) == n_total - expected_train


def test_split_no_overlap(sample_prices):
    """Test set must come strictly after training set chronologically."""
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_tr, y_tr, X_te, y_te = train_test_split_windows(
        X, y, train_ratio=0.70, shuffle_train=False
    )
    # Last training label must differ from first test label
    assert not np.array_equal(y_tr[-1], y_te[0])


def test_split_total_size(sample_prices):
    """Train + test must equal total number of windows."""
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_tr, y_tr, X_te, y_te = train_test_split_windows(X, y, shuffle_train=False)
    assert len(X_tr) + len(X_te) == len(X)
    assert len(y_tr) + len(y_te) == len(y)


# --- per_window_normalize / per_window_denormalize tests ---

def test_per_window_normalize_imports():
    """per_window_normalize and per_window_denormalize must be importable."""
    from src.data_loader import per_window_normalize, per_window_denormalize
    assert callable(per_window_normalize)
    assert callable(per_window_denormalize)


def test_per_window_normalize_shape(sample_prices):
    """Normalized windows must have same shape as input X."""
    from src.data_loader import per_window_normalize
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_norm, y_norm, base = per_window_normalize(X, y)
    assert X_norm.shape == X.shape
    assert y_norm.shape == y.shape
    assert base.shape == (X.shape[0],)


def test_per_window_normalize_first_col_ones(sample_prices):
    """After per-window normalization, first column of X_norm must all equal 1.0."""
    from src.data_loader import per_window_normalize
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_norm, y_norm, base = per_window_normalize(X, y)
    assert np.allclose(X_norm[:, 0], 1.0)


def test_per_window_denormalize_roundtrip(sample_prices):
    """Denormalizing normalized labels must recover original y values."""
    from src.data_loader import per_window_normalize, per_window_denormalize
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_norm, y_norm, base = per_window_normalize(X, y)
    y_recovered = per_window_denormalize(y_norm, base)
    assert np.allclose(y_recovered, y, rtol=1e-6)


def test_per_window_normalize_positive_base(sample_prices):
    """Base prices (first column) must all be positive for valid normalization."""
    from src.data_loader import per_window_normalize
    X, y = create_sliding_windows(sample_prices, window_size=10)
    X_norm, y_norm, base = per_window_normalize(X, y)
    assert np.all(base > 0)
