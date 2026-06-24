"""Tests for src/trading_simulation.py — VaR, simulation logic, and prediction precomputation."""
import numpy as np
import pytest

from src.trading_simulation import (
    compute_historical_var,
    precompute_all_predictions,
    run_trading_simulation,
)


# ─── Fake model/scaler stubs ─────────────────────────────────────────────────

class FakeBearModel:
    """Always predicts normalised price 0.9 (< 1.0 → bear; ratio drives absolute price down)."""

    def predict(self, x, verbose=0, batch_size=32):
        # x shape: (batch, window_size, 1); return shape: (batch, 1)
        n = x.shape[0]
        return np.full((n, 1), 0.9)


class FakeScaler:
    """Identity transform (kept for API compatibility; per-window norm is used in production)."""

    def transform(self, x):
        return x

    def inverse_transform(self, x):
        return np.array([[float(x[0][0])]])


class FakeBullModel:
    """Always predicts normalised price 1.1 (> 1.0 → bull; ratio drives absolute price up)."""

    def predict(self, x, verbose=0, batch_size=32):
        n = x.shape[0]
        return np.full((n, 1), 1.1)


class FakeBullScaler:
    """Identity transform (kept for API compatibility)."""

    def transform(self, x):
        return x

    def inverse_transform(self, x):
        return np.array([[float(x[0][0])]])


# ─── compute_historical_var tests ─────────────────────────────────────────────

def test_compute_historical_var_is_negative():
    """95% historical VaR for a mixed random walk must be negative (typical loss tail)."""
    rng = np.random.default_rng(42)
    prices = 500.0 + np.cumsum(rng.normal(0, 1, 200))
    var = compute_historical_var(prices, current_idx=len(prices), confidence=0.95)
    assert var < 0


def test_compute_historical_var_with_short_history():
    """When fewer than 10 historical prices are available, VaR must return the -0.02 fallback."""
    prices = np.array([100.0, 101.0, 99.0, 102.0, 100.5])
    var = compute_historical_var(prices, current_idx=5, confidence=0.95)
    assert var == -0.02


# ─── run_trading_simulation tests ────────────────────────────────────────────

def test_run_trading_simulation_no_trades():
    """When all predictions are bear (pred_price < current_price), no positions are ever bought.

    With a bear-only model and no initial holdings, the sell branch never executes
    (shares_held == 0 throughout), so the portfolio stays flat at PRO.
    """
    prices = np.arange(1.0, 51.0, dtype=float)   # 50 prices in [1, 50]; well above pred ~0.09
    PRO = 1000.0
    u_n = 3
    y_alloc = np.array([100.0, 200.0, 300.0])

    final_value, portfolio_values = run_trading_simulation(
        prices=prices,
        y_alloc=y_alloc,
        u_n=u_n,
        a_fee=0.006,
        PRO=PRO,
        model=FakeBearModel(),
        scaler=FakeScaler(),
        window_size=10,
    )

    assert final_value == PRO
    assert all(v == PRO for v in portfolio_values)


def test_portfolio_never_negative():
    """Portfolio value must remain >= 0 throughout a bull simulation.

    FakeBullModel predicts 0.9 → inverse_transform gives 0.99, which exceeds
    every price in linspace(0.1, 0.9, 50), so bull_signal fires every step.
    After the initial buy the simulation holds shares; since share count and
    prices are both non-negative, portfolio is always non-negative.
    """
    # Prices stay in [0.1, 0.9]; pred_price = 0.9 * 1.1 = 0.99 > max price ✓
    prices = np.linspace(0.1, 0.9, 50)
    PRO = 1000.0
    u_n = 3
    y_alloc = np.array([100.0, 200.0, 300.0])

    _, portfolio_values = run_trading_simulation(
        prices=prices,
        y_alloc=y_alloc,
        u_n=u_n,
        a_fee=0.006,
        PRO=PRO,
        model=FakeBullModel(),
        scaler=FakeBullScaler(),
        window_size=10,
    )

    assert all(v >= 0 for v in portfolio_values)


def test_final_value_leq_sum_of_initial_plus_allocations():
    """Sanity check: a no-trade simulation must not exceed PRO + sum(y_alloc) in final value.

    With a bear-only model no capital is deployed beyond the initial PRO, so the
    final value equals PRO, which is trivially <= PRO + sum(y_alloc).
    """
    prices = np.arange(1.0, 51.0, dtype=float)
    PRO = 1000.0
    u_n = 3
    y_alloc = np.array([100.0, 200.0, 300.0])

    final_value, _ = run_trading_simulation(
        prices=prices,
        y_alloc=y_alloc,
        u_n=u_n,
        a_fee=0.006,
        PRO=PRO,
        model=FakeBearModel(),
        scaler=FakeScaler(),
        window_size=10,
    )

    assert final_value <= PRO + float(np.sum(y_alloc))


# ─── precompute_all_predictions tests ────────────────────────────────────────

def test_precompute_all_predictions_length():
    """Output list length must equal len(prices) - window_size."""
    window_size = 10
    prices = np.arange(1.0, 31.0, dtype=float)   # 30 prices → 20 prediction steps

    all_preds = precompute_all_predictions(
        prices=prices,
        model=FakeBearModel(),
        scaler=FakeScaler(),
        window_size=window_size,
        n_forecast=3,
    )

    assert len(all_preds) == len(prices) - window_size
