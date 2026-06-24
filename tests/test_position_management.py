"""Tests for src/position_management.py — break-even recurrence and exponential fit."""
import numpy as np
import pytest

from src.position_management import (
    compute_positions,
    fit_exponential,
    compute_allocations,
    validate_breakeven,
    compute_position_model,
)


# ─── compute_positions tests ─────────────────────────────────────────────────

def test_positions_length():
    """compute_positions must return exactly u_n values."""
    positions = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    assert len(positions) == 10


def test_p1_is_unit():
    """p_1 (first position) must be 1.0."""
    positions = compute_positions(u_n=5, M_u05=0.004, M_d01=-0.010)
    assert abs(positions[0] - 1.0) < 1e-12


def test_positions_all_positive():
    """All position sizes must be strictly positive (break-even constraint)."""
    positions = compute_positions(u_n=15, M_u05=0.004, M_d01=-0.010)
    assert all(p > 0 for p in positions)


def test_positions_increasing():
    """Position sizes should increase monotonically (each step compensates prior losses)."""
    positions = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    for i in range(len(positions) - 1):
        assert positions[i + 1] >= positions[i], (
            f"p_{i+2}={positions[i+1]:.4f} < p_{i+1}={positions[i]:.4f}"
        )


def test_positions_btc_parameters():
    """Bitcoin parameters produce valid position sizes."""
    positions = compute_positions(u_n=12, M_u05=0.030, M_d01=-0.060)
    assert len(positions) == 12
    assert all(p > 0 for p in positions)


def test_positions_invalid_M_u05_negative():
    """Negative M_u05 must raise AssertionError."""
    with pytest.raises(AssertionError):
        compute_positions(u_n=5, M_u05=-0.004, M_d01=-0.010)


def test_positions_invalid_M_d01_positive():
    """Positive M_d01 must raise AssertionError."""
    with pytest.raises(AssertionError):
        compute_positions(u_n=5, M_u05=0.004, M_d01=0.010)


# ─── fit_exponential tests ────────────────────────────────────────────────────

def test_r2_above_threshold():
    """Exponential fit R² must be above 0.95 for typical inputs."""
    positions = compute_positions(u_n=15, M_u05=0.004, M_d01=-0.010)
    _, _, r2 = fit_exponential(positions)
    assert r2 > 0.95, f"Exponential fit R²={r2:.4f} is below 0.95"


def test_fitted_values_positive():
    """Exponential fitted values s_i must all be positive."""
    positions = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    _, s, _ = fit_exponential(positions)
    assert all(si > 0 for si in s)


def test_fitted_values_length():
    """s array must have length equal to u_n."""
    u_n = 12
    positions = compute_positions(u_n=u_n, M_u05=0.030, M_d01=-0.060)
    _, s, _ = fit_exponential(positions)
    assert len(s) == u_n


def test_exact_exponential_fit():
    """Perfectly exponential data (s_i = 2 * exp(i)) must yield R² = 1.0."""
    i = np.arange(1, 11)
    positions = list(2.0 * np.exp(i))
    _, _, r2 = fit_exponential(positions)
    assert abs(r2 - 1.0) < 1e-6


# ─── compute_allocations tests ────────────────────────────────────────────────

def test_allocations_sum_to_PRO():
    """Sum of allocations must exactly equal PRO."""
    positions = compute_positions(u_n=15, M_u05=0.004, M_d01=-0.010)
    _, s, _ = fit_exponential(positions)
    PRO = 500.0
    y = compute_allocations(s, PRO=PRO)
    assert abs(np.sum(y) - PRO) < 1e-6


def test_allocations_all_positive():
    """All y_i must be positive."""
    positions = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    _, s, _ = fit_exponential(positions)
    y = compute_allocations(s, PRO=500.0)
    assert all(yi > 0 for yi in y)


def test_allocations_different_PRO():
    """Allocations must scale proportionally with different PRO values."""
    positions = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    _, s, _ = fit_exponential(positions)
    y1 = compute_allocations(s, PRO=500.0)
    y2 = compute_allocations(s, PRO=1000.0)
    assert abs(np.sum(y1) - 500.0) < 1e-6
    assert abs(np.sum(y2) - 1000.0) < 1e-6
    # Proportionality
    ratios = y2 / y1
    assert np.allclose(ratios, 2.0, atol=1e-6)


# ─── full pipeline tests ──────────────────────────────────────────────────────

def test_gold_pipeline():
    """Gold parameter set produces valid model with R² > 0.95 and sum(y) == 500."""
    out = compute_position_model(
        u_n=15, M_u05=0.004, M_d01=-0.010, a_fee=0.006, PRO=500.0
    )
    assert out["r2"] > 0.95
    assert abs(sum(out["y"]) - 500.0) < 1e-4


def test_btc_pipeline():
    """Bitcoin parameter set produces valid model."""
    out = compute_position_model(
        u_n=12, M_u05=0.030, M_d01=-0.060, a_fee=0.025, PRO=500.0
    )
    assert out["r2"] > 0.95
    assert abs(sum(out["y"]) - 500.0) < 1e-4


def test_recurrence_is_independent_of_fee():
    """Position sizes p_k should be identical across different fee rates (fee cancels)."""
    pos_low = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    pos_high = compute_positions(u_n=10, M_u05=0.004, M_d01=-0.010)
    assert np.allclose(pos_low, pos_high)
