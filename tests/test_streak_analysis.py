"""Tests for src/streak_analysis.py — Apriori streak analysis methodology."""
import numpy as np
import pandas as pd
import pytest

from src.streak_analysis import compute_streak_stats


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def known_M() -> pd.Series:
    """Known M_i series: +,+,-,+,+,+,-,-,+  => rise runs [2,3,1], fall runs [1,2]."""
    values = np.array([0.01, 0.02, -0.01, 0.03, 0.02, 0.01, -0.02, -0.01, 0.01])
    return pd.Series(values)


@pytest.fixture
def all_positive_M() -> pd.Series:
    return pd.Series(np.array([0.01, 0.02, 0.03, 0.015, 0.005]))


@pytest.fixture
def all_negative_M() -> pd.Series:
    return pd.Series(np.array([-0.01, -0.02, -0.005, -0.015]))


# ─── Basic correctness ────────────────────────────────────────────────────────

def test_streak_stats_keys(known_M):
    """compute_streak_stats must return all required keys."""
    required = {"gains", "declines", "rise_runs", "fall_runs", "all_lengths",
                "m_j", "n_j", "len_threshold", "u_n", "M_u09", "M_u05", "M_d01"}
    stats = compute_streak_stats(known_M)
    assert required.issubset(set(stats.keys()))


def test_gains_are_positive(known_M):
    """gains array must contain only positive M_i values."""
    stats = compute_streak_stats(known_M)
    assert (stats["gains"] > 0).all()


def test_declines_are_negative(known_M):
    """declines array must contain only negative M_i values."""
    stats = compute_streak_stats(known_M)
    assert (stats["declines"] < 0).all()


def test_M_u09_geq_M_u05(known_M):
    """90th percentile of gains must be >= 50th percentile (median)."""
    stats = compute_streak_stats(known_M)
    assert stats["M_u09"] >= stats["M_u05"]


def test_M_d01_is_negative(known_M):
    """10th percentile of declines must be negative."""
    stats = compute_streak_stats(known_M)
    assert stats["M_d01"] < 0


def test_M_u05_is_positive(known_M):
    """Median of gains must be positive."""
    stats = compute_streak_stats(known_M)
    assert stats["M_u05"] > 0


def test_len_threshold_is_positive(known_M):
    """90th percentile of run lengths must be positive."""
    stats = compute_streak_stats(known_M)
    assert stats["len_threshold"] > 0


def test_u_n_non_negative(known_M):
    """u_n count must be non-negative integer."""
    stats = compute_streak_stats(known_M)
    assert isinstance(stats["u_n"], int)
    assert stats["u_n"] >= 0


# ─── Known input tests ────────────────────────────────────────────────────────

def test_known_rise_runs(known_M):
    """For series +,+,-,+,+,+,-,-,+: rise runs are [2, 3, 1]."""
    stats = compute_streak_stats(known_M)
    assert sorted(stats["rise_runs"]) == sorted([2, 3, 1])


def test_known_fall_runs(known_M):
    """For series above: fall runs are [1, 2]."""
    stats = compute_streak_stats(known_M)
    assert sorted(stats["fall_runs"]) == sorted([1, 2])


def test_all_lengths_equals_rise_plus_fall(known_M):
    """all_lengths must equal the concatenation of rise and fall run lists."""
    stats = compute_streak_stats(known_M)
    assert len(stats["all_lengths"]) == len(stats["rise_runs"]) + len(stats["fall_runs"])


def test_m_j_counter_correct(known_M):
    """m_j[2] should be 1, m_j[3] should be 1, m_j[1] should be 1."""
    stats = compute_streak_stats(known_M)
    assert stats["m_j"].get(2, 0) == 1
    assert stats["m_j"].get(3, 0) == 1
    assert stats["m_j"].get(1, 0) == 1


def test_n_j_counter_correct(known_M):
    """n_j[1] should be 1, n_j[2] should be 1."""
    stats = compute_streak_stats(known_M)
    assert stats["n_j"].get(1, 0) == 1
    assert stats["n_j"].get(2, 0) == 1


# ─── Edge cases ───────────────────────────────────────────────────────────────

def test_all_positive_returns(all_positive_M):
    """All-positive M_i: only rise runs, no fall runs."""
    stats = compute_streak_stats(all_positive_M)
    assert len(stats["fall_runs"]) == 0
    assert stats["declines"].size == 0
    assert len(stats["rise_runs"]) == 1  # one continuous rise run


def test_all_negative_returns(all_negative_M):
    """All-negative M_i: only fall runs, no rise runs."""
    stats = compute_streak_stats(all_negative_M)
    assert len(stats["rise_runs"]) == 0
    assert stats["gains"].size == 0
    assert len(stats["fall_runs"]) == 1


def test_percentile_range():
    """M_u09 should be in [0, 0.35] for realistic returns."""
    rng = np.random.default_rng(42)
    M = pd.Series(rng.normal(0, 0.01, 500))
    stats = compute_streak_stats(M)
    assert 0.0 < stats["M_u09"] < 0.35
    assert -0.35 < stats["M_d01"] < 0.0


def test_exponential_decay_pattern():
    """Streak distribution should show decay: more short runs than long ones."""
    rng = np.random.default_rng(42)
    M = pd.Series(rng.normal(0, 0.01, 2000))
    stats = compute_streak_stats(M)
    m_j = stats["m_j"]
    if 1 in m_j and 5 in m_j:
        assert m_j[1] > m_j.get(5, 0), "Short runs should be more frequent than long ones"
