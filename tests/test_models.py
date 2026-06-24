"""Tests for src/models.py — metrics, model construction, and statistical model stubs."""
import numpy as np
import pandas as pd
import pytest

from src.models import compute_metrics, fit_holt_winters, fit_hmm_predict, fit_xgboost


# ─── compute_metrics tests ────────────────────────────────────────────────────

def test_compute_metrics_perfect_prediction():
    """Perfect prediction: RMSE=0, MAE=0, MAPE=0, R2=1.0."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = compute_metrics(y, y)
    assert result["RMSE"] == 0.0
    assert result["MAE"] == 0.0
    assert result["MAPE"] == 0.0
    assert result["R2"] == 1.0


def test_compute_metrics_returns_all_keys():
    """Result dict must contain exactly RMSE, MAE, MAPE, R2."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.1, 2.9])
    result = compute_metrics(y_true, y_pred)
    assert set(result.keys()) == {"RMSE", "MAE", "MAPE", "R2"}


def test_compute_metrics_r2_range():
    """R2 must be <= 1.0 for any prediction."""
    rng = np.random.default_rng(42)
    y_true = rng.normal(100, 10, 50)
    y_pred = rng.normal(100, 15, 50)
    result = compute_metrics(y_true, y_pred)
    assert result["R2"] <= 1.0


def test_compute_metrics_rmse_positive():
    """RMSE must always be non-negative."""
    rng = np.random.default_rng(7)
    y_true = rng.normal(0, 1, 100)
    y_pred = rng.normal(0, 1, 100)
    result = compute_metrics(y_true, y_pred)
    assert result["RMSE"] >= 0.0


def test_mape_nonzero_denominator():
    """MAPE must not raise an error and must be finite for small but nonzero y_true."""
    y_true = np.array([1e-5, 2e-5, 3e-5])
    y_pred = np.array([1.1e-5, 2.0e-5, 2.9e-5])
    result = compute_metrics(y_true, y_pred)
    assert np.isfinite(result["MAPE"])


# ─── Deep learning model construction tests ──────────────────────────────────

@pytest.mark.filterwarnings("ignore")
def test_build_att_bilstm_output_shape():
    """Att-BiLSTM forward pass on (2, 10, 1) must return shape (2, 1)."""
    tf = pytest.importorskip("tensorflow")
    from src.models import build_att_bilstm
    model = build_att_bilstm(seq_len=10, hidden_units=4, dropout_rate=0.0)
    x = tf.zeros((2, 10, 1))
    y = model(x)
    assert y.shape == (2, 1)


@pytest.mark.filterwarnings("ignore")
def test_build_lstm_output_shape():
    """LSTM forward pass on (2, 10, 1) must return shape (2, 1)."""
    tf = pytest.importorskip("tensorflow")
    from src.models import build_lstm
    model = build_lstm(seq_len=10, hidden_units=4, dropout_rate=0.0)
    x = tf.zeros((2, 10, 1))
    y = model(x)
    assert y.shape == (2, 1)


@pytest.mark.filterwarnings("ignore")
def test_build_gru_output_shape():
    """GRU forward pass on (2, 10, 1) must return shape (2, 1)."""
    tf = pytest.importorskip("tensorflow")
    from src.models import build_gru
    model = build_gru(seq_len=10, hidden_units=4, dropout_rate=0.0)
    x = tf.zeros((2, 10, 1))
    y = model(x)
    assert y.shape == (2, 1)


@pytest.mark.filterwarnings("ignore")
def test_build_bilstm_output_shape():
    """BiLSTM forward pass on (2, 10, 1) must return shape (2, 1)."""
    tf = pytest.importorskip("tensorflow")
    from src.models import build_bilstm
    model = build_bilstm(seq_len=10, hidden_units=4, dropout_rate=0.0)
    x = tf.zeros((2, 10, 1))
    y = model(x)
    assert y.shape == (2, 1)


# ─── XGBoost tests ────────────────────────────────────────────────────────────

def test_fit_xgboost_prediction_length():
    """XGBoost predict must return an array whose length equals the number of X_test rows."""
    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((50, 10))
    y_train = rng.standard_normal(50)
    X_test = rng.standard_normal((20, 10))
    preds = fit_xgboost(X_train, y_train, X_test)
    assert len(preds) == 20


# ─── Holt-Winters tests ───────────────────────────────────────────────────────

def test_fit_holt_winters_length():
    """Holt-Winters forecast array must have exactly n_forecast elements."""
    train = np.arange(1, 51, dtype=float)
    forecast = fit_holt_winters(train, n_forecast=10)
    assert len(forecast) == 10


# ─── HMM tests ────────────────────────────────────────────────────────────────

def test_fit_hmm_predict_length():
    """HMM predicted prices must have the same length as test_prices."""
    rng = np.random.default_rng(1)
    train_prices = np.abs(100.0 + np.cumsum(rng.normal(0, 1, 100)))
    test_prices = np.abs(100.0 + np.cumsum(rng.normal(0, 1, 20)))
    preds = fit_hmm_predict(train_prices, test_prices)
    assert len(preds) == 20
