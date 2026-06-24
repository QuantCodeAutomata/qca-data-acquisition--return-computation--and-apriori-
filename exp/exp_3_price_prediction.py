"""Experiment 3: Comparative Price Prediction — Att-BiLSTM vs 7 Baselines.

Trains and evaluates Att-BiLSTM, LSTM, GRU, BiLSTM (no attention),
Holt-Winters, ARIMA, HMM, and XGBoost on gold and bitcoin price series.
Reports RMSE, MAE, MAPE, R² for each model on the identical 30% test split.
Saves trained Att-BiLSTM models for use in exp_4.
"""
import json
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import (
    download_gold,
    download_btc,
    create_sliding_windows,
    train_test_split_windows,
    per_window_normalize,
    per_window_denormalize,
)
from src.models import (
    build_att_bilstm,
    build_lstm,
    build_gru,
    build_bilstm,
    train_deep_model,
    compute_metrics,
    fit_holt_winters,
    fit_arima_rolling,
    fit_hmm_predict,
    fit_xgboost,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

WINDOW_SIZE = 100
TRAIN_RATIO = 0.70

# Hyperparameters — Att-BiLSTM gets more capacity per paper
ATT_BILSTM_UNITS = 64
ATT_BILSTM_EPOCHS = 100
ATT_BILSTM_BATCH = 32
ATT_BILSTM_PATIENCE = 15

COMP_UNITS = 64       # comparison DL models
COMP_EPOCHS = 80
COMP_BATCH = 64
COMP_PATIENCE = 10


def prepare_data_for_asset(prices: pd.Series):
    """Create windows, per-window-normalize, split, and reshape for a given price series.

    Per-window normalization divides each window by its first price, making inputs
    scale-invariant. This avoids out-of-distribution issues when test prices exceed
    the training price range (common in crypto / commodities bull markets).

    Returns
    -------
    X_train_3d, y_train_norm, X_test_3d, y_test_raw, base_test,
    train_prices, test_prices, X_train_raw, X_test_raw, y_train_raw
    """
    X, y = create_sliding_windows(prices, window_size=WINDOW_SIZE)
    X_train_raw, y_train_raw, X_test_raw, y_test_raw = train_test_split_windows(
        X, y, train_ratio=TRAIN_RATIO, shuffle_train=True, random_seed=42
    )

    # Per-window normalization: divide each window by its first price
    X_train_norm, y_train_norm, _ = per_window_normalize(X_train_raw, y_train_raw)
    X_test_norm, _y_test_norm, base_test = per_window_normalize(X_test_raw, y_test_raw)

    # Reshape to (batch, timesteps, features) for RNNs
    n_train, n_test = len(X_train_norm), len(X_test_norm)
    X_train_3d = X_train_norm.reshape(n_train, WINDOW_SIZE, 1)
    X_test_3d = X_test_norm.reshape(n_test, WINDOW_SIZE, 1)

    # Raw prices for ARIMA / HMM (operate on absolute price levels)
    n_prices = len(prices)
    split_price_idx = int(TRAIN_RATIO * (n_prices - WINDOW_SIZE)) + WINDOW_SIZE
    train_prices = prices.values[:split_price_idx]
    test_prices = prices.values[split_price_idx:]

    return (X_train_3d, y_train_norm, X_test_3d, y_test_raw, base_test,
            train_prices, test_prices, X_train_raw, X_test_raw, y_train_raw)


def train_and_evaluate_all(prices: pd.Series, asset_name: str) -> dict:
    """Train all 8 models and return metrics dict.

    Parameters
    ----------
    prices : Daily closing price series
    asset_name : 'Gold' or 'Bitcoin'

    Returns
    -------
    dict mapping model_name -> {RMSE, MAE, MAPE, R2, y_pred}
    """
    print(f"\n{'─'*60}")
    print(f"Training models for {asset_name} ({len(prices)} price observations)")
    print(f"{'─'*60}")

    (X_train_3d, y_train_norm, X_test_3d, y_test_raw, base_test,
     train_prices, test_prices,
     X_train_raw, X_test_raw, y_train_raw) = prepare_data_for_asset(prices)

    results = {}

    # ── Att-BiLSTM ────────────────────────────────────────────
    print("\n[1/8] Training Att-BiLSTM (hidden=64, batch=32, epochs=100)...")
    mdl_att = build_att_bilstm(seq_len=WINDOW_SIZE,
                                hidden_units=ATT_BILSTM_UNITS, dropout_rate=0.20)
    train_deep_model(mdl_att, X_train_3d, y_train_norm,
                     epochs=ATT_BILSTM_EPOCHS, batch_size=ATT_BILSTM_BATCH,
                     patience=ATT_BILSTM_PATIENCE, verbose=0)
    # Predict normalized, then denormalize using test window base prices
    y_pred_att_norm = mdl_att.predict(X_test_3d, verbose=0).flatten()
    y_pred_att = per_window_denormalize(y_pred_att_norm, base_test)
    results["Att-BiLSTM"] = compute_metrics(y_test_raw, y_pred_att)
    results["Att-BiLSTM"]["y_pred"] = y_pred_att

    # Save Att-BiLSTM model for exp_4 (per-window norm is baked into predict_window())
    tag = asset_name.lower().replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"att_bilstm_{tag}.keras")
    mdl_att.save(model_path)
    # Save normalization flag so exp_4 knows to use per_window normalization
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{tag}.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump({"norm_type": "per_window"}, f)
    print(f"  Att-BiLSTM saved to {model_path}")

    # ── LSTM ──────────────────────────────────────────────────
    print("[2/8] Training LSTM...")
    mdl_lstm = build_lstm(seq_len=WINDOW_SIZE, hidden_units=COMP_UNITS, dropout_rate=0.20)
    train_deep_model(mdl_lstm, X_train_3d, y_train_norm,
                     epochs=COMP_EPOCHS, batch_size=COMP_BATCH, patience=COMP_PATIENCE, verbose=0)
    y_pred_lstm_norm = mdl_lstm.predict(X_test_3d, verbose=0).flatten()
    y_pred_lstm = per_window_denormalize(y_pred_lstm_norm, base_test)
    results["LSTM"] = compute_metrics(y_test_raw, y_pred_lstm)
    results["LSTM"]["y_pred"] = y_pred_lstm

    # ── GRU ───────────────────────────────────────────────────
    print("[3/8] Training GRU...")
    mdl_gru = build_gru(seq_len=WINDOW_SIZE, hidden_units=COMP_UNITS, dropout_rate=0.20)
    train_deep_model(mdl_gru, X_train_3d, y_train_norm,
                     epochs=COMP_EPOCHS, batch_size=COMP_BATCH, patience=COMP_PATIENCE, verbose=0)
    y_pred_gru_norm = mdl_gru.predict(X_test_3d, verbose=0).flatten()
    y_pred_gru = per_window_denormalize(y_pred_gru_norm, base_test)
    results["GRU"] = compute_metrics(y_test_raw, y_pred_gru)
    results["GRU"]["y_pred"] = y_pred_gru

    # ── BiLSTM (no attention) ─────────────────────────────────
    print("[4/8] Training BiLSTM (no attention)...")
    mdl_bi = build_bilstm(seq_len=WINDOW_SIZE, hidden_units=COMP_UNITS, dropout_rate=0.20)
    train_deep_model(mdl_bi, X_train_3d, y_train_norm,
                     epochs=COMP_EPOCHS, batch_size=COMP_BATCH, patience=COMP_PATIENCE, verbose=0)
    y_pred_bi_norm = mdl_bi.predict(X_test_3d, verbose=0).flatten()
    y_pred_bi = per_window_denormalize(y_pred_bi_norm, base_test)
    results["BiLSTM"] = compute_metrics(y_test_raw, y_pred_bi)
    results["BiLSTM"]["y_pred"] = y_pred_bi

    # ── Holt-Winters ──────────────────────────────────────────
    print("[5/8] Training Holt-Winters...")
    y_pred_hw = fit_holt_winters(train_prices, n_forecast=len(test_prices))
    results["Holt-Winters"] = compute_metrics(y_test_raw, y_pred_hw)
    results["Holt-Winters"]["y_pred"] = y_pred_hw

    # ── ARIMA (rolling one-step-ahead) ────────────────────────
    print("[6/8] Training ARIMA (rolling)... [this may take a few minutes]")
    y_pred_arima = fit_arima_rolling(train_prices, test_prices)
    results["ARIMA"] = compute_metrics(y_test_raw, y_pred_arima)
    results["ARIMA"]["y_pred"] = y_pred_arima

    # ── HMM ───────────────────────────────────────────────────
    print("[7/8] Training HMM (GaussianHMM)...")
    y_pred_hmm = fit_hmm_predict(train_prices, test_prices, n_components=3)
    results["HMM"] = compute_metrics(y_test_raw, y_pred_hmm)
    results["HMM"]["y_pred"] = y_pred_hmm

    # ── XGBoost ───────────────────────────────────────────────
    print("[8/8] Training XGBoost...")
    # XGBoost uses per-window normalized features; predict normalized, denormalize
    _, y_test_norm_xgb, base_test_xgb = per_window_normalize(X_test_raw, y_test_raw)
    X_train_norm_flat, y_train_norm_flat, _ = per_window_normalize(X_train_raw, y_train_raw)
    X_test_norm_flat, _, _ = per_window_normalize(X_test_raw, y_test_raw)
    y_pred_xgb_norm = fit_xgboost(X_train_norm_flat, y_train_norm_flat, X_test_norm_flat)
    y_pred_xgb = per_window_denormalize(y_pred_xgb_norm, base_test_xgb)
    results["XGBoost"] = compute_metrics(y_test_raw, y_pred_xgb)
    results["XGBoost"]["y_pred"] = y_pred_xgb

    return results, y_test_raw


def print_metrics_table(results: dict, asset: str) -> None:
    """Print Table 1 style metrics comparison."""
    print(f"\n{'='*72}")
    print(f"Table 1 — Prediction Metrics: {asset}")
    print(f"{'='*72}")
    header = f"{'Model':<16} {'RMSE':>10} {'MAE':>10} {'MAPE (%)':>10} {'R²':>8}"
    print(header)
    print("-" * 72)
    for model_name, m in results.items():
        print(f"{model_name:<16} {m['RMSE']:>10.2f} {m['MAE']:>10.2f} "
              f"{m['MAPE']:>10.4f} {m['R2']:>8.4f}")
    print("=" * 72)


def plot_predictions(results: dict, y_test: np.ndarray, asset: str) -> None:
    """Plot predicted vs actual prices for all models on test set."""
    n_show = min(200, len(y_test))  # show last 200 as in Figure 4
    x = np.arange(n_show)
    actual = y_test[-n_show:]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, actual, "k-", lw=2, label="Actual", zorder=10)

    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
              "#ff7f00", "#a65628", "#f781bf", "#999999"]
    for (name, m), color in zip(results.items(), colors):
        ax.plot(x, m["y_pred"][-n_show:], lw=1.2, color=color,
                linestyle="--", alpha=0.85, label=f"{name} (R²={m['R2']:.3f})")

    ax.set_title(f"{asset} — Predicted vs Actual Price (last {n_show} test days)", fontsize=13)
    ax.set_xlabel("Days (test set)")
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, f"exp3_{asset.lower()}_predictions.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def run_exp3() -> dict:
    """Execute experiment 3 for gold and bitcoin."""
    print("\n" + "=" * 60)
    print("EXP 3: Price Prediction — Att-BiLSTM vs 7 Baselines")
    print("=" * 60)

    gold_prices = download_gold(cache_dir=DATA_DIR)
    btc_prices = download_btc(cache_dir=DATA_DIR)

    all_metrics = {}

    for asset_name, prices in [("Gold", gold_prices), ("Bitcoin", btc_prices)]:
        model_results, y_test = train_and_evaluate_all(prices, asset_name)
        print_metrics_table(model_results, asset_name)
        plot_predictions(model_results, y_test, asset_name)
        # Store metrics without raw prediction arrays for JSON serialisation
        all_metrics[asset_name] = {
            name: {k: v for k, v in m.items() if k != "y_pred"}
            for name, m in model_results.items()
        }

    # Save metrics
    metrics_path = os.path.join(DATA_DIR, "exp3_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    return all_metrics


if __name__ == "__main__":
    metrics = run_exp3()
    for asset, mdl_metrics in metrics.items():
        att = mdl_metrics.get("Att-BiLSTM", {})
        print(f"\n{asset} Att-BiLSTM: RMSE={att.get('RMSE', 'N/A'):.2f}, "
              f"R²={att.get('R2', 'N/A'):.4f}")
