"""Targeted Att-BiLSTM retraining with optimised batch size for CPU.

Uses batch_size=128 (4x larger than original) to train faster while keeping
the same architecture and RMSprop/MAE loss as specified in the paper.
Updates only the Att-BiLSTM entry in data/exp3_metrics.json; all other
model metrics are preserved from the previous exp_3 run.
"""
import json
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
    train_deep_model,
    compute_metrics,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODELS_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

WINDOW_SIZE = 100
TRAIN_RATIO = 0.70

# Optimised hyperparameters for CPU training
EPOCHS = 200          # more epochs to compensate for larger batch
BATCH_SIZE = 128      # 4x original; reduces steps/epoch for faster wall-clock time
PATIENCE = 25         # larger patience to allow convergence with bigger batches
HIDDEN_UNITS = 64     # unchanged from paper


def retrain_asset(prices: pd.Series, asset_name: str, tag: str) -> dict:
    """Retrain Att-BiLSTM for one asset and return updated metrics dict entry."""
    import tensorflow as tf
    tf.random.set_seed(42)

    print(f"\n{'='*60}")
    print(f"Retraining Att-BiLSTM for {asset_name} ({len(prices)} observations)")
    print(f"  batch={BATCH_SIZE}, epochs={EPOCHS}, patience={PATIENCE}")
    print(f"{'='*60}")

    # ---------- data preparation ----------------------------------------
    X, y = create_sliding_windows(prices, window_size=WINDOW_SIZE)
    X_train_raw, y_train_raw, X_test_raw, y_test_raw = train_test_split_windows(
        X, y, train_ratio=TRAIN_RATIO, shuffle_train=True, random_seed=42
    )

    X_train_norm, y_train_norm, _ = per_window_normalize(X_train_raw, y_train_raw)
    X_test_norm, _, base_test = per_window_normalize(X_test_raw, y_test_raw)

    n_train = len(X_train_norm)
    n_test = len(X_test_norm)
    X_train_3d = X_train_norm.reshape(n_train, WINDOW_SIZE, 1)
    X_test_3d = X_test_norm.reshape(n_test, WINDOW_SIZE, 1)

    # ---------- build & train -------------------------------------------
    model = build_att_bilstm(
        seq_len=WINDOW_SIZE, hidden_units=HIDDEN_UNITS, dropout_rate=0.20
    )
    model.summary(print_fn=lambda x: None)  # suppress summary output

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=PATIENCE, restore_best_weights=True, monitor="val_loss"
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5, patience=10, min_lr=1e-5, monitor="val_loss", verbose=0
        ),
    ]

    history = model.fit(
        X_train_3d,
        y_train_norm,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.10,
        callbacks=callbacks,
        verbose=1,
    )
    best_val_loss = min(history.history["val_loss"])
    actual_epochs = len(history.history["loss"])
    print(f"  Training done: {actual_epochs} epochs, best val_loss={best_val_loss:.6f}")

    # ---------- evaluate -----------------------------------------------
    y_pred_norm = model.predict(X_test_3d, verbose=0).flatten()
    y_pred = per_window_denormalize(y_pred_norm, base_test)
    metrics = compute_metrics(y_test_raw, y_pred)
    print(
        f"  {asset_name} Att-BiLSTM → "
        f"RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}, "
        f"MAPE={metrics['MAPE']:.4f}, R²={metrics['R2']:.4f}"
    )

    # ---------- save model ----------------------------------------------
    model_path = os.path.join(MODELS_DIR, f"att_bilstm_{tag}.keras")
    model.save(model_path)
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{tag}.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump({"norm_type": "per_window"}, f)
    print(f"  Model saved → {model_path}")

    # return metrics without y_pred for JSON serialisation
    return {k: v for k, v in metrics.items() if k != "y_pred"}


def main():
    import random
    random.seed(42)
    np.random.seed(42)

    # ── Load prices ──────────────────────────────────────────────────────
    print("Loading price data...")
    gold_prices = download_gold()
    btc_prices = download_btc()

    # ── Retrain ──────────────────────────────────────────────────────────
    gold_metrics = retrain_asset(gold_prices, "Gold", "gold")
    btc_metrics = retrain_asset(btc_prices, "Bitcoin", "bitcoin")

    # ── Update exp3_metrics.json  ────────────────────────────────────────
    metrics_path = os.path.join(DATA_DIR, "exp3_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {"Gold": {}, "Bitcoin": {}}

    all_metrics.setdefault("Gold", {})["Att-BiLSTM"] = gold_metrics
    all_metrics.setdefault("Bitcoin", {})["Att-BiLSTM"] = btc_metrics

    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=4)
    print(f"\nMetrics updated in {metrics_path}")

    print("\nSummary:")
    print(f"  Gold    Att-BiLSTM  RMSE={gold_metrics['RMSE']:.2f}  R²={gold_metrics['R2']:.4f}")
    print(f"  Bitcoin Att-BiLSTM  RMSE={btc_metrics['RMSE']:.2f}  R²={btc_metrics['R2']:.4f}")
    print("\nDone. Run exp_4 next.")


if __name__ == "__main__":
    main()
