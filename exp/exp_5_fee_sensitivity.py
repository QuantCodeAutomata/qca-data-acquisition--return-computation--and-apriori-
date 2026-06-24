"""Experiment 5: Transaction Fee Sensitivity Analysis.

Re-runs the full trading simulation for gold (fees 0.2–1.2%) and bitcoin
(fees 1.5–3.5%), demonstrating that final returns decrease monotonically
as transaction costs increase. Produces bar charts and a results table.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import download_gold, download_btc
from src.sensitivity_analysis import (
    run_fee_sensitivity,
    check_monotonicity,
    estimate_breakeven_fee,
    print_sensitivity_table,
)
from src.trading_simulation import precompute_all_predictions

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODELS_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)

GOLD_FEES = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012]
BTC_FEES = [0.015, 0.020, 0.025, 0.030, 0.035]
PRO = 500.0


def load_artifacts(asset_name: str):
    """Load saved Att-BiLSTM model and scaler from exp_3."""
    import tensorflow as tf
    from src.models import _get_dot_product_attention_class

    tag = asset_name.lower().replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"att_bilstm_{tag}.keras")
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{tag}.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run exp_3 first.")

    DotProductAttention = _get_dot_product_attention_class()
    model = tf.keras.models.load_model(
        model_path, custom_objects={"DotProductAttention": DotProductAttention}
    )
    with open(scaler_path, "rb") as f:
        scalers = pickle.load(f)
    # exp_3 now saves {"norm_type": "per_window"} — per-window norm used internally
    return model, None


def load_streak_stats() -> tuple:
    stats_path = os.path.join(DATA_DIR, "streak_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            data = json.load(f)
        return data["gold"], data["btc"]
    return (
        {"u_n": 15, "M_u05": 0.004, "M_d01": -0.010},
        {"u_n": 12, "M_u05": 0.030, "M_d01": -0.060},
    )


def plot_fee_sensitivity(results: list, asset_name: str, initial_capital: float) -> None:
    """Bar chart of final portfolio value vs transaction fee level (Figures 11/12 style)."""
    fees_pct = [r["fee_pct"] for r in results]
    finals = [r["final_value"] for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        [str(f) for f in fees_pct],
        finals,
        color=["#2196F3" if v > initial_capital else "#F44336" for v in finals],
        alpha=0.85,
        edgecolor="white",
        width=0.6,
    )
    ax.axhline(y=initial_capital, color="red", linestyle="--", lw=1.5,
               label=f"Initial Capital ${initial_capital:.0f}")

    for bar, val in zip(bars, finals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"${val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Transaction Fee (%)", fontsize=12)
    ax.set_ylabel("Final Portfolio Value ($)", fontsize=12)
    ax.set_title(f"{asset_name}: Portfolio Value vs Transaction Fee", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"exp5_{asset_name.lower()}_fee_sensitivity.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def run_exp5() -> dict:
    """Execute experiment 5: fee sensitivity for gold and bitcoin."""
    print("\n" + "=" * 60)
    print("EXP 5: Transaction Fee Sensitivity Analysis")
    print("=" * 60)

    gold_prices = download_gold(cache_dir=DATA_DIR)
    btc_prices = download_btc(cache_dir=DATA_DIR)
    gold_stats, btc_stats = load_streak_stats()
    all_results = {}

    for asset_name, prices, stats, fee_grid in [
        ("Gold", gold_prices, gold_stats, GOLD_FEES),
        ("Bitcoin", btc_prices, btc_stats, BTC_FEES),
    ]:
        print(f"\n{'─'*55}")
        print(f"Fee sensitivity: {asset_name}")
        print(f"{'─'*55}")

        try:
            model, scaler = load_artifacts(asset_name.lower())
        except FileNotFoundError as e:
            print(f"WARNING: {e}")
            print("Skipping (run exp_3 first).")
            continue

        prices_arr = prices.values.astype(float)

        # Pre-compute predictions once — reuse across all fee levels
        print("Pre-computing Att-BiLSTM predictions (reused across all fee levels)...")
        preds_cache = precompute_all_predictions(
            prices_arr, model, scaler, window_size=100, n_forecast=3
        )

        results = run_fee_sensitivity(
            asset_name=asset_name,
            prices=prices_arr,
            fee_grid=fee_grid,
            u_n=stats["u_n"],
            M_u05=stats["M_u05"],
            M_d01=stats["M_d01"],
            PRO=PRO,
            model=model,
            scaler=scaler,
            precomputed_preds=preds_cache,
        )

        print_sensitivity_table(results, asset_name)

        # Monotonicity check
        is_mono = check_monotonicity(results)
        print(f"\nMonotonicity check (final values decrease with fee): {is_mono}")

        # Break-even estimation
        be_fee = estimate_breakeven_fee(results, PRO)
        print(f"Estimated break-even fee: {be_fee*100:.2f}%")

        plot_fee_sensitivity(results, asset_name, PRO)

        all_results[asset_name.lower()] = {
            "results": [
                {k: v for k, v in r.items() if k != "series"} for r in results
            ],
            "monotone": is_mono,
            "breakeven_fee_pct": float(be_fee * 100),
        }

    # Save to JSON
    sens_path = os.path.join(DATA_DIR, "exp5_sensitivity.json")
    with open(sens_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSensitivity results saved to: {sens_path}")

    return all_results


if __name__ == "__main__":
    results = run_exp5()
    for asset, r in results.items():
        print(f"\n{asset.capitalize()}: Monotone={r['monotone']}, "
              f"Break-even fee={r['breakeven_fee_pct']:.2f}%")
