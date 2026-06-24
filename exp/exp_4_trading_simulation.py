"""Experiment 4: Full Trading Simulation — Modified Greedy Algorithm with VaR Filter.

Uses the trained Att-BiLSTM model, pre-computed position allocations,
and historical 95% VaR to simulate daily trading for gold and bitcoin
from initial capital of $500 each through September 10, 2021.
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

from src.data_loader import download_gold, download_btc
from src.position_management import compute_positions, fit_exponential, compute_allocations
from src.trading_simulation import run_trading_simulation, precompute_all_predictions

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODELS_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)

PRO = 500.0
GOLD_FEE = 0.006
BTC_FEE = 0.025


def load_artifacts(asset_name: str):
    """Load trained Att-BiLSTM model and scaler from exp_3 outputs.

    Parameters
    ----------
    asset_name : 'gold' or 'bitcoin'

    Returns
    -------
    model, scaler_X (MinMaxScaler for input windows)
    """
    import tensorflow as tf
    from src.models import _get_dot_product_attention_class

    tag = asset_name.lower().replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"att_bilstm_{tag}.keras")
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{tag}.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\nPlease run exp_3 first."
        )

    DotProductAttention = _get_dot_product_attention_class()
    model = tf.keras.models.load_model(
        model_path, custom_objects={"DotProductAttention": DotProductAttention}
    )

    with open(scaler_path, "rb") as f:
        scalers = pickle.load(f)

    # New exp_3 saves {"norm_type": "per_window"} — no scaler object needed;
    # trading_simulation.predict_next_days handles per-window normalization internally.
    # Return None as scaler; the simulation will normalise by first price of each window.
    return model, None


def load_streak_stats() -> tuple:
    """Load streak statistics from exp_1, or use defaults."""
    stats_path = os.path.join(DATA_DIR, "streak_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            data = json.load(f)
        return data["gold"], data["btc"]

    print("Using default streak statistics (run exp_1 first)")
    return (
        {"u_n": 15, "M_u05": 0.004, "M_d01": -0.010},
        {"u_n": 12, "M_u05": 0.030, "M_d01": -0.060},
    )


def load_or_compute_allocations(stats: dict, a_fee: float, PRO: float = 500.0) -> np.ndarray:
    """Load pre-computed allocations or derive them from streak stats."""
    positions = compute_positions(stats["u_n"], stats["M_u05"], stats["M_d01"])
    _, s, _ = fit_exponential(positions)
    return compute_allocations(s, PRO)


def plot_portfolio_values(
    dates: np.ndarray,
    gold_values: list,
    btc_values: list,
) -> None:
    """Plot individual and combined portfolio value time series."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Portfolio Value Over Time — Simulated Trading", fontsize=13)

    n_gold = len(gold_values)
    n_btc = len(btc_values)

    axes[0].plot(range(n_gold), gold_values, lw=1.5, color="gold", label="Gold")
    axes[0].axhline(PRO, color="red", lw=0.8, linestyle="--", label=f"Initial ${PRO:.0f}")
    axes[0].set_title("Gold Portfolio Value")
    axes[0].set_xlabel("Trading Days")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(n_btc), btc_values, lw=1.5, color="darkorange", label="Bitcoin")
    axes[1].axhline(PRO, color="red", lw=0.8, linestyle="--", label=f"Initial ${PRO:.0f}")
    axes[1].set_title("Bitcoin Portfolio Value")
    axes[1].set_xlabel("Trading Days")
    axes[1].set_ylabel("Portfolio Value ($)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Combined (align lengths)
    n_min = min(n_gold, n_btc)
    combined = [g + b for g, b in zip(gold_values[-n_min:], btc_values[-n_min:])]
    axes[2].plot(range(n_min), combined, lw=1.5, color="purple", label="Combined")
    axes[2].axhline(PRO * 2, color="red", lw=0.8, linestyle="--",
                    label=f"Initial ${PRO*2:.0f}")
    axes[2].set_title("Combined Portfolio Value")
    axes[2].set_xlabel("Trading Days")
    axes[2].set_ylabel("Portfolio Value ($)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp4_portfolio_values.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def run_exp4() -> dict:
    """Execute experiment 4 trading simulation for gold and bitcoin."""
    print("\n" + "=" * 60)
    print("EXP 4: Full Trading Simulation")
    print("=" * 60)

    gold_prices = download_gold(cache_dir=DATA_DIR)
    btc_prices = download_btc(cache_dir=DATA_DIR)
    gold_stats, btc_stats = load_streak_stats()

    all_results = {}

    for asset_name, prices, stats, a_fee in [
        ("gold", gold_prices, gold_stats, GOLD_FEE),
        ("bitcoin", btc_prices, btc_stats, BTC_FEE),
    ]:
        print(f"\n--- Loading Att-BiLSTM for {asset_name.capitalize()} ---")
        try:
            model, scaler = load_artifacts(asset_name)
        except FileNotFoundError as e:
            print(f"WARNING: {e}")
            print("Skipping simulation (run exp_3 first to generate model artifacts).")
            continue

        y_alloc = load_or_compute_allocations(stats, a_fee, PRO)
        print(f"  Allocation array length: {len(y_alloc)}, sum=${np.sum(y_alloc):.2f}")

        prices_arr = prices.values.astype(float)

        print(f"\nPre-computing all {asset_name.capitalize()} predictions (batched)...")
        precomputed_preds = precompute_all_predictions(prices_arr, model, scaler, batch_size=512)
        print(f"  Done: {len(precomputed_preds)} prediction windows.")

        print(f"\nRunning simulation for {asset_name.capitalize()}...")
        final_value, portfolio_values = run_trading_simulation(
            prices=prices_arr,
            y_alloc=y_alloc,
            u_n=stats["u_n"],
            a_fee=a_fee,
            PRO=PRO,
            model=model,
            scaler=scaler,
            asset_name=asset_name.capitalize(),
            precomputed_preds=precomputed_preds,
        )

        all_results[asset_name] = {
            "final_value": final_value,
            "return_pct": (final_value - PRO) / PRO * 100,
            "portfolio_values": portfolio_values,
        }

    if "gold" in all_results and "bitcoin" in all_results:
        combined = all_results["gold"]["final_value"] + all_results["bitcoin"]["final_value"]
        print(f"\nCombined final portfolio: ${combined:,.2f}")
        print(f"Target: ~$216,133 | Actual: ${combined:,.2f}")

        plot_portfolio_values(
            np.array([]),
            all_results["gold"]["portfolio_values"],
            all_results["bitcoin"]["portfolio_values"],
        )

        # Save portfolio series for exp_5
        portfolio_path = os.path.join(DATA_DIR, "portfolio_values.pkl")
        with open(portfolio_path, "wb") as f:
            pickle.dump(all_results, f)
        print(f"Portfolio values saved to: {portfolio_path}")

    return all_results


if __name__ == "__main__":
    results = run_exp4()
    for asset, r in results.items():
        print(f"\n{asset.capitalize()}: ${r['final_value']:,.2f}  ({r['return_pct']:.1f}%)")
