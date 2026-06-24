"""Experiment 2: Position Management — Break-Even Recurrence, Exponential Fitting, and Allocation.

Reads streak statistics from exp_1 (or uses defaults), computes add-position sizes via
the break-even recurrence relation, fits an exponential model, and derives normalized
dollar allocations for the trading simulation.
"""
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.position_management import (
    compute_positions,
    fit_exponential,
    compute_allocations,
    validate_breakeven,
    compute_position_model,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Default placeholder statistics if exp_1 has not been run
GOLD_DEFAULTS = {"u_n": 15, "M_u05": 0.004, "M_d01": -0.010, "M_u09": 0.012}
BTC_DEFAULTS = {"u_n": 12, "M_u05": 0.030, "M_d01": -0.060, "M_u09": 0.080}

GOLD_FEE = 0.006   # 0.6% baseline for gold
BTC_FEE = 0.025    # 2.5% baseline for bitcoin
PRO = 500.0        # Initial capital per asset


def load_streak_stats() -> tuple:
    """Load streak statistics from exp_1 output JSON, or use defaults."""
    stats_path = os.path.join(DATA_DIR, "streak_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            data = json.load(f)
        gold_stats = data["gold"]
        btc_stats = data["btc"]
        print(f"Loaded streak stats from {stats_path}")
    else:
        gold_stats = GOLD_DEFAULTS.copy()
        btc_stats = BTC_DEFAULTS.copy()
        print("Using default streak statistics (run exp_1 first for asset-specific values)")
    return gold_stats, btc_stats


def plot_position_model(
    positions: list,
    s: np.ndarray,
    y: np.ndarray,
    r2: float,
    asset: str,
) -> None:
    """Plot position sizes, exponential fit, and allocations."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"{asset} — Position Management Model (R²={r2:.4f})", fontsize=13)

    idx = np.arange(1, len(positions) + 1)

    # Raw position sizes
    axes[0].bar(idx, positions, color="steelblue", alpha=0.8)
    axes[0].set_title("Break-Even Recurrence: p_k")
    axes[0].set_xlabel("Step k")
    axes[0].set_ylabel("Position size (unit)")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Log transform + exponential fit
    log_p = np.log(np.array(positions))
    axes[1].scatter(idx, log_p, color="tomato", zorder=3, label="log(p_k)")
    axes[1].plot(idx, np.log(s), "k--", lw=1.5, label=f"Fit: log(a) + k, R²={r2:.3f}")
    axes[1].set_title("Exponential Fit: log(s_i) = log(a) + i")
    axes[1].set_xlabel("Step i")
    axes[1].set_ylabel("log(p_i)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Dollar allocations y_i
    axes[2].bar(idx, y, color="mediumseagreen", alpha=0.8)
    axes[2].set_title(f"Normalized Allocations y_i (sum=${np.sum(y):.2f})")
    axes[2].set_xlabel("Step i")
    axes[2].set_ylabel("Dollar allocation ($)")
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"exp2_{asset.lower()}_position_model.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def run_exp2() -> dict:
    """Execute experiment 2 for gold and bitcoin.

    Returns
    -------
    dict with 'gold' and 'btc' position model outputs
    """
    print("\n" + "=" * 60)
    print("EXP 2: Position Management Model")
    print("=" * 60)

    gold_stats, btc_stats = load_streak_stats()

    outputs = {}
    for asset_name, stats, a_fee in [
        ("Gold", gold_stats, GOLD_FEE),
        ("Bitcoin", btc_stats, BTC_FEE),
    ]:
        print(f"\n--- {asset_name} ---")
        print(f"  u_n={stats['u_n']}, M_u05={stats['M_u05']:.6f}, "
              f"M_d01={stats['M_d01']:.6f}, fee={a_fee*100:.1f}%")

        # ── Step 4: Compute positions via recurrence ──────────
        model_out = compute_position_model(
            u_n=stats["u_n"],
            M_u05=stats["M_u05"],
            M_d01=stats["M_d01"],
            a_fee=a_fee,
            PRO=PRO,
        )
        positions = model_out["positions"]
        a_param = model_out["a"]
        s = model_out["s"]
        r2 = model_out["r2"]
        y = model_out["y"]
        pnl = model_out["pnl"]

        print(f"  Exponential fit: a = {a_param:.6f}, R² = {r2:.4f}")
        assert r2 > 0.95, f"Exponential fit R² {r2:.4f} is below 0.95 threshold"
        print(f"  Sum(y_i) = ${np.sum(y):.2f}  (should equal ${PRO:.2f})")
        print(f"  Break-even P&L = {pnl:.6f}  (should be ~0)")

        # ── Step 9: Visualise ─────────────────────────────────
        plot_position_model(positions, s, y, r2, asset_name)

        outputs[asset_name.lower().replace("bitcoin", "btc")] = {
            "positions": positions,
            "a": float(a_param),
            "r2": float(r2),
            "y": y.tolist(),
            "pnl": float(pnl),
        }

    # Save y_alloc arrays for exp_4 and exp_5
    alloc_path = os.path.join(DATA_DIR, "position_allocations.pkl")
    with open(alloc_path, "wb") as f:
        pickle.dump(
            {
                "y_gold": np.array(outputs["gold"]["y"]),
                "y_btc": np.array(outputs["btc"]["y"]),
            },
            f,
        )
    print(f"\nAllocations saved to: {alloc_path}")

    return outputs


if __name__ == "__main__":
    result = run_exp2()
    for asset, out in result.items():
        print(f"\n{asset.upper()}: R²={out['r2']:.4f}, "
              f"sum(y_i)=${sum(out['y']):.2f}, PnL={out['pnl']:.6f}")
