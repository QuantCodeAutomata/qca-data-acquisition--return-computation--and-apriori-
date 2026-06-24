"""Experiment 1: Data Acquisition, Return Computation, and Apriori Streak Analysis.

Downloads gold and bitcoin daily closing prices, computes custom M_i returns,
and applies Apriori-based consecutive streak analysis to derive position management
parameters: M_u0.9, M_u0.5, M_d0.1, and u_n.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import download_gold, download_btc, compute_M
from src.streak_analysis import compute_streak_stats, validate_M_range, print_streak_stats

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def plot_M_series(M: pd.Series, asset: str) -> None:
    """Plot M_i return series over time (Figure 7 style)."""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(M.index, M.values, lw=0.8, color="steelblue", alpha=0.8)
    ax.axhline(0, color="black", lw=0.5, linestyle="--")
    ax.set_title(f"{asset} — Custom Return M_i = (p_i − p_{{i-1}}) / p_i", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("M_i")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"exp1_{asset.lower()}_M_series.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def plot_streak_distribution(stats: dict, asset: str) -> None:
    """Plot m_j and n_j streak count distributions (Figure 8 style)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{asset} — Streak Length Distributions", fontsize=14)

    m_j = stats["m_j"]
    n_j = stats["n_j"]
    max_j = max(
        (max(m_j.keys()) if m_j else 1),
        (max(n_j.keys()) if n_j else 1),
    )
    j_vals = list(range(1, max_j + 1))

    # Rise runs (m_j)
    rise_counts = [m_j.get(j, 0) for j in j_vals]
    axes[0].bar(j_vals, rise_counts, color="mediumseagreen", edgecolor="white", width=0.6)
    axes[0].set_title("Rise Runs: m_j (count vs. run length j)")
    axes[0].set_xlabel("Run length j")
    axes[0].set_ylabel("Count m_j")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Fall runs (n_j)
    fall_counts = [n_j.get(j, 0) for j in j_vals]
    axes[1].bar(j_vals, fall_counts, color="tomato", edgecolor="white", width=0.6)
    axes[1].set_title("Fall Runs: n_j (count vs. run length j)")
    axes[1].set_xlabel("Run length j")
    axes[1].set_ylabel("Count n_j")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"exp1_{asset.lower()}_streak_distribution.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def run_exp1() -> dict:
    """Execute experiment 1 for both gold and bitcoin.

    Returns
    -------
    dict with 'gold' and 'btc' sub-dicts of streak statistics
    """
    print("\n" + "=" * 60)
    print("EXP 1: Data Acquisition & Apriori Streak Analysis")
    print("=" * 60)

    # ── Step 1: Download data ──────────────────────────────────
    print("\nDownloading gold prices (GC=F, 2014-01-01 to 2021-09-10)...")
    gold_prices = download_gold(cache_dir=DATA_DIR)
    print(f"Gold: {len(gold_prices)} trading days | "
          f"from {gold_prices.index[0].date()} to {gold_prices.index[-1].date()}")

    print("\nDownloading bitcoin prices (BTC-USD, 2016-01-01 to 2021-09-10)...")
    btc_prices = download_btc(cache_dir=DATA_DIR)
    print(f"Bitcoin: {len(btc_prices)} trading days | "
          f"from {btc_prices.index[0].date()} to {btc_prices.index[-1].date()}")

    # ── Step 2: Compute M_i returns ───────────────────────────
    print("\nComputing M_i returns (denominator = current price p_i)...")
    M_gold = compute_M(gold_prices)
    M_btc = compute_M(btc_prices)
    print(f"Gold M_i: {len(M_gold)} observations")
    print(f"Bitcoin M_i: {len(M_btc)} observations")

    # ── Step 10: Validate ranges ──────────────────────────────
    validate_M_range(M_gold, "Gold", gain_max=0.10, decline_min=-0.10)
    # Bitcoin has extreme historical moves; M_i formula amplifies large drops
    # (M_i denominator is current price, so large falls give |M_i| > 0.35)
    validate_M_range(M_btc, "Bitcoin", gain_max=0.70, decline_min=-0.70)

    # ── Steps 3–8: Streak analysis ────────────────────────────
    print("\nRunning Apriori streak analysis for Gold...")
    stats_gold = compute_streak_stats(M_gold)
    print_streak_stats(stats_gold, "Gold")

    print("\nRunning Apriori streak analysis for Bitcoin...")
    stats_btc = compute_streak_stats(M_btc)
    print_streak_stats(stats_btc, "Bitcoin")

    # ── Step 9: Visualizations ────────────────────────────────
    print("\nGenerating plots...")
    plot_M_series(M_gold, "Gold")
    plot_M_series(M_btc, "Bitcoin")
    plot_streak_distribution(stats_gold, "Gold")
    plot_streak_distribution(stats_btc, "Bitcoin")

    # ── Save stats for downstream experiments ─────────────────
    output = {
        "gold": {
            "u_n": int(stats_gold["u_n"]),
            "M_u09": float(stats_gold["M_u09"]),
            "M_u05": float(stats_gold["M_u05"]),
            "M_d01": float(stats_gold["M_d01"]),
            "len_threshold": float(stats_gold["len_threshold"]),
        },
        "btc": {
            "u_n": int(stats_btc["u_n"]),
            "M_u09": float(stats_btc["M_u09"]),
            "M_u05": float(stats_btc["M_u05"]),
            "M_d01": float(stats_btc["M_d01"]),
            "len_threshold": float(stats_btc["len_threshold"]),
        },
    }

    stats_path = os.path.join(DATA_DIR, "streak_stats.json")
    with open(stats_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nStreak stats saved to: {stats_path}")

    return output


if __name__ == "__main__":
    results = run_exp1()
    print("\nDone. Streak statistics summary:")
    for asset, stats in results.items():
        print(f"  {asset.upper()}: u_n={stats['u_n']}, M_u05={stats['M_u05']:.6f}, "
              f"M_d01={stats['M_d01']:.6f}")
