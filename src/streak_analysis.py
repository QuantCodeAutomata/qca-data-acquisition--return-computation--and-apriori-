"""Apriori-based consecutive streak analysis for return series."""
from collections import Counter
from itertools import groupby
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_streak_stats(M: pd.Series) -> Dict:
    """Full Apriori-based streak analysis of the return series M_i.

    Steps:
      1. Separate M_i into gains (>0) and declines (<0)
      2. Create binary direction sequence (+1, -1), skip zeros
      3. Run-length encode via itertools.groupby
      4. Compute m_j (rise run counts) and n_j (fall run counts)
      5. Compute threshold statistics M_u0.9, M_u0.5, M_d0.1, u_n

    Parameters
    ----------
    M : pd.Series of M_i return values

    Returns
    -------
    dict with keys:
        gains, declines, rise_runs, fall_runs, all_lengths,
        m_j, n_j, len_threshold, u_n, M_u09, M_u05, M_d01
    """
    values = M.values.astype(float)
    gains = values[values > 0]
    declines = values[values < 0]

    # Binary direction series (skip zeros)
    direction = np.sign(values)
    nonzero_dir = direction[direction != 0]

    # Run-length encoding — using itertools.groupby (Context7 confirmed std library)
    runs: List[Tuple[float, int]] = [
        (key, sum(1 for _ in grp)) for key, grp in groupby(nonzero_dir)
    ]

    rise_runs = [length for d, length in runs if d == 1]
    fall_runs = [length for d, length in runs if d == -1]
    all_lengths = [length for _, length in runs]

    m_j = Counter(rise_runs)   # count of rise runs of length exactly j
    n_j = Counter(fall_runs)   # count of fall runs of length exactly j

    len_threshold = float(np.percentile(all_lengths, 90)) if all_lengths else 1.0
    u_n = int(sum(1 for l in all_lengths if l > len_threshold))

    # Guard against empty arrays (all-positive or all-negative series)
    M_u09 = float(np.percentile(gains, 90)) if gains.size > 0 else float("nan")
    M_u05 = float(np.percentile(gains, 50)) if gains.size > 0 else float("nan")
    M_d01 = float(np.percentile(declines, 10)) if declines.size > 0 else float("nan")

    return {
        "gains": gains,
        "declines": declines,
        "rise_runs": rise_runs,
        "fall_runs": fall_runs,
        "all_lengths": all_lengths,
        "m_j": dict(m_j),
        "n_j": dict(n_j),
        "len_threshold": len_threshold,
        "u_n": u_n,
        "M_u09": M_u09,
        "M_u05": M_u05,
        "M_d01": M_d01,
    }


def validate_M_range(
    M: pd.Series, asset: str, gain_max: float = 0.35, decline_min: float = -0.35
) -> None:
    """Validate that M_i values are within plausible range for the asset."""
    assert M.max() < gain_max, (
        f"{asset}: M_i max {M.max():.4f} exceeds expected {gain_max}"
    )
    assert M.min() > decline_min, (
        f"{asset}: M_i min {M.min():.4f} below expected {decline_min}"
    )
    print(f"{asset}: M_i range [{M.min():.4f}, {M.max():.4f}] — VALID")


def print_streak_stats(stats: Dict, asset: str) -> None:
    """Print formatted streak statistics."""
    sep = "=" * 50
    print(f"\n{sep}")
    print(f"Streak Statistics: {asset}")
    print(sep)
    print(f"  M_u0.9 (90th pct of gains)    = {stats['M_u09']:.6f}")
    print(f"  M_u0.5 (median of gains)      = {stats['M_u05']:.6f}")
    print(f"  M_d0.1 (10th pct of declines) = {stats['M_d01']:.6f}")
    print(f"  len_threshold (90th pct runs) = {stats['len_threshold']:.1f}")
    print(f"  u_n (runs exceeding thresh.)  = {stats['u_n']}")
    print(f"  Total rise runs               = {len(stats['rise_runs'])}")
    print(f"  Total fall runs               = {len(stats['fall_runs'])}")
    max_rise = max(stats["rise_runs"]) if stats["rise_runs"] else 0
    max_fall = max(stats["fall_runs"]) if stats["fall_runs"] else 0
    print(f"  Max rise run length           = {max_rise}")
    print(f"  Max fall run length           = {max_fall}")
