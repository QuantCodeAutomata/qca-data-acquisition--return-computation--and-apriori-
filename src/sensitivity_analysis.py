"""Transaction fee sensitivity analysis utilities."""
from typing import Dict, List, Optional

import numpy as np
from scipy.interpolate import interp1d

from src.position_management import compute_positions, fit_exponential, compute_allocations
from src.trading_simulation import run_trading_simulation


def run_fee_sensitivity(
    asset_name: str,
    prices: np.ndarray,
    fee_grid: List[float],
    u_n: int,
    M_u05: float,
    M_d01: float,
    PRO: float,
    model,
    scaler,
    precomputed_preds: Optional[List] = None,
) -> List[Dict]:
    """Run trading simulation across a grid of fee levels.

    Position allocations y_i are recomputed for each fee level.
    Note: the recurrence ratio (M_d01/u_n) is fee-independent, so p_k
    values are identical across fees; only simulation execution differs.

    Parameters
    ----------
    asset_name : Label for the asset (e.g., 'Gold', 'Bitcoin')
    prices : Full daily price series (numpy array)
    fee_grid : List of fee rates to test (e.g., [0.002, 0.004, ...])
    u_n : Max consecutive decline steps from streak analysis
    M_u05 : Median gain
    M_d01 : 10th percentile decline
    PRO : Initial capital
    model : Trained Att-BiLSTM model
    scaler : Fitted MinMaxScaler
    precomputed_preds : Optional cached predictions for speed

    Returns
    -------
    List of result dicts with keys: fee, fee_pct, final_value, return_pct
    """
    results = []

    for a_fee in fee_grid:
        print(f"\nRunning {asset_name} simulation with fee={a_fee*100:.1f}%")

        # Recompute position allocations for this fee
        positions = compute_positions(u_n, M_u05, M_d01)
        _, s, _ = fit_exponential(positions)
        y_alloc = compute_allocations(s, PRO)

        final_value, portfolio_series = run_trading_simulation(
            prices=prices,
            y_alloc=y_alloc,
            u_n=u_n,
            a_fee=a_fee,
            PRO=PRO,
            model=model,
            scaler=scaler,
            asset_name=asset_name,
            precomputed_preds=precomputed_preds,
        )

        results.append(
            {
                "fee": a_fee,
                "fee_pct": round(a_fee * 100, 2),
                "final_value": final_value,
                "return_pct": (final_value - PRO) / PRO * 100.0,
                "series": portfolio_series,
            }
        )

    return results


def check_monotonicity(results: List[Dict]) -> bool:
    """Verify final portfolio values decrease monotonically with increasing fee.

    Parameters
    ----------
    results : List of result dicts from run_fee_sensitivity

    Returns
    -------
    True if strictly decreasing, False otherwise
    """
    finals = [r["final_value"] for r in results]
    return all(finals[i] >= finals[i + 1] for i in range(len(finals) - 1))


def estimate_breakeven_fee(results: List[Dict], PRO: float = 500.0) -> float:
    """Estimate the fee at which strategy breaks even (final_value == PRO).

    Uses linear interpolation within the tested range, or linear extrapolation
    beyond it.

    Parameters
    ----------
    results : List of result dicts from run_fee_sensitivity
    PRO : Initial capital (break-even threshold)

    Returns
    -------
    Estimated break-even fee rate (as decimal, e.g., 0.02 = 2%)
    """
    fees = [r["fee"] for r in results]
    finals = [r["final_value"] for r in results]

    # Check if break-even is within the tested range
    if min(finals) <= PRO <= max(finals):
        f_interp = interp1d(finals[::-1], fees[::-1], kind="linear")
        return float(f_interp(PRO))

    # Extrapolate beyond the range
    slope = (finals[-1] - finals[-2]) / (fees[-1] - fees[-2])
    if slope == 0:
        return fees[-1]
    return float(fees[-1] + (PRO - finals[-1]) / slope)


def print_sensitivity_table(results: List[Dict], asset_name: str) -> None:
    """Print formatted sensitivity analysis results table.

    Parameters
    ----------
    results : List of result dicts
    asset_name : Asset label for table header
    """
    print(f"\n{'='*55}")
    print(f"Fee Sensitivity Results: {asset_name}")
    print(f"{'='*55}")
    print(f"{'Fee (%)':>8} | {'Final Value ($)':>16} | {'Return (%)':>12}")
    print(f"{'-'*8}-+-{'-'*16}-+-{'-'*12}")
    for r in results:
        print(f"{r['fee_pct']:>8.1f} | {r['final_value']:>16,.2f} | {r['return_pct']:>12.2f}")
    print(f"{'='*55}")
