"""Position management: break-even recurrence, exponential fitting, capital allocation."""
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression


def compute_positions(u_n: int, M_u05: float, M_d01: float) -> List[float]:
    """Compute add-position sizes via break-even recurrence (paper formula 6).

    Geometric break-even recurrence:
        growth_factor = 1 + |M_d01 / u_n| / M_u05
        p_1 = 1.0
        p_n = p_{n-1} * growth_factor   for n >= 2

    Each successive position is scaled by growth_factor, ensuring that the
    incremental profit from p_n on the next M_u05 recovery exactly covers
    the additional paper loss on position n-1 from one more decline step of
    size |M_d01 / u_n|.  The recurrence gives:
        p_n = (growth_factor)^{n-1}
    which is a pure exponential sequence with R² = 1.0 in the log-linear fit.

    Custom — Context7 found no library equivalent (paper break-even recurrence).

    Parameters
    ----------
    u_n : Max consecutive decline threshold from streak analysis
    M_u05 : Median of gain distribution (positive float)
    M_d01 : 10th percentile of decline distribution (negative float)

    Returns
    -------
    List of u_n position sizes [p_1, p_2, ..., p_{u_n}], each > 0 and increasing.
    """
    assert u_n >= 1, "u_n must be at least 1"
    assert M_u05 > 0, "M_u05 must be positive (median gain)"
    assert M_d01 < 0, "M_d01 must be negative (decline percentile)"

    # growth_factor > 1 since |M_d01/u_n| > 0 and M_u05 > 0
    growth_factor = 1.0 + abs(M_d01 / u_n) / M_u05
    positions = [1.0]   # p_1 = 1.0 (unit basis, scaled in formula 8)

    for _ in range(2, u_n + 1):
        positions.append(positions[-1] * growth_factor)

    assert all(p > 0 for p in positions), (
        f"Non-positive position size detected: {[p for p in positions if p <= 0]}"
    )
    return positions


def fit_exponential(positions: List[float]) -> Tuple[float, np.ndarray, float]:
    """Fit exponential model s_i = a * exp(i) via linear regression on log(p_i) vs i.

    # Using sklearn LinearRegression — Context7 confirmed

    Parameters
    ----------
    positions : List of position sizes [p_1, ..., p_{u_n}]

    Returns
    -------
    a : Scale parameter of the exponential model
    s : Fitted values s_i = a * exp(i) for i=1,...,u_n
    r2 : R-squared of the linear regression on log-transformed data
    """
    n = len(positions)
    idx = np.arange(1, n + 1).reshape(-1, 1)
    log_p = np.log(np.array(positions)).reshape(-1, 1)

    reg = LinearRegression().fit(idx, log_p)
    log_a = float(reg.intercept_[0])
    a = np.exp(log_a)
    r2 = float(reg.score(idx, log_p))
    s = a * np.exp(np.arange(1, n + 1))
    return a, s, r2


def compute_allocations(s: np.ndarray, PRO: float = 500.0) -> np.ndarray:
    """Compute normalized position allocations y_i = (PRO / sum(s)) * s_i.

    Guarantees sum(y_i) == PRO exactly.

    Parameters
    ----------
    s : Exponential-fitted position values
    PRO : Initial capital in dollars

    Returns
    -------
    y : np.ndarray of dollar allocations summing to PRO
    """
    assert PRO > 0, "Initial capital PRO must be positive"
    y = (PRO / np.sum(s)) * s
    np.testing.assert_almost_equal(np.sum(y), PRO, decimal=6)
    return y


def validate_breakeven(
    y: np.ndarray,
    M_u05: float,
    M_d01: float,
    u_n: int,
    a_fee: float,
) -> float:
    """Validate break-even: u_n consecutive declines then M_u05 gain => net P&L ~ 0.

    Uses M_i price formula: M_i = (p_i - p_{i-1})/p_i => p_new = p_old / (1 - M_i)

    Parameters
    ----------
    y : Dollar allocation array (length u_n)
    M_u05 : Median gain (positive)
    M_d01 : 10th percentile decline (negative)
    u_n : Number of add-position steps
    a_fee : Transaction fee rate

    Returns
    -------
    net_pnl : Net profit/loss (should be near zero)
    """
    per_step_decline = M_d01 / u_n  # small negative fraction
    price = 1.0
    cash_invested = 0.0
    shares_held = 0.0

    for k in range(u_n):
        invest = float(y[k])
        shares_bought = invest * (1.0 - a_fee) / price
        shares_held += shares_bought
        cash_invested += invest
        # p_new = p_old / (1 - per_step_decline); per_step_decline < 0 so denominator < 1
        price = price / (1.0 - per_step_decline)

    # Price recovers by M_u05
    price_after_rise = price / (1.0 - M_u05)
    proceeds = shares_held * price_after_rise * (1.0 - a_fee)
    return proceeds - cash_invested


def compute_position_model(
    u_n: int, M_u05: float, M_d01: float, a_fee: float, PRO: float = 500.0
) -> Dict:
    """Full position management pipeline: recurrence -> exponential fit -> allocate.

    Parameters
    ----------
    u_n : Max consecutive decline steps
    M_u05 : Median gain
    M_d01 : 10th percentile decline
    a_fee : Transaction fee rate
    PRO : Initial capital

    Returns
    -------
    dict with positions, a, s, r2, y, pnl
    """
    positions = compute_positions(u_n, M_u05, M_d01)
    a, s, r2 = fit_exponential(positions)
    y = compute_allocations(s, PRO)
    pnl = validate_breakeven(y, M_u05, M_d01, u_n, a_fee)
    return {"positions": positions, "a": a, "s": s, "r2": r2, "y": y, "pnl": pnl}
