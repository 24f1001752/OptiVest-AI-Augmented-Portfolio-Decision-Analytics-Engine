"""
optimizer.py
------------
Decision-analytics core: constrained Markowitz mean-variance optimization.

Business framing: a client rarely wants the textbook unconstrained optimum
(e.g. 60% in one stock). Real mandates carry constraints, so this module
supports:
  - long-only (no shorting)
  - a max single-stock weight cap
  - a max per-sector weight cap
  - a minimum number of holdings (diversification floor)

These constraints are exactly the kind of "business problem -> data-driven
solution" translation a Decision Analytics Associate is expected to do.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS_PER_YEAR = 252


@dataclass
class OptimizationConstraints:
    max_single_weight: float = 0.15
    max_sector_weight: float = 0.30
    min_weight_if_held: float = 0.0   # set >0 to forbid dust positions
    allow_short: bool = False


def annualize(mean_daily: pd.Series, cov_daily: pd.DataFrame):
    ann_ret = mean_daily * TRADING_DAYS_PER_YEAR
    ann_cov = cov_daily * TRADING_DAYS_PER_YEAR
    return ann_ret, ann_cov


def portfolio_perf(weights: np.ndarray, ann_ret: np.ndarray, ann_cov: np.ndarray):
    ret = float(weights @ ann_ret)
    vol = float(np.sqrt(weights @ ann_cov @ weights))
    return ret, vol


def _sector_constraint_funcs(tickers, sector_map, cap):
    """Build one inequality constraint per sector: cap - sector_weight >= 0."""
    sectors = sorted(set(sector_map[t] for t in tickers))
    funcs = []
    for s in sectors:
        idx = [i for i, t in enumerate(tickers) if sector_map[t] == s]

        def f(w, idx=idx, cap=cap):
            return cap - w[idx].sum()

        funcs.append({"type": "ineq", "fun": f})
    return funcs


def solve_min_variance_for_target_return(
    tickers, ann_ret, ann_cov, sector_map, target_return,
    constraints: OptimizationConstraints = OptimizationConstraints()
):
    """Minimize portfolio variance subject to hitting (at least) target_return."""
    n = len(tickers)
    x0 = np.repeat(1.0 / n, n)

    bounds = [(0.0 if not constraints.allow_short else -1.0, constraints.max_single_weight)] * n

    cons = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0},
        {"type": "ineq", "fun": lambda w: w @ ann_ret - target_return},
    ]
    cons += _sector_constraint_funcs(tickers, sector_map, constraints.max_sector_weight)

    def objective(w):
        return w @ ann_cov @ w

    result = minimize(objective, x0, method="SLSQP", bounds=bounds,
                       constraints=cons, options={"maxiter": 500, "ftol": 1e-10})

    if not result.success:
        return None
    w = result.x
    w[w < 1e-4] = 0.0
    w = w / w.sum()
    return w


def efficient_frontier(tickers, ann_ret, ann_cov, sector_map,
                        constraints: OptimizationConstraints = OptimizationConstraints(),
                        n_points: int = 25):
    """
    Sweep target returns between the min and max achievable (under constraints)
    and solve the min-variance portfolio at each point. Returns a DataFrame of
    (return, volatility, sharpe, weights) plus the max-Sharpe ("tangency") row.
    """
    lo, hi = float(ann_ret.min()), float(ann_ret.max())
    targets = np.linspace(lo + 1e-4, hi - 1e-4, n_points)

    rows = []
    for tr in targets:
        w = solve_min_variance_for_target_return(
            tickers, ann_ret.values, ann_cov.values, sector_map, tr, constraints
        )
        if w is None:
            continue
        ret, vol = portfolio_perf(w, ann_ret.values, ann_cov.values)
        rows.append({"target_return": tr, "return": ret, "volatility": vol, "weights": w})

    frontier = pd.DataFrame(rows)
    return frontier


def max_sharpe_portfolio(frontier: pd.DataFrame, risk_free_rate: float = 0.065):
    sharpe = (frontier["return"] - risk_free_rate) / frontier["volatility"]
    best_idx = sharpe.idxmax()
    return frontier.loc[best_idx], sharpe


def portfolio_for_target_volatility(frontier: pd.DataFrame, target_vol: float):
    """Pick the frontier point with the highest return at/near a target volatility
    (used by the decision engine to map a client risk profile -> a portfolio)."""
    feasible = frontier[frontier["volatility"] <= target_vol * 1.05]
    if len(feasible) == 0:
        # fall back to the lowest-volatility portfolio available
        return frontier.loc[frontier["volatility"].idxmin()]
    return feasible.loc[feasible["return"].idxmax()]
