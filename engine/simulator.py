"""
simulator.py
------------
Two decision-support tools built on top of the same covariance structure:

1. Monte Carlo forward simulation of portfolio value (multivariate normal
   draws using the annualised mean/covariance), used to answer "what's the
   range of outcomes and how likely am I to hit my goal?"

2. Scenario / stress testing: apply named shocks (crash, sector correction,
   rate hike, inflation spike) to both the CURRENT and RECOMMENDED portfolios
   and compare resilience. This is the kind of "simulation model to support
   strategic decision-making" a Decision Analytics Associate is expected to
   build.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def monte_carlo_projection(weights: np.ndarray, ann_ret: np.ndarray, ann_cov: np.ndarray,
                            initial_value: float, horizon_years: float = 5.0,
                            n_sims: int = 5000, seed: int = 7):
    """
    Simulate `n_sims` paths of portfolio value over `horizon_years` using
    correlated multivariate-normal daily returns for the underlying assets,
    aggregated by the portfolio weights.

    Returns a dict with:
      - paths_summary: DataFrame of percentile bands per trading day
      - final_values: np.ndarray of terminal portfolio values (one per sim)
    """
    rng = np.random.default_rng(seed)
    n_days = int(horizon_years * TRADING_DAYS_PER_YEAR)
    n_assets = len(weights)

    daily_mean = ann_ret / TRADING_DAYS_PER_YEAR
    daily_cov = ann_cov / TRADING_DAYS_PER_YEAR

    # Portfolio-level daily mean/vol (exact, since portfolio return is a linear
    # combination of asset returns) -- far cheaper than simulating all assets.
    port_daily_mean = float(weights @ daily_mean)
    port_daily_var = float(weights @ daily_cov @ weights)
    port_daily_vol = np.sqrt(port_daily_var)

    daily_returns = rng.normal(port_daily_mean, port_daily_vol, size=(n_sims, n_days))
    growth = np.cumprod(1.0 + daily_returns, axis=1)
    values = initial_value * growth

    # percentile bands at a monthly cadence for a readable fan chart
    step = TRADING_DAYS_PER_YEAR // 12
    checkpoints = np.arange(0, n_days, step)
    pct_bands = np.percentile(values[:, checkpoints], [5, 25, 50, 75, 95], axis=0)

    summary = pd.DataFrame({
        "month": checkpoints / step,
        "p5": pct_bands[0], "p25": pct_bands[1], "p50": pct_bands[2],
        "p75": pct_bands[3], "p95": pct_bands[4],
    })

    final_values = values[:, -1]
    return {"paths_summary": summary, "final_values": final_values,
            "port_daily_mean": port_daily_mean, "port_daily_vol": port_daily_vol}


def risk_metrics(final_values: np.ndarray, initial_value: float, goal_value: float = None,
                  one_year_returns: np.ndarray = None):
    """VaR / CVaR (95%) and probability-of-goal metrics for a stakeholder memo."""
    out = {}
    if one_year_returns is not None:
        var_95 = np.percentile(one_year_returns, 5)
        cvar_95 = one_year_returns[one_year_returns <= var_95].mean()
        out["one_year_VaR_95"] = float(var_95)
        out["one_year_CVaR_95"] = float(cvar_95)

    out["median_terminal_value"] = float(np.median(final_values))
    out["p5_terminal_value"] = float(np.percentile(final_values, 5))
    out["p95_terminal_value"] = float(np.percentile(final_values, 95))
    out["prob_capital_loss"] = float((final_values < initial_value).mean())
    if goal_value is not None:
        out["prob_reach_goal"] = float((final_values >= goal_value).mean())
    return out


# ---------------------------------------------------------------------------
# Scenario stress testing
# ---------------------------------------------------------------------------
SCENARIOS = {
    "Broad Market Crash (-35%)": {"__all__": -0.35},
    "IT Sector Correction": {"IT": -0.25, "__default__": -0.05},
    "Rate Hike Shock": {"Banking": -0.15, "Auto": -0.10, "__default__": -0.05},
    "Inflation Spike": {"FMCG": -0.08, "Energy": 0.05, "__default__": -0.05},
}


def apply_scenario(weights: pd.Series, sector_map: dict, scenario: dict) -> float:
    """Return the instantaneous portfolio impact (%) of a named shock scenario."""
    impact = 0.0
    for ticker, w in weights.items():
        if w <= 0:
            continue
        if "__all__" in scenario:
            shock = scenario["__all__"]
        else:
            sector = sector_map[ticker]
            shock = scenario.get(sector, scenario.get("__default__", 0.0))
        impact += w * shock
    return impact


def run_all_scenarios(weights: pd.Series, sector_map: dict) -> pd.Series:
    return pd.Series({name: apply_scenario(weights, sector_map, shock)
                       for name, shock in SCENARIOS.items()})
