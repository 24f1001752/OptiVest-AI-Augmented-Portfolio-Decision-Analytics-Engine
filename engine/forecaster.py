"""
forecaster.py
-------------
Predictive layer that feeds the optimizer with forward-looking (rather than
purely historical) return/risk estimates. Two techniques, both standard in
quant risk management and easy to defend in an interview:

1. EWMA (RiskMetrics-style) volatility forecast - recent volatility is
   weighted more heavily than distant history, so the covariance matrix
   reacts to regime changes instead of lagging them.

2. Momentum-tilted expected return - trailing 60-day risk-adjusted momentum
   nudges the long-run sector expected return up/down per stock, on the
   (well-documented) empirical observation that momentum has short-horizon
   predictive power. The tilt is intentionally small (shrunk toward the
   long-run prior) to avoid overfitting noise into the optimizer.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def ewma_covariance(returns: pd.DataFrame, halflife: int = 60) -> pd.DataFrame:
    """Exponentially-weighted covariance matrix, annualised."""
    lam = np.exp(np.log(0.5) / halflife)
    weights = np.array([(1 - lam) * lam ** i for i in range(len(returns))][::-1])
    weights /= weights.sum()

    demeaned = returns - returns.mean()
    weighted = demeaned.mul(np.sqrt(weights), axis=0)
    cov_daily = weighted.T @ weighted
    return cov_daily * TRADING_DAYS_PER_YEAR


def momentum_tilt(returns: pd.DataFrame, lookback: int = 60, shrinkage: float = 0.85) -> pd.Series:
    """
    Blend each stock's long-run historical mean return with a small tilt
    derived from trailing `lookback`-day momentum. `shrinkage` close to 1
    means we mostly trust the long-run prior (recommended: 0.7-0.9).
    """
    long_run = returns.mean() * TRADING_DAYS_PER_YEAR
    recent = returns.tail(lookback).mean() * TRADING_DAYS_PER_YEAR
    tilted = shrinkage * long_run + (1 - shrinkage) * recent
    return tilted


def forecast_inputs(returns: pd.DataFrame, halflife: int = 60,
                     momentum_lookback: int = 60, shrinkage: float = 0.85):
    """Convenience wrapper returning (expected_return, covariance) for the optimizer."""
    ann_ret = momentum_tilt(returns, lookback=momentum_lookback, shrinkage=shrinkage)
    ann_cov = ewma_covariance(returns, halflife=halflife)
    return ann_ret, ann_cov
