"""
decision_engine.py
-------------------
This is the "decision" in decision analytics: it turns quantitative model
output (efficient frontier, current holdings) into a specific, actionable
recommendation for a named client scenario -- exactly the translation step
the ZS JD calls out ("apply decision analytics techniques to solve business
challenges and support strategic decision-making").

Workflow:
  1. Map a qualitative risk profile (Conservative / Moderate / Aggressive)
     to a target portfolio volatility.
  2. Pick the frontier portfolio closest to (but not exceeding) that target.
  3. Diff it against the client's current holdings to produce a trade list:
     ticker, current weight, recommended weight, action, INR amount.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from engine.optimizer import portfolio_for_target_volatility

RISK_PROFILES = {
    "Conservative": {"target_vol": 0.13, "description": "Capital preservation with modest growth"},
    "Moderate": {"target_vol": 0.19, "description": "Balanced growth with managed drawdown risk"},
    "Aggressive": {"target_vol": 0.26, "description": "Maximum long-run growth, higher tolerance for drawdowns"},
}


@dataclass
class ClientCase:
    name: str
    portfolio_value_inr: float
    current_weights: pd.Series      # index=ticker, values sum to 1.0
    risk_profile: str               # one of RISK_PROFILES keys
    goal_value_inr: float = None
    horizon_years: float = 5.0


def recommend_portfolio(frontier: pd.DataFrame, tickers, risk_profile: str):
    target_vol = RISK_PROFILES[risk_profile]["target_vol"]
    row = portfolio_for_target_volatility(frontier, target_vol)
    weights = pd.Series(row["weights"], index=tickers)
    return weights, row["return"], row["volatility"]


def build_rebalancing_table(current_weights: pd.Series, recommended_weights: pd.Series,
                             portfolio_value_inr: float, sector_map: dict,
                             min_trade_threshold: float = 0.005) -> pd.DataFrame:
    """
    Diff current vs recommended weights into a trade list. Trades below
    `min_trade_threshold` (0.5% of portfolio by default) are marked HOLD to
    avoid recommending noise-level rebalancing that would rack up needless
    transaction costs -- a realistic operational constraint.
    """
    all_tickers = sorted(set(current_weights.index) | set(recommended_weights.index))
    rows = []
    for t in all_tickers:
        cur = float(current_weights.get(t, 0.0))
        rec = float(recommended_weights.get(t, 0.0))
        delta = rec - cur
        if abs(delta) < min_trade_threshold:
            action = "HOLD"
        elif delta > 0:
            action = "BUY"
        else:
            action = "SELL"
        rows.append({
            "ticker": t,
            "sector": sector_map.get(t, "n/a"),
            "current_weight": cur,
            "recommended_weight": rec,
            "delta_weight": delta,
            "action": action,
            "trade_amount_inr": round(delta * portfolio_value_inr, 0),
        })
    df = pd.DataFrame(rows).sort_values("delta_weight", key=lambda s: s.abs(), ascending=False)
    return df.reset_index(drop=True)


def sector_exposure(weights: pd.Series, sector_map: dict) -> pd.Series:
    s = pd.Series({t: sector_map.get(t) for t in weights.index})
    return weights.groupby(s).sum().sort_values(ascending=False)


def concentration_flags(weights: pd.Series, sector_map: dict,
                         single_name_threshold: float = 0.15,
                         sector_threshold: float = 0.30) -> list:
    """Plain-language diagnostic flags used in the client memo."""
    flags = []
    top_name = weights.idxmax()
    if weights[top_name] > single_name_threshold:
        flags.append(f"Single-stock concentration: {top_name} is {weights[top_name]*100:.1f}% "
                      f"of the portfolio (policy guideline: {single_name_threshold*100:.0f}% max).")
    sec = sector_exposure(weights, sector_map)
    top_sector = sec.idxmax()
    if sec[top_sector] > sector_threshold:
        flags.append(f"Sector concentration: {top_sector} is {sec[top_sector]*100:.1f}% "
                      f"of the portfolio (policy guideline: {sector_threshold*100:.0f}% max).")
    if not flags:
        flags.append("No material concentration breaches detected against policy guidelines.")
    return flags
