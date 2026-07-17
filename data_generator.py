"""
data_generator.py
------------------
Builds a synthetic (but realistically calibrated) universe of Nifty-100-style
large-cap stocks and simulates daily returns via a two-factor model
(market factor + sector factor + idiosyncratic noise).

IMPORTANT / HONEST DISCLOSURE
------------------------------
This sandbox has no live internet access to NSE/BSE/Yahoo Finance, so the
price history used here is SYNTHETIC, not real historical market data.
Tickers and sector classifications are real (public knowledge, not
copyrighted), but the return series are statistically simulated using
sector-level return/volatility assumptions that are broadly in line with
long-run Indian equity market behaviour.

SWAP-IN POINT FOR REAL DATA
----------------------------
To plug in real data later (e.g. via `yfinance`, NSE bhavcopy files, or an
internal data warehouse table), replace `generate_price_history()` with a
loader that returns a DataFrame of the same shape:
    index   = trading dates
    columns = tickers
    values  = daily simple returns
Every downstream module (optimizer, simulator, forecaster, decision_engine)
only depends on that shape, not on how the data was produced.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Universe definition: 29 real Nifty 100 large-caps across 8 sectors
# ---------------------------------------------------------------------------
SECTOR_MAP = {
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "WIPRO": "IT", "TECHM": "IT",
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "KOTAKBANK": "Banking",
    "SBIN": "Banking", "AXISBANK": "Banking",
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "MARUTI": "Auto", "TATAMOTORS": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto",
    "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma", "DIVISLAB": "Pharma",
    "RELIANCE": "Energy", "NTPC": "Energy", "POWERGRID": "Energy",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "BHARTIARTL": "Telecom",
}

# Illustrative long-run annualised return / volatility assumptions by sector.
# These are planning assumptions for the demo, not a market forecast.
SECTOR_ASSUMPTIONS = {
    "IT":       {"return": 0.14, "vol": 0.22},
    "Banking":  {"return": 0.15, "vol": 0.25},
    "FMCG":     {"return": 0.11, "vol": 0.15},
    "Auto":     {"return": 0.13, "vol": 0.28},
    "Pharma":   {"return": 0.12, "vol": 0.24},
    "Energy":   {"return": 0.12, "vol": 0.26},
    "Metals":   {"return": 0.14, "vol": 0.35},
    "Telecom":  {"return": 0.10, "vol": 0.30},
}

TRADING_DAYS_PER_YEAR = 252


def generate_price_history(days: int = 756, seed: int = 42) -> pd.DataFrame:
    """
    Simulate `days` of daily simple returns for every ticker in SECTOR_MAP
    using a market-factor + sector-factor + idiosyncratic-noise model, then
    rescale each series so its realised annualised mean/vol matches the
    sector assumption table above (correlation structure is preserved from
    the shared factors).

    Returns
    -------
    pd.DataFrame  (index = trading day int, columns = tickers, values = daily returns)
    """
    rng = np.random.default_rng(seed)
    tickers = list(SECTOR_MAP.keys())
    n = len(tickers)
    sectors = sorted(set(SECTOR_MAP.values()))

    # Market-wide factor: ~9% annual return, ~17% annual vol (broad index proxy)
    market_factor = rng.normal(0.09 / TRADING_DAYS_PER_YEAR,
                                0.17 / np.sqrt(TRADING_DAYS_PER_YEAR), days)

    # Sector factors: correlated shocks shared by all stocks in a sector
    sector_factors = {
        s: rng.normal(0.0, SECTOR_ASSUMPTIONS[s]["vol"] / np.sqrt(TRADING_DAYS_PER_YEAR) * 0.55, days)
        for s in sectors
    }

    beta_market = rng.uniform(0.75, 1.25, n)
    beta_sector = rng.uniform(0.65, 1.20, n)

    raw = np.zeros((days, n))
    for i, t in enumerate(tickers):
        s = SECTOR_MAP[t]
        idio = rng.normal(0.0, SECTOR_ASSUMPTIONS[s]["vol"] / np.sqrt(TRADING_DAYS_PER_YEAR) * 0.6, days)
        raw[:, i] = beta_market[i] * market_factor + beta_sector[i] * sector_factors[s] + idio

    returns = np.zeros((days, n))
    for i, t in enumerate(tickers):
        s = SECTOR_MAP[t]
        target_daily_ret = SECTOR_ASSUMPTIONS[s]["return"] / TRADING_DAYS_PER_YEAR
        target_daily_vol = SECTOR_ASSUMPTIONS[s]["vol"] / np.sqrt(TRADING_DAYS_PER_YEAR)
        col = raw[:, i]
        col_std = col.std(ddof=0)
        if col_std == 0:
            col_std = 1e-8
        # z-score then rescale to the sector target, preserving cross-sectional
        # correlation inherited from the shared market/sector factors
        rescaled = (col - col.mean()) / col_std * target_daily_vol + target_daily_ret
        returns[:, i] = rescaled

    df = pd.DataFrame(returns, columns=tickers)
    df.index.name = "trading_day"
    return df


def summary_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised return / volatility / sector lookup per ticker, for reporting."""
    ann_ret = returns.mean() * TRADING_DAYS_PER_YEAR
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sector = pd.Series(SECTOR_MAP)
    out = pd.DataFrame({
        "sector": sector,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
    })
    out["sharpe_approx"] = out["ann_return"] / out["ann_vol"]
    return out.sort_values(["sector", "ann_return"], ascending=[True, False])


if __name__ == "__main__":
    rets = generate_price_history()
    print(summary_stats(rets).round(3))
