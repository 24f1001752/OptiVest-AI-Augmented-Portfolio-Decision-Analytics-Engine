"""
main.py
-------
End-to-end demo: runs a full "client engagement" through the OptiVest
decision analytics pipeline and writes every deliverable to outputs/.

Pipeline stages
----------------
1. Data        -> synthetic Nifty-100-style return history (data_generator)
2. Forecast    -> EWMA covariance + momentum-tilted expected returns (forecaster)
3. Optimize    -> constrained efficient frontier (optimizer)
4. Decide      -> map client risk profile -> recommended portfolio + trade list (decision_engine)
5. Simulate    -> Monte Carlo projection + scenario stress tests (simulator)
6. Communicate -> client-ready narrative memo (insight_generator)
7. Visualize   -> efficient frontier / allocation / Monte Carlo fan charts (matplotlib)

Run:  python3 main.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data_generator import generate_price_history, SECTOR_MAP, summary_stats
from engine.forecaster import forecast_inputs
from engine.optimizer import efficient_frontier, OptimizationConstraints, max_sharpe_portfolio
from engine.decision_engine import (
    ClientCase, RISK_PROFILES, recommend_portfolio, build_rebalancing_table,
    concentration_flags, sector_exposure,
)
from engine.simulator import monte_carlo_projection, risk_metrics, run_all_scenarios
from engine.insight_generator import TemplateNarrativeEngine, build_payload

OUT = "outputs"


def make_current_portfolio(tickers):
    """
    A deliberately concentrated 'legacy' allocation representing a client who
    inherited a stock-picker's portfolio: heavy in 3 IT names, light
    everywhere else. This gives the rebalancing recommendation a real
    diagnostic story to tell (see recommendation_memo.md).
    """
    weights = pd.Series(0.0, index=tickers)
    weights[["TCS", "INFY", "HCLTECH"]] = [0.22, 0.15, 0.10]
    remaining_tickers = [t for t in tickers if t not in ["TCS", "INFY", "HCLTECH"]]
    remaining_weight = 1.0 - weights.sum()
    weights[remaining_tickers] = remaining_weight / len(remaining_tickers)
    return weights


def plot_efficient_frontier(frontier, current_ret, current_vol, rec_ret, rec_vol, path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(frontier["volatility"] * 100, frontier["return"] * 100, "-", color="#1f5fbf", lw=2, label="Efficient frontier")
    ax.scatter([current_vol * 100], [current_ret * 100], color="#d94f2b", s=110, zorder=5, label="Current portfolio")
    ax.scatter([rec_vol * 100], [rec_ret * 100], color="#1f9d55", s=110, zorder=5, marker="D", label="Recommended portfolio")
    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("Annualised Expected Return (%)")
    ax.set_title("Constrained Efficient Frontier — Current vs. Recommended Portfolio")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_allocation_comparison(current_w, rec_w, sector_map, path):
    cur_sec = current_w.groupby(pd.Series(sector_map)).sum().sort_index()
    rec_sec = rec_w.groupby(pd.Series(sector_map)).sum().sort_index()
    sectors = sorted(set(cur_sec.index) | set(rec_sec.index))
    cur_vals = [cur_sec.get(s, 0) * 100 for s in sectors]
    rec_vals = [rec_sec.get(s, 0) * 100 for s in sectors]

    x = np.arange(len(sectors))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width / 2, cur_vals, width, label="Current", color="#d94f2b")
    ax.bar(x + width / 2, rec_vals, width, label="Recommended", color="#1f9d55")
    ax.set_xticks(x)
    ax.set_xticklabels(sectors, rotation=30, ha="right")
    ax.set_ylabel("Portfolio Weight (%)")
    ax.set_title("Sector Allocation — Current vs. Recommended")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_monte_carlo(summary, initial_value, goal_value, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.fill_between(summary["month"] / 12, summary["p5"], summary["p95"], color="#1f5fbf", alpha=0.15, label="5th-95th percentile")
    ax.fill_between(summary["month"] / 12, summary["p25"], summary["p75"], color="#1f5fbf", alpha=0.3, label="25th-75th percentile")
    ax.plot(summary["month"] / 12, summary["p50"], color="#1f5fbf", lw=2, label="Median")
    ax.axhline(initial_value, color="gray", ls="--", lw=1, label="Initial investment")
    if goal_value:
        ax.axhline(goal_value, color="#d94f2b", ls="--", lw=1, label="Client goal")
    ax.set_xlabel("Years")
    ax.set_ylabel("Portfolio Value (INR)")
    ax.set_title("5-Year Monte Carlo Projection — Recommended Portfolio (5,000 simulations)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e5:,.0f}L"))
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    print("== OptiVest Decision Analytics Pipeline ==")

    # 1. Data
    print("[1/7] Generating synthetic Nifty-100-style return history...")
    returns = generate_price_history(days=756)
    tickers = list(returns.columns)
    stats = summary_stats(returns)
    stats.round(4).to_csv(f"{OUT}/universe_summary_stats.csv")

    # 2. Forecast
    print("[2/7] Building EWMA covariance + momentum-tilted expected returns...")
    ann_ret, ann_cov = forecast_inputs(returns)

    # 3. Optimize
    print("[3/7] Solving constrained efficient frontier...")
    constraints = OptimizationConstraints(max_single_weight=0.15, max_sector_weight=0.30)
    frontier = efficient_frontier(tickers, ann_ret, ann_cov, SECTOR_MAP, constraints, n_points=25)
    max_sharpe_row, _ = max_sharpe_portfolio(frontier)

    # 4. Decide — set up a demo client case
    print("[4/7] Running decision engine for demo client case...")
    current_weights = make_current_portfolio(tickers)
    client = ClientCase(
        name="Client A (Illustrative)",
        portfolio_value_inr=5_000_000,
        current_weights=current_weights,
        risk_profile="Moderate",
        goal_value_inr=7_500_000,
        horizon_years=5,
    )
    rec_weights, rec_return, rec_vol = recommend_portfolio(frontier, tickers, client.risk_profile)
    cur_return = float(current_weights.values @ ann_ret.values)
    cur_vol = float(np.sqrt(current_weights.values @ ann_cov.values @ current_weights.values))

    trades = build_rebalancing_table(current_weights, rec_weights, client.portfolio_value_inr, SECTOR_MAP)
    trades.to_csv(f"{OUT}/rebalancing_recommendation.csv", index=False)
    flags = concentration_flags(current_weights, SECTOR_MAP)

    # 5. Simulate
    print("[5/7] Running Monte Carlo projection + scenario stress tests...")
    mc = monte_carlo_projection(rec_weights.values, ann_ret.values, ann_cov.values,
                                 initial_value=client.portfolio_value_inr,
                                 horizon_years=client.horizon_years, n_sims=5000)
    # one-year returns for VaR: use 1-year checkpoint from the same simulation (approx via direct 1y draw)
    mc_1y = monte_carlo_projection(rec_weights.values, ann_ret.values, ann_cov.values,
                                    initial_value=client.portfolio_value_inr,
                                    horizon_years=1.0, n_sims=5000, seed=11)
    one_year_returns = mc_1y["final_values"] / client.portfolio_value_inr - 1.0
    metrics = risk_metrics(mc["final_values"], client.portfolio_value_inr,
                            goal_value=client.goal_value_inr, one_year_returns=one_year_returns)

    stress_current = run_all_scenarios(current_weights, SECTOR_MAP)
    stress_recommended = run_all_scenarios(rec_weights, SECTOR_MAP)
    stress_df = pd.DataFrame({"current_portfolio_impact": stress_current,
                               "recommended_portfolio_impact": stress_recommended})
    stress_df.to_csv(f"{OUT}/stress_test_results.csv")

    # 6. Communicate
    print("[6/7] Generating client-ready narrative memo...")
    payload = build_payload(client, trades, flags, cur_return, cur_vol, rec_return, rec_vol,
                             metrics, stress_current, stress_recommended, RISK_PROFILES)
    memo = TemplateNarrativeEngine().generate(payload)
    with open(f"{OUT}/recommendation_memo.md", "w") as f:
        f.write(f"# Investment Recommendation Memo — {client.name}\n\n")
        f.write(memo)
        f.write("\n\n---\n\n## Full Rebalancing Table\n\n")
        f.write(trades.to_markdown(index=False))
        f.write("\n\n## Stress Test Detail\n\n")
        f.write(stress_df.map(lambda x: f"{x*100:.1f}%").to_markdown())

    # 7. Visualize
    print("[7/7] Rendering charts...")
    plot_efficient_frontier(frontier, cur_return, cur_vol, rec_return, rec_vol, f"{OUT}/efficient_frontier.png")
    plot_allocation_comparison(current_weights, rec_weights, SECTOR_MAP, f"{OUT}/sector_allocation_comparison.png")
    plot_monte_carlo(mc["paths_summary"], client.portfolio_value_inr, client.goal_value_inr, f"{OUT}/monte_carlo_projection.png")

    print("\n--- SUMMARY ---")
    print(f"Current portfolio:     return={cur_return:.2%}  vol={cur_vol:.2%}")
    print(f"Recommended portfolio: return={rec_return:.2%}  vol={rec_vol:.2%}")
    print(f"Max-Sharpe portfolio on frontier: return={max_sharpe_row['return']:.2%}  vol={max_sharpe_row['volatility']:.2%}")
    print(f"5yr median projected value: INR {metrics['median_terminal_value']:,.0f}")
    print(f"Probability of reaching goal (INR {client.goal_value_inr:,.0f}): {metrics.get('prob_reach_goal', 0):.1%}")
    print(f"\nAll outputs written to {OUT}/")


if __name__ == "__main__":
    main()
