"""
streamlit_app.py
-----------------
Interactive front-end for the OptiVest decision analytics engine.
Lets a "consultant" adjust the client's inputs live and see the
recommendation, efficient frontier, and Monte Carlo projection update
in real time -- the kind of AI/analytics-powered tool ZS's JD references
("leverage AI-powered tools and platforms to enhance analytics workflows").

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from data_generator import generate_price_history, SECTOR_MAP
from engine.forecaster import forecast_inputs
from engine.optimizer import efficient_frontier, OptimizationConstraints
from engine.decision_engine import (
    ClientCase, RISK_PROFILES, recommend_portfolio, build_rebalancing_table,
    concentration_flags, sector_exposure,
)
from engine.simulator import monte_carlo_projection, risk_metrics, run_all_scenarios
from engine.insight_generator import TemplateNarrativeEngine, build_payload
from main import make_current_portfolio

st.set_page_config(page_title="OptiVest — Decision Analytics", layout="wide")

st.title("OptiVest — AI-Augmented Portfolio Decision Analytics")
st.caption("Demo consulting engagement: Nifty-100-style universe (synthetic data) · "
           "constrained optimization · Monte Carlo simulation · GenAI-drafted client memo")

with st.sidebar:
    st.header("Client Inputs")
    client_name = st.text_input("Client name", "Client A")
    portfolio_value = st.number_input("Portfolio value (INR)", 100_000, 100_000_000, 5_000_000, step=100_000)
    risk_profile = st.selectbox("Risk profile", list(RISK_PROFILES.keys()), index=1)
    st.caption(RISK_PROFILES[risk_profile]["description"])
    goal_multiple = st.slider("Goal (x current portfolio value)", 1.0, 3.0, 1.5, 0.1)
    horizon = st.slider("Horizon (years)", 1, 10, 5)
    max_single = st.slider("Max single-stock weight cap", 0.05, 0.30, 0.15, 0.01)
    max_sector = st.slider("Max sector weight cap", 0.15, 0.50, 0.30, 0.05)
    run_btn = st.button("Run analysis", type="primary")


@st.cache_data(show_spinner=False)
def load_universe():
    returns = generate_price_history(days=756)
    tickers = list(returns.columns)
    ann_ret, ann_cov = forecast_inputs(returns)
    return tickers, ann_ret, ann_cov


if run_btn or "ran_once" not in st.session_state:
    st.session_state["ran_once"] = True
    tickers, ann_ret, ann_cov = load_universe()

    constraints = OptimizationConstraints(max_single_weight=max_single, max_sector_weight=max_sector)
    frontier = efficient_frontier(tickers, ann_ret, ann_cov, SECTOR_MAP, constraints, n_points=25)

    current_weights = make_current_portfolio(tickers)
    client = ClientCase(client_name, portfolio_value, current_weights, risk_profile,
                         goal_value_inr=portfolio_value * goal_multiple, horizon_years=horizon)

    rec_weights, rec_return, rec_vol = recommend_portfolio(frontier, tickers, risk_profile)
    cur_return = float(current_weights.values @ ann_ret.values)
    cur_vol = float(np.sqrt(current_weights.values @ ann_cov.values @ current_weights.values))

    trades = build_rebalancing_table(current_weights, rec_weights, portfolio_value, SECTOR_MAP)
    flags = concentration_flags(current_weights, SECTOR_MAP)

    mc = monte_carlo_projection(rec_weights.values, ann_ret.values, ann_cov.values,
                                 portfolio_value, horizon_years=horizon, n_sims=3000)
    mc_1y = monte_carlo_projection(rec_weights.values, ann_ret.values, ann_cov.values,
                                    portfolio_value, horizon_years=1, n_sims=3000, seed=11)
    metrics = risk_metrics(mc["final_values"], portfolio_value, goal_value=client.goal_value_inr,
                            one_year_returns=mc_1y["final_values"] / portfolio_value - 1)

    stress_current = run_all_scenarios(current_weights, SECTOR_MAP)
    stress_recommended = run_all_scenarios(rec_weights, SECTOR_MAP)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current expected return", f"{cur_return:.1%}")
    col2.metric("Recommended expected return", f"{rec_return:.1%}", f"{(rec_return-cur_return)*100:+.1f} pp")
    col3.metric("Recommended volatility", f"{rec_vol:.1%}")
    col4.metric(f"Prob. reach {client.goal_value_inr/1e5:.0f}L goal", f"{metrics.get('prob_reach_goal', 0):.0%}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Efficient Frontier", "Allocation", "Monte Carlo", "Stress Test", "Client Memo"]
    )

    with tab1:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(frontier["volatility"] * 100, frontier["return"] * 100, "-", color="#1f5fbf", label="Efficient frontier")
        ax.scatter([cur_vol * 100], [cur_return * 100], color="#d94f2b", s=100, label="Current", zorder=5)
        ax.scatter([rec_vol * 100], [rec_return * 100], color="#1f9d55", s=100, marker="D", label="Recommended", zorder=5)
        ax.set_xlabel("Volatility (%)"); ax.set_ylabel("Expected return (%)"); ax.legend(); ax.grid(alpha=0.3)
        st.pyplot(fig)

    with tab2:
        sec_cur = current_weights.groupby(pd.Series(SECTOR_MAP)).sum()
        sec_rec = rec_weights.groupby(pd.Series(SECTOR_MAP)).sum()
        alloc_df = pd.DataFrame({"Current": sec_cur, "Recommended": sec_rec}).fillna(0) * 100
        st.bar_chart(alloc_df)
        st.dataframe(trades, use_container_width=True, height=350)
        st.download_button("Download rebalancing table (CSV)", trades.to_csv(index=False), "rebalancing_recommendation.csv")

    with tab3:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        s = mc["paths_summary"]
        ax2.fill_between(s["month"] / 12, s["p5"], s["p95"], alpha=0.15, color="#1f5fbf", label="5th-95th pct")
        ax2.fill_between(s["month"] / 12, s["p25"], s["p75"], alpha=0.3, color="#1f5fbf", label="25th-75th pct")
        ax2.plot(s["month"] / 12, s["p50"], color="#1f5fbf", lw=2, label="Median")
        ax2.axhline(portfolio_value, color="gray", ls="--", label="Initial")
        ax2.axhline(client.goal_value_inr, color="#d94f2b", ls="--", label="Goal")
        ax2.set_xlabel("Years"); ax2.set_ylabel("Portfolio value (INR)"); ax2.legend(); ax2.grid(alpha=0.3)
        st.pyplot(fig2)
        st.write(f"1-year 95% VaR: **{metrics.get('one_year_VaR_95', 0):.1%}** · "
                 f"1-year 95% CVaR: **{metrics.get('one_year_CVaR_95', 0):.1%}** · "
                 f"Probability of capital loss (1yr): **{metrics['prob_capital_loss']:.0%}**")

    with tab4:
        stress_df = pd.DataFrame({"Current": stress_current, "Recommended": stress_recommended}) * 100
        st.dataframe(stress_df.style.format("{:.1f}%"), use_container_width=True)
        st.bar_chart(stress_df)

    with tab5:
        payload = build_payload(client, trades, flags, cur_return, cur_vol, rec_return, rec_vol,
                                 metrics, stress_current, stress_recommended, RISK_PROFILES)
        memo = TemplateNarrativeEngine().generate(payload)
        st.text_area("Client-ready recommendation memo (offline template engine)", memo, height=420)
        st.info("Swap in a live LLM call via `engine.insight_generator.generate_with_llm()` "
                "to have this drafted by Claude instead of the offline template — "
                "see `prompts/recommendation_prompt.md`.")
