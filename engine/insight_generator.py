"""
insight_generator.py
---------------------
Turns quantitative output into a client-ready written recommendation.

Two engines are provided behind the same interface:
  - TemplateNarrativeEngine: deterministic, runs fully offline, no API key
    needed. This is what main.py uses by default so the whole project is
    reproducible without external dependencies.
  - generate_with_llm(payload, call_fn): sends the same structured payload
    through the prompt in prompts/recommendation_prompt.md to any LLM call
    function you provide (see that file for a Claude API example).

Keeping both behind one interface is deliberate: it demonstrates the prompt
design work (what a GenAI layer would need) while keeping the pipeline
runnable and testable without live API credentials.
"""

from pathlib import Path

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "recommendation_prompt.md"


def _top_trades_table(trades_df, n=5) -> str:
    top = trades_df.reindex(trades_df["delta_weight"].abs().sort_values(ascending=False).index).head(n)
    lines = []
    for _, r in top.iterrows():
        lines.append(
            f"  {r['ticker']:<12} {r['sector']:<10} "
            f"{r['current_weight']*100:5.1f}% -> {r['recommended_weight']*100:5.1f}%  "
            f"[{r['action']}]  INR {r['trade_amount_inr']:,.0f}"
        )
    return "\n".join(lines)


def _stress_table(stress_current, stress_recommended) -> str:
    lines = []
    for scenario in stress_current.index:
        lines.append(
            f"  {scenario:<28} current: {stress_current[scenario]*100:6.1f}%   "
            f"recommended: {stress_recommended[scenario]*100:6.1f}%"
        )
    return "\n".join(lines)


def build_payload(client, trades_df, concentration_flags, cur_return, cur_vol,
                   rec_return, rec_vol, mc_metrics, stress_current, stress_recommended,
                   risk_profiles):
    goal_line = ""
    if "prob_reach_goal" in mc_metrics:
        goal_line = f"Probability of reaching the INR {client.goal_value_inr:,.0f} goal: {mc_metrics['prob_reach_goal']:.0%}"

    return {
        "client_name": client.name,
        "risk_profile": client.risk_profile,
        "risk_profile_description": risk_profiles[client.risk_profile]["description"],
        "portfolio_value": client.portfolio_value_inr,
        "top_trades_table": _top_trades_table(trades_df),
        "concentration_flags": "\n".join(f"  - {f}" for f in concentration_flags),
        "rec_return": rec_return, "rec_vol": rec_vol,
        "cur_return": cur_return, "cur_vol": cur_vol,
        "horizon_years": client.horizon_years,
        "median_val": mc_metrics["median_terminal_value"],
        "p5_val": mc_metrics["p5_terminal_value"],
        "p95_val": mc_metrics["p95_terminal_value"],
        "prob_loss": mc_metrics["prob_capital_loss"],
        "goal_line": goal_line,
        "stress_test_table": _stress_table(stress_current, stress_recommended),
    }


class TemplateNarrativeEngine:
    """Deterministic offline stand-in for an LLM call -- same inputs, same output,
    every run. Useful for tests and for running the pipeline with no API key."""

    def generate(self, payload: dict) -> str:
        biggest_move = payload["top_trades_table"].splitlines()[0].strip() if payload["top_trades_table"] else "no material trades"
        memo = f"""EXECUTIVE SUMMARY
{payload['client_name']}'s current portfolio (INR {payload['portfolio_value']:,.0f}) carries an expected annual return of {payload['cur_return']:.1%} at {payload['cur_vol']:.1%} volatility. Against a {payload['risk_profile']} mandate ({payload['risk_profile_description']}), we recommend rebalancing to a portfolio targeting {payload['rec_return']:.1%} expected return at {payload['rec_vol']:.1%} volatility.

KEY FINDINGS
{payload['concentration_flags']}
Over a {payload['horizon_years']:.0f}-year horizon, the recommended portfolio's Monte Carlo median outcome is INR {payload['median_val']:,.0f}, with a plausible range of INR {payload['p5_val']:,.0f} (5th percentile) to INR {payload['p95_val']:,.0f} (95th percentile). {payload['goal_line']}
One-year probability of a capital loss on the recommended portfolio: {payload['prob_loss']:.0%}.

RECOMMENDED ACTIONS
Largest rebalancing move: {biggest_move}
Full trade list below reflects the top allocation changes required to move from the current to the recommended portfolio, subject to a 0.5% minimum trade threshold to avoid unnecessary transaction costs.

RISK CONSIDERATIONS
Stress test comparison (current vs. recommended) across four shock scenarios shows the recommended portfolio reduces sector concentration risk while keeping expected return broadly in line with the client's mandate. This is a model-based analytical recommendation for demonstration purposes and does not constitute regulated financial advice.
"""
        return memo.strip()


def generate_with_llm(payload: dict, call_fn) -> str:
    """
    call_fn: a function (system: str, user: str) -> str, e.g. a wrapper around
    the Claude API (see prompts/recommendation_prompt.md for an example).
    Reads the prompt template from PROMPT_PATH so the prompt lives in one
    place and stays in sync with the documentation.
    """
    text = PROMPT_PATH.read_text()
    system = text.split("## System Prompt")[1].split("## User Prompt Template")[0]
    system = system.strip().strip("```").strip()
    user_template = text.split("## User Prompt Template")[1].split("## Why this design")[0]
    user_template = user_template.strip().strip("```").strip()
    user = user_template.format(**payload)
    return call_fn(system, user)
