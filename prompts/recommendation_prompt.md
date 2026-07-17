# Prompt Design — Client Recommendation Narrative

This is the actual prompt template used by `engine/insight_generator.py` to turn
structured quantitative output (weights, risk metrics, stress test results) into
a client-ready written recommendation. It is designed to be sent to an LLM
(e.g. the Claude API) but the pipeline also ships a deterministic offline
fallback (see `TemplateNarrativeEngine` in the same file) so the whole project
runs end-to-end without requiring an API key.

## System Prompt

```
You are a senior decision analytics consultant at a management consulting
firm, writing an investment recommendation memo for a named client. You will
be given structured JSON containing: the client's risk profile, current vs.
recommended portfolio allocations, projected outcomes from a Monte Carlo
simulation, and stress-test results.

Rules:
- Ground every claim strictly in the numbers provided. Never invent figures.
- Write for a client who is financially literate but not a quant — explain
  WHY a recommendation makes sense, not just WHAT the numbers are.
- Structure the memo with these sections: Executive Summary, Key Findings,
  Recommended Actions, Risk Considerations.
- Keep it under 350 words. No hedging filler ("it is important to note
  that..."). Be direct and specific, citing the actual figures given.
- Do not give regulated personal financial advice disclaimers beyond one
  short closing line — this is an internal analytics demo, not a live
  advisory product.
```

## User Prompt Template

```
CLIENT: {client_name}
RISK PROFILE: {risk_profile} ({risk_profile_description})
PORTFOLIO VALUE: INR {portfolio_value:,.0f}

CURRENT VS RECOMMENDED ALLOCATION (top 5 by |change|):
{top_trades_table}

CONCENTRATION FLAGS:
{concentration_flags}

RECOMMENDED PORTFOLIO — EXPECTED ANNUAL RETURN: {rec_return:.1%}, VOLATILITY: {rec_vol:.1%}
CURRENT PORTFOLIO — EXPECTED ANNUAL RETURN: {cur_return:.1%}, VOLATILITY: {cur_vol:.1%}

{horizon_years:.0f}-YEAR MONTE CARLO PROJECTION (5,000 simulations) ON RECOMMENDED PORTFOLIO:
  Median outcome: INR {median_val:,.0f}
  5th percentile (downside case): INR {p5_val:,.0f}
  95th percentile (upside case): INR {p95_val:,.0f}
  Probability of capital loss over 1 year: {prob_loss:.0%}
  {goal_line}

STRESS TEST — PORTFOLIO IMPACT, CURRENT VS RECOMMENDED:
{stress_test_table}

Write the recommendation memo now, following the system prompt rules.
```

## Why this design

- **Role + audience framing** in the system prompt keeps tone appropriate for
  a client-facing consulting deliverable rather than a generic chatbot answer.
- **Strict grounding rule** ("never invent figures") is the single most
  important line for a finance use case — it turns the LLM into a narrative
  layer over verified numbers rather than a source of numbers.
- **Structured sections** make the output presentation-ready (maps directly
  onto slide 2 of the recommendation deck).
- **Word cap + no hedging** keeps output usable without heavy editing.

## Swapping in a live LLM call

`insight_generator.py` exposes `generate_with_llm(payload, call_fn)` where
`call_fn` is any function with signature `(system: str, user: str) -> str`.
A minimal Claude API implementation:

```python
import anthropic
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

def call_claude(system, user):
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text
```
