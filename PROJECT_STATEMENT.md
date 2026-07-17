# Project Statement — OptiVest: AI-Augmented Portfolio Decision Analytics Engine

**Type:** Solo capstone project · **Domain:** Investment / wealth management analytics


---

## 1. Business Context

A wealth advisory desk holds a book of client equity portfolios that were
built up over time through ad-hoc stock picks rather than a systematic
process. Clients are segmented only informally by risk appetite, portfolios
are rarely re-optimized, and recommendations to clients are written manually
by analysts, which doesn't scale as the client book grows. The desk wants a
repeatable, defensible, data-driven process to:

1. Quantify how "good" (efficient) a client's current portfolio actually is.
2. Recommend a specific, constraint-respecting rebalancing action.
3. Show the client the range of plausible future outcomes, not a single
   point forecast.
4. Stress-test the recommendation against plausible market shocks.
5. Communicate all of the above in a client-ready narrative, without an
   analyst manually drafting every memo from scratch.

## 2. Problem Statement

> Given a client's current equity holdings across a defined stock universe,
> their stated risk profile, and a target financial goal, **construct a
> decision-support system that recommends an optimal, constraint-compliant
> portfolio allocation, quantifies the risk/return trade-off and range of
> future outcomes versus the status quo, and generates a client-ready
> recommendation memo** — with the entire pipeline reproducible, tested, and
> runnable end-to-end without manual intervention.

## 3. Objectives

| # | Objective | Technique |
|---|-----------|-----------|
| 1 | Estimate forward-looking risk/return inputs, not just naive historical averages | EWMA covariance + momentum-tilted expected returns |
| 2 | Find the best risk-adjusted allocation subject to real-world mandates (no single stock >15%, no sector >30%, long-only) | Constrained Markowitz mean-variance optimization (efficient frontier) |
| 3 | Map a qualitative client risk profile to a specific point on the frontier | Rule-based decision engine |
| 4 | Quantify the range of 5-year outcomes and 1-year downside risk | Monte Carlo simulation (5,000 paths), VaR / CVaR |
| 5 | Pressure-test the recommendation against named shock scenarios | Scenario/stress testing |
| 6 | Communicate findings the way a client actually wants to read them | GenAI prompt design + narrative generation layer |
| 7 | Make the whole thing usable by a non-technical stakeholder | Interactive Streamlit app |

## 4. Scope

**In scope:** a defined 29-stock large-cap universe across 8 sectors,
long-only constrained optimization, Monte Carlo + scenario simulation,
one illustrative client case end-to-end, an interactive exploration app,
a documented GenAI narrative layer, and a full automated test suite.

**Out of scope (explicitly, and stated up front rather than discovered
later):** live brokerage execution, real-time market data feeds, multi-asset
classes (this is equities-only), tax-loss harvesting, and regulatory/SEBI
compliance workflows. These are natural "phase 2" extensions, noted in the
README, and demonstrate scoping discipline rather than scope-creep.

**Data note:** the sandbox this was built in has no live internet access to
market data providers, so return history is synthetically generated using
sector-calibrated statistical assumptions (see `data_generator.py` for full
disclosure and the exact swap-in point for real historical data).

## 5. Deliverables

1. A modular, tested Python engine (`data_generator`, `forecaster`,
   `optimizer`, `decision_engine`, `simulator`, `insight_generator`).
2. An end-to-end runnable pipeline (`main.py`) producing all analysis
   artifacts for a demo client case.
3. An interactive Streamlit app for live "what-if" exploration.
4. A documented prompt-design artifact (`prompts/recommendation_prompt.md`).
5. A 23-test automated pytest suite.
6. Client-facing outputs: efficient frontier chart, allocation comparison
   chart, Monte Carlo fan chart, rebalancing trade table, stress test table,
   and a written recommendation memo.
7. A short client-ready recommendation deck (PPTX).

## 6. Success Metrics

- Pipeline runs end-to-end with zero manual steps (`python3 main.py`).
- All optimizer outputs respect stated business constraints (verified by
  automated tests, not just visual inspection).
- The recommended portfolio has a demonstrably better risk-adjusted return
  (Sharpe ratio) than the client's current portfolio at a comparable or
  lower volatility.
- The narrative memo references only numbers actually produced by the
  pipeline (no hallucinated figures) — enforced by the prompt design and
  verifiable since the offline engine is template-based.

## 7. Why this project (fit to role)

This project was deliberately scoped to mirror what a Decision Analytics
Associate at ZS is asked to do: take a business problem (a client wants
better outcomes from their portfolio), apply decision analytics and
optimization techniques, build a simulation model to quantify risk, and
present findings a client can act on — with a GenAI layer reflecting the
JD's emphasis on prompt design and AI-assisted workflows.
