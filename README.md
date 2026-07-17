# OptiVest — AI-Augmented Portfolio Decision Analytics Engine

A decision-analytics engine that takes a client's current equity portfolio,
a stated risk profile, and a financial goal — and produces a
constraint-compliant optimal allocation, a Monte Carlo range of future
outcomes, a scenario stress test, and a client-ready written recommendation.

See `PROJECT_STATEMENT.md` for the full business problem statement.

## Quick start

```bash
pip install -r requirements.txt

# Run the full pipeline end-to-end (writes all charts/tables/memo to outputs/)
python main.py

# Run the test suite
python -m pytest -v

# Launch the interactive app
streamlit run app/streamlit_app.py
```

## Architecture

```
optivest/
├── data_generator.py        # Synthetic Nifty-100-style universe (29 stocks, 8 sectors)
├── engine/
│   ├── forecaster.py         # EWMA covariance + momentum-tilted expected returns
│   ├── optimizer.py          # Constrained Markowitz mean-variance optimization
│   ├── decision_engine.py    # Risk-profile -> portfolio mapping + rebalancing trade list
│   ├── simulator.py          # Monte Carlo projection + scenario stress testing
│   └── insight_generator.py  # Client narrative memo (offline template + LLM hook)
├── prompts/
│   └── recommendation_prompt.md   # The actual prompt design artifact
├── app/
│   └── streamlit_app.py      # Interactive "what-if" dashboard
├── tests/
│   └── test_engine.py        # 23 pytest unit tests across every module
├── main.py                   # End-to-end pipeline for a demo client case
└── outputs/                  # Generated charts, tables, and memo (after running main.py)
```

**Data flow:** `data_generator` → `forecaster` → `optimizer` (efficient
frontier) → `decision_engine` (pick a frontier point for the client's risk
profile, diff vs. current holdings) → `simulator` (Monte Carlo + stress
tests on the recommended portfolio) → `insight_generator` (turn all of the
above into a written memo) → charts.

Every module is independently testable and independently swappable — e.g.
`data_generator.py` can be replaced with a real market-data loader without
touching anything downstream, because everything downstream only depends on
a returns DataFrame of the same shape.

## What each analytical technique is doing (and why)

- **EWMA covariance / momentum-tilted returns (`forecaster.py`):** naive
  historical means/covariances lag regime changes. Recency-weighting is
  standard in production risk systems (RiskMetrics-style).
- **Constrained mean-variance optimization (`optimizer.py`):** the
  unconstrained Markowitz optimum is famously unusable in practice
  (concentrated, unstable weights). Adding single-name and sector caps as
  explicit inequality constraints is the "translate a business mandate into
  a solvable optimization problem" step.
- **Monte Carlo simulation (`simulator.py`):** a single expected-return
  number hides the actual risk. Simulating 5,000 correlated paths surfaces
  the 5th/95th percentile range and a probability of hitting the client's
  goal — a much more honest way to communicate risk.
- **Scenario stress testing (`simulator.py`):** Monte Carlo assumes returns
  are (roughly) normally distributed; real crises aren't. Named shock
  scenarios (crash, sector correction, rate hike, inflation) test the
  recommendation against structural risks the statistical model can't see.
- **GenAI narrative layer (`insight_generator.py`, `prompts/`):** the
  quantitative outputs are only useful if a client can understand them. The
  prompt is designed so an LLM narrates the numbers without inventing any —
  the offline `TemplateNarrativeEngine` guarantees the same grounding
  discipline even with zero API dependency.

## Mapping to the ZS Decision Analytics Associate JD

| JD requirement | Where it shows up in this project |
|---|---|
| "Develop statistical, predictive, and simulation models" | `forecaster.py` (predictive), `simulator.py` (Monte Carlo + stress scenarios) |
| "Apply decision analytics and optimization techniques... support strategic decision-making" | `optimizer.py` + `decision_engine.py` — a constrained optimization problem solved and translated into a specific client recommendation |
| "Collaborate... translate business problems into data-driven solutions" | `PROJECT_STATEMENT.md` frames a business problem before any code; constraints (position/sector caps) are business mandates translated into optimizer math |
| "Present analytical findings and recommendations to stakeholders" | `outputs/recommendation_memo.md`, the recommendation PPTX deck, and the Streamlit app's Client Memo tab |
| "Leverage AI-powered tools... contribute to AI-enabled solutions" | `insight_generator.py` + `prompts/recommendation_prompt.md` (documented prompt design, with a real LLM-call hook) |
| "Foundational awareness of AI and generative AI concepts — prompt design basics" | `prompts/recommendation_prompt.md` explains the system/user prompt design choices explicitly |

## Honest limitations (worth stating in an interview)

- Return data is **synthetic**, calibrated to plausible sector-level
  return/volatility assumptions — not real NSE historical data (no live
  internet access in the build environment). The swap-in point for real
  data is documented in `data_generator.py`.
- Mean-variance optimization is sensitive to input estimation error; the
  EWMA/momentum layer helps but doesn't eliminate this — a well-known,
  citable limitation (Michaud's "error maximization" critique) worth
  mentioning if asked.
- The narrative engine defaults to a deterministic offline template rather
  than a live LLM call, specifically so the project is reproducible and
  testable without external API dependencies — the live-LLM path is fully
  designed and documented, just not the default.

## Possible extensions (phase 2)

- Multi-asset support (debt, gold, REITs) for true asset-allocation decisions.
- Black-Litterman to blend analyst views with market equilibrium returns.
- Backtesting the rebalancing recommendation against a rolling historical window.
- Live Claude API integration for the narrative layer (`generate_with_llm`
  is already wired for this — see `prompts/recommendation_prompt.md`).
