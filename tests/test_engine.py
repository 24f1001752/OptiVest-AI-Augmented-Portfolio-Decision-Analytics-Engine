"""
Test suite for the OptiVest decision analytics engine.
Run with:  python3 -m pytest -v  (from the project root)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_generator import generate_price_history, SECTOR_MAP
from engine.forecaster import forecast_inputs, ewma_covariance, momentum_tilt
from engine.optimizer import (
    OptimizationConstraints, efficient_frontier, solve_min_variance_for_target_return,
    portfolio_perf, max_sharpe_portfolio, portfolio_for_target_volatility,
)
from engine.decision_engine import (
    ClientCase, RISK_PROFILES, recommend_portfolio, build_rebalancing_table,
    concentration_flags, sector_exposure,
)
from engine.simulator import monte_carlo_projection, risk_metrics, run_all_scenarios, apply_scenario
from engine.insight_generator import TemplateNarrativeEngine, build_payload


@pytest.fixture(scope="module")
def universe():
    returns = generate_price_history(days=500, seed=1)
    tickers = list(returns.columns)
    ann_ret, ann_cov = forecast_inputs(returns)
    return returns, tickers, ann_ret, ann_cov


@pytest.fixture(scope="module")
def frontier(universe):
    _, tickers, ann_ret, ann_cov = universe
    constraints = OptimizationConstraints(max_single_weight=0.15, max_sector_weight=0.30)
    return efficient_frontier(tickers, ann_ret, ann_cov, SECTOR_MAP, constraints, n_points=10)


# ---------------------------------------------------------------------------
# Data generator
# ---------------------------------------------------------------------------
class TestDataGenerator:
    def test_shape_matches_universe(self, universe):
        returns, tickers, _, _ = universe
        assert returns.shape == (500, len(SECTOR_MAP))
        assert set(returns.columns) == set(SECTOR_MAP.keys())

    def test_deterministic_with_seed(self):
        a = generate_price_history(days=100, seed=99)
        b = generate_price_history(days=100, seed=99)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seeds_differ(self):
        a = generate_price_history(days=100, seed=1)
        b = generate_price_history(days=100, seed=2)
        assert not a.equals(b)

    def test_no_nans(self, universe):
        returns, *_ = universe
        assert not returns.isna().any().any()


# ---------------------------------------------------------------------------
# Forecaster
# ---------------------------------------------------------------------------
class TestForecaster:
    def test_covariance_is_symmetric_psd(self, universe):
        returns, *_ = universe
        cov = ewma_covariance(returns)
        assert np.allclose(cov.values, cov.values.T, atol=1e-8)
        eigvals = np.linalg.eigvalsh(cov.values)
        assert (eigvals >= -1e-6).all()

    def test_momentum_tilt_shrinks_toward_long_run(self, universe):
        returns, *_ = universe
        full_shrink = momentum_tilt(returns, shrinkage=1.0)
        long_run = returns.mean() * 252
        pd.testing.assert_series_equal(full_shrink, long_run, check_names=False)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
class TestOptimizer:
    def test_weights_sum_to_one(self, universe):
        _, tickers, ann_ret, ann_cov = universe
        w = solve_min_variance_for_target_return(
            tickers, ann_ret.values, ann_cov.values, SECTOR_MAP,
            target_return=float(ann_ret.mean()),
            constraints=OptimizationConstraints(),
        )
        assert w is not None
        assert abs(w.sum() - 1.0) < 1e-4

    def test_weights_respect_single_name_cap(self, universe):
        _, tickers, ann_ret, ann_cov = universe
        cap = 0.15
        # a moderately ambitious (not extreme) target so the cap is binding but feasible
        target = float(ann_ret.mean() + 0.5 * (ann_ret.max() - ann_ret.mean()))
        w = solve_min_variance_for_target_return(
            tickers, ann_ret.values, ann_cov.values, SECTOR_MAP,
            target_return=target,
            constraints=OptimizationConstraints(max_single_weight=cap),
        )
        assert w is not None
        assert w.max() <= cap + 1e-3

    def test_weights_respect_sector_cap(self, universe):
        _, tickers, ann_ret, ann_cov = universe
        cap = 0.30
        target = float(ann_ret.mean() + 0.5 * (ann_ret.max() - ann_ret.mean()))
        w = solve_min_variance_for_target_return(
            tickers, ann_ret.values, ann_cov.values, SECTOR_MAP,
            target_return=target,
            constraints=OptimizationConstraints(max_sector_weight=cap),
        )
        assert w is not None
        weights_series = pd.Series(w, index=tickers)
        sector_totals = sector_exposure(weights_series, SECTOR_MAP)
        assert sector_totals.max() <= cap + 1e-3

    def test_no_short_positions(self, universe):
        _, tickers, ann_ret, ann_cov = universe
        w = solve_min_variance_for_target_return(
            tickers, ann_ret.values, ann_cov.values, SECTOR_MAP,
            target_return=float(ann_ret.mean()), constraints=OptimizationConstraints(),
        )
        assert (w >= -1e-6).all()

    def test_efficient_frontier_is_upward_sloping_in_risk(self, frontier):
        assert len(frontier) >= 5
        sorted_by_vol = frontier.sort_values("volatility")
        # returns should be non-decreasing along the efficient (upper) frontier
        assert sorted_by_vol["return"].is_monotonic_increasing or \
               (sorted_by_vol["return"].diff().dropna() >= -1e-6).all()

    def test_max_sharpe_within_frontier_bounds(self, frontier):
        row, sharpe = max_sharpe_portfolio(frontier)
        assert frontier["return"].min() <= row["return"] <= frontier["return"].max()

    def test_portfolio_for_target_volatility_respects_cap(self, frontier):
        row = portfolio_for_target_volatility(frontier, target_vol=0.15)
        assert row["volatility"] <= 0.15 * 1.05 + 1e-6


# ---------------------------------------------------------------------------
# Decision engine
# ---------------------------------------------------------------------------
class TestDecisionEngine:
    def test_recommend_portfolio_returns_valid_weights(self, frontier, universe):
        _, tickers, _, _ = universe
        w, ret, vol = recommend_portfolio(frontier, tickers, "Moderate")
        assert abs(w.sum() - 1.0) < 1e-3
        assert (w >= -1e-6).all()

    def test_all_risk_profiles_resolve(self, frontier, universe):
        _, tickers, _, _ = universe
        for profile in RISK_PROFILES:
            w, ret, vol = recommend_portfolio(frontier, tickers, profile)
            assert w is not None

    def test_rebalancing_table_conserves_total_weight_change(self, universe):
        _, tickers, _, _ = universe
        current = pd.Series(1.0 / len(tickers), index=tickers)
        recommended = pd.Series(1.0 / len(tickers), index=tickers)
        recommended.iloc[0] += 0.05
        recommended.iloc[1] -= 0.05
        table = build_rebalancing_table(current, recommended, 1_000_000, SECTOR_MAP)
        assert abs(table["delta_weight"].sum()) < 1e-6

    def test_hold_below_threshold(self, universe):
        _, tickers, _, _ = universe
        current = pd.Series(1.0 / len(tickers), index=tickers)
        recommended = current.copy()
        recommended.iloc[0] += 0.001  # below default 0.5% threshold
        table = build_rebalancing_table(current, recommended, 1_000_000, SECTOR_MAP)
        row = table[table["ticker"] == tickers[0]].iloc[0]
        assert row["action"] == "HOLD"

    def test_concentration_flags_detects_breach(self):
        tickers = list(SECTOR_MAP.keys())
        w = pd.Series(0.0, index=tickers)
        w["TCS"] = 0.5
        w[tickers[1:]] = 0.5 / (len(tickers) - 1)
        flags = concentration_flags(w, SECTOR_MAP)
        assert any("TCS" in f for f in flags)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
class TestSimulator:
    def test_monte_carlo_output_shapes(self, universe):
        _, tickers, ann_ret, ann_cov = universe
        w = np.repeat(1.0 / len(tickers), len(tickers))
        result = monte_carlo_projection(w, ann_ret.values, ann_cov.values,
                                         initial_value=1_000_000, horizon_years=2, n_sims=500)
        assert len(result["final_values"]) == 500
        assert (result["final_values"] > 0).all()

    def test_risk_metrics_prob_bounds(self, universe):
        _, tickers, ann_ret, ann_cov = universe
        w = np.repeat(1.0 / len(tickers), len(tickers))
        result = monte_carlo_projection(w, ann_ret.values, ann_cov.values,
                                         initial_value=1_000_000, horizon_years=1, n_sims=500)
        metrics = risk_metrics(result["final_values"], 1_000_000, goal_value=1_500_000,
                                one_year_returns=result["final_values"] / 1_000_000 - 1)
        assert 0.0 <= metrics["prob_capital_loss"] <= 1.0
        assert 0.0 <= metrics["prob_reach_goal"] <= 1.0

    def test_scenario_all_shock_matches_flat_shock(self):
        tickers = list(SECTOR_MAP.keys())
        w = pd.Series(1.0 / len(tickers), index=tickers)
        impact = apply_scenario(w, SECTOR_MAP, {"__all__": -0.20})
        assert abs(impact - (-0.20)) < 1e-9

    def test_run_all_scenarios_returns_all_named_scenarios(self):
        tickers = list(SECTOR_MAP.keys())
        w = pd.Series(1.0 / len(tickers), index=tickers)
        result = run_all_scenarios(w, SECTOR_MAP)
        assert set(result.index) == {
            "Broad Market Crash (-35%)", "IT Sector Correction",
            "Rate Hike Shock", "Inflation Spike",
        }


# ---------------------------------------------------------------------------
# Insight generator
# ---------------------------------------------------------------------------
class TestInsightGenerator:
    def test_template_engine_is_deterministic(self, frontier, universe):
        _, tickers, ann_ret, ann_cov = universe
        current = pd.Series(1.0 / len(tickers), index=tickers)
        rec_w, rec_ret, rec_vol = recommend_portfolio(frontier, tickers, "Moderate")
        trades = build_rebalancing_table(current, rec_w, 1_000_000, SECTOR_MAP)
        flags = concentration_flags(current, SECTOR_MAP)
        client = ClientCase("Test Client", 1_000_000, current, "Moderate", goal_value_inr=1_500_000)
        w_cur = current.values
        cur_ret = float(w_cur @ ann_ret.values)
        cur_vol = float(np.sqrt(w_cur @ ann_cov.values @ w_cur))
        mc = monte_carlo_projection(rec_w.values, ann_ret.values, ann_cov.values, 1_000_000, 5, 500)
        metrics = risk_metrics(mc["final_values"], 1_000_000, goal_value=1_500_000,
                                one_year_returns=mc["final_values"] / 1_000_000 - 1)
        stress_cur = run_all_scenarios(current, SECTOR_MAP)
        stress_rec = run_all_scenarios(rec_w, SECTOR_MAP)
        payload = build_payload(client, trades, flags, cur_ret, cur_vol, rec_ret, rec_vol,
                                 metrics, stress_cur, stress_rec, RISK_PROFILES)
        memo1 = TemplateNarrativeEngine().generate(payload)
        memo2 = TemplateNarrativeEngine().generate(payload)
        assert memo1 == memo2
        assert "EXECUTIVE SUMMARY" in memo1
        assert client.name in memo1
