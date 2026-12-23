import numpy as np
import pandas as pd
import pytest

from hedging_assistant.agent import langgraph_workflow as workflow
from hedging_assistant.agent.langgraph_workflow import (
    HEDGE_PRIOR_WEIGHT,
    _extract_history_arrays,
)
from hedging_assistant.contracts import (
    ExposureBook,
    PriceForecast,
    PriceHistory,
    RiskAppetite,
    StrategyParams,
    StrategyType,
)
from hedging_assistant.engines.optimizer import optimize_cvar_lp
from hedging_assistant.engines.strategy_library import _compute_vol, apply_strategy

H = 6


def _forecast(spot=80.0):
    z = np.random.default_rng(0).normal(0, 0.09, (300, H))
    paths = np.exp(np.cumsum(np.vstack([z, -z]), axis=1))
    return PriceForecast(paths=spot * paths / paths.mean(axis=0), start_price=spot)


def _solve(prior_level, weight, volume=1e5, spot=80.0, risk_scale=1.0):
    return optimize_cvar_lp(
        _forecast(spot),
        ExposureBook(volumes=[volume] * H),
        spot * 0.99,
        cost_weight=risk_scale,
        cvar_weight=risk_scale,
        hedge_prior=np.full(H, prior_level),
        deviation_weight=weight,
    )


def test_default_prior_weight_moves_the_schedule():
    unregularized = _solve(0.3, 0.0)
    regularized = _solve(0.3, HEDGE_PRIOR_WEIGHT)
    assert np.abs(unregularized - regularized).max() > 0.1


def test_strong_prior_weight_recovers_the_prior():
    assert _solve(0.3, 100.0) == pytest.approx(np.full(H, 0.3), abs=0.02)


@pytest.mark.parametrize("change", [{"volume": 1e3}, {"spot": 40.0}, {"risk_scale": 3.0}])
def test_schedule_is_invariant_to_units(change):
    assert _solve(0.3, 0.2, **change) == pytest.approx(_solve(0.3, 0.2), abs=5e-3)


def test_vol_does_not_depend_on_window_length():
    prices = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 4000)))
    assert _compute_vol(prices) == pytest.approx(0.02, rel=0.05)
    assert _compute_vol(prices[:1000]) == pytest.approx(0.02, rel=0.1)


def test_history_is_resampled_to_the_planning_frequency():
    log_returns = np.random.default_rng(2).normal(0, 0.02, 4000)
    history = PriceHistory(
        dates=pd.bdate_range("2010-01-01", periods=4000).to_numpy(),
        prices=80 * np.exp(np.cumsum(log_returns)),
    )
    _, monthly_vol = _extract_history_arrays(history, "M")
    _, daily_vol = _extract_history_arrays(history, "D")
    assert monthly_vol / daily_vol == pytest.approx(np.sqrt(21), rel=0.15)


def test_volatility_strategy_is_neutral_when_vol_is_normal():
    params = StrategyParams(
        strategy_type=StrategyType.VOLATILITY, base_fraction=0.4, vol_scale_k=1.0
    )
    hedges = []
    for seed in range(200):
        returns = np.random.default_rng(seed).normal(0, 0.09, 200)
        prices = 80 * np.exp(np.cumsum(returns))
        long_run_vol = _compute_vol(prices[:-H])
        hedges.append(apply_strategy(params, prices[-H:], prices[:-H], long_run_vol).mean())
    assert np.mean(hedges) == pytest.approx(0.4, abs=0.04)


def test_workflow_runs_end_to_end_without_an_llm(monkeypatch):
    monkeypatch.setattr(workflow, "_get_llm", lambda: None)
    returns = np.random.default_rng(5).normal(0, 0.02, 1500)
    history = PriceHistory(
        dates=pd.bdate_range("2018-01-01", periods=1500).to_numpy(),
        prices=80 * np.exp(np.cumsum(returns)),
    )
    rec = workflow.run_agent(
        history,
        ExposureBook(volumes=[1e5] * H),
        RiskAppetite(),
        float(history.prices[-1]),
        n_paths=256,
    )
    assert len(rec.policy.hedge_fractions) == H
    assert StrategyType.CVAR_LP in {c.params.strategy_type for c in rec.trace}
    messages = rec.assumptions["trace_messages"]
    assert len(messages) == len(set(messages))
