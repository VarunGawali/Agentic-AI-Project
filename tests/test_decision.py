import numpy as np
import pandas as pd
import pytest

from hedging_assistant.agent import langgraph_workflow as workflow
from hedging_assistant.contracts import ExposureBook, PriceHistory, RiskAppetite, StrategyType

H = 6


def _run(carry=0.0, **kwargs):
    returns = np.random.default_rng(5).normal(0, 0.02, 2000)
    history = PriceHistory(
        dates=pd.bdate_range("2016-01-01", periods=2000).to_numpy(),
        prices=80 * np.exp(np.cumsum(returns)),
    )
    curve = history.prices[-1] * (1 + carry) ** (np.arange(1, H + 1) / 12)
    return workflow.run_agent(
        history, ExposureBook(volumes=[1e5] * H), RiskAppetite(**kwargs), curve, n_paths=256
    )


@pytest.fixture
def no_llm(monkeypatch):
    monkeypatch.setattr(workflow, "_get_llm", lambda: None)


@pytest.fixture
def spot_view(monkeypatch):
    """Centre the forecast on spot, so that hedging in contango costs a premium."""
    monkeypatch.setattr(workflow, "cautious_view", lambda forecast, *_: forecast)


@pytest.mark.parametrize("carry", [-0.1, 0.0, 0.2])
def test_the_lp_schedule_is_the_recommendation(no_llm, carry):
    rec = _run(carry)
    params = rec.policy.params
    assert params.strategy_type == StrategyType.CVAR_LP
    np.testing.assert_allclose(rec.policy.hedge_fractions, params.fixed_fractions)
    assert [c.accepted for c in rec.trace] == [True] + [False] * (len(rec.trace) - 1)
    assert rec.trace[0].params is params


def test_contango_does_not_remove_protection(no_llm):
    cheap, flat, expensive = (_run(c).policy.hedge_fractions.mean() for c in (-0.1, 0.0, 0.3))
    assert cheap > flat > 0.5
    assert expensive > 0.5


def test_no_saving_is_claimed_when_the_curve_offers_none(no_llm):
    rec = _run(0.0)
    assert abs(rec.cost.mean / _no_hedge(rec) - 1) < 0.001
    assert "expected cost about the same" in rec.rationale
    assert "if oil stays near today's price" in _run(-0.1).rationale


def test_rationale_does_not_claim_savings_without_a_hedge(no_llm, spot_view):
    rec = _run(0.2, max_premium=0.0)
    assert rec.policy.hedge_fractions.max() < 0.005
    assert "No hedge is recommended" in rec.rationale


def _no_hedge(rec):
    return rec.assumptions["forecast_obj"].paths.mean(axis=0).sum() * 1e5


@pytest.mark.parametrize("premium", [0.005, 0.01])
def test_premium_buys_a_hedge_but_never_exceeds_its_limit(no_llm, spot_view, premium):
    rec = _run(0.3, max_premium=premium)
    extra = rec.cost.mean / _no_hedge(rec) - 1
    assert rec.policy.hedge_fractions.mean() > 0.05
    assert 0 < extra <= premium + 1e-5
    assert "expected cost higher by $" in rec.rationale


def test_default_premium_is_one_percent():
    assert RiskAppetite().max_premium == 0.01


def test_max_hedge_is_respected(no_llm):
    assert _run(-0.1, max_hedge=0.4).policy.hedge_fractions.max() <= 0.4 + 1e-9


def test_llm_explains_but_cannot_change_the_schedule(monkeypatch):
    monkeypatch.setattr(workflow, "_get_llm", lambda: None)
    expected = _run(-0.1).policy.hedge_fractions

    prompts = []

    def reply(_client, prompt, **_kwargs):
        prompts.append(prompt)
        return "LLM text\nINDEX: 7"

    monkeypatch.setattr(workflow, "_get_llm", lambda: object())
    monkeypatch.setattr(workflow, "_llm_invoke", reply)
    monkeypatch.setattr(
        workflow, "_llm_invoke_with_tools",
        lambda **_kwargs: (
            '{"price_trend": "bullish", "vol_regime": "high", "key_risks": [],'
            ' "recommended_strategy_families": ["trigger"], "w_cvar_boost": 5.0}', []
        ),
    )
    rec = _run(-0.1)
    np.testing.assert_allclose(rec.policy.hedge_fractions, expected)
    assert rec.rationale.startswith("LLM text")
    assert "Forward prices" in prompts[-1]


def test_solver_failure_is_not_replaced_by_a_benchmark(no_llm, monkeypatch):
    def fail(**_kwargs):
        raise RuntimeError("CVaR-LP solver failed")

    monkeypatch.setattr(workflow, "optimize_cvar_lp_params", fail)
    with pytest.raises(RuntimeError, match="solver failed"):
        _run()


@pytest.mark.parametrize("carry", [-0.1, 0.0, 0.1, 0.3])
def test_no_benchmark_the_optimizer_could_pick_scores_better(no_llm, carry):
    rec = _run(carry)
    lp, benchmarks = rec.trace[0].score, [c.score for c in rec.trace[1:]]
    assert lp.within_premium
    fixed = [
        c.score.blended for c in rec.trace[1:]
        if c.params.strategy_type == StrategyType.STAGGERED and c.score.within_premium
    ]
    assert fixed and lp.blended <= min(fixed) * (1 + 1e-4)
    order = [(not s.within_premium, s.blended) for s in benchmarks]
    assert order == sorted(order)


def test_schedules_over_the_premium_limit_are_flagged(no_llm, spot_view):
    rec = _run(0.3)
    full = next(
        c for c in rec.trace
        if c.params.strategy_type == StrategyType.STAGGERED and c.params.base_fraction == 1.0
    )
    assert full.score.cost > 1.01 * _no_hedge(rec)
    assert not full.score.within_premium
