"""Path-dependent strategies may use only what is known when they hedge."""

from types import SimpleNamespace

import numpy as np
import pytest

from hedging_assistant.contracts import ExposureBook, StrategyParams, StrategyType
from hedging_assistant.engines.cost_simulator import simulate_cost
from hedging_assistant.engines.strategy_library import apply_strategy, build_dp_table

H, SPOT, VOL = 6, 80.0, 0.09
EXPOSURE = ExposureBook(volumes=[1e5] * H)
_h = np.random.default_rng(1).normal(0, VOL, 60).cumsum()
HISTORY = SPOT * np.exp(_h - _h[-1])
CURVE = SPOT * 1.05 ** (np.arange(1, H + 1) / 12)


def _fair_paths(seed, n=4000):
    """Paths whose mean, given any earlier price, is the forward price."""
    z = np.random.default_rng(seed).normal(size=(n, H))
    return CURVE * np.exp(np.cumsum(VOL * z - VOL**2 / 2, axis=1))


def _params(kind):
    if kind == "dp_optimal":
        table = build_dp_table(
            SimpleNamespace(paths=_fair_paths(2)), EXPOSURE, CURVE,
            price_history=HISTORY, long_run_vol=VOL,
        )
        return StrategyParams(StrategyType.DP_OPTIMAL, base_fraction=0.5, dp_table=table)
    return StrategyParams(
        StrategyType(kind), base_fraction=0.3, trigger_threshold=1.0,
        trigger_fraction=1.0, vol_scale_k=2.0,
    )


KINDS = ["trigger", "volatility", "hybrid", "dp_optimal"]


@pytest.mark.parametrize("kind", KINDS)
def test_no_strategy_beats_a_fairly_priced_curve(kind):
    fc = SimpleNamespace(paths=_fair_paths(3))
    costs = simulate_cost(
        fc, EXPOSURE, _params(kind), CURVE, price_history=HISTORY, long_run_vol=VOL
    ).costs
    no_hedge = fc.paths @ np.asarray(EXPOSURE.volumes, dtype=float)
    saving = no_hedge - costs
    assert saving.std() > 0
    assert abs(saving.mean()) < 4 * saving.std() / np.sqrt(len(saving))


@pytest.mark.parametrize("kind", KINDS)
def test_a_hedge_ignores_prices_not_yet_seen(kind):
    params = _params(kind)
    for path in _fair_paths(4, n=20):
        base = apply_strategy(params, path, HISTORY, VOL)
        for t in range(H):
            changed = path.copy()
            changed[t:] *= 1.5
            np.testing.assert_array_equal(
                apply_strategy(params, changed, HISTORY, VOL)[: t + 1], base[: t + 1]
            )


def test_hedges_pay_the_forward_price_of_the_time():
    params = StrategyParams(
        StrategyType.TRIGGER, base_fraction=1.0, trigger_threshold=1.0, trigger_fraction=1.0
    )
    cost = simulate_cost(
        SimpleNamespace(paths=np.array([[100.0, 60.0]])),
        ExposureBook(volumes=[1.0, 1.0]), params, np.array([80.0, 88.0]),
        price_history=HISTORY, long_run_vol=VOL,
    ).costs[0]
    # Now: 80. Next month spot has risen to 100, so the 88/80 curve gives 110.
    assert cost == pytest.approx(80 + 110)
