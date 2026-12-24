import numpy as np
import pandas as pd
import pytest

from hedging_assistant.backtest import hedge_backtest as bt
from hedging_assistant.contracts import RiskAppetite


def test_expiry_is_three_business_days_before_the_25th():
    days = pd.bdate_range("2020-01-01", "2023-12-31")
    assert bt.expiry_date(days, pd.Period("2020-09")) == pd.Timestamp("2020-09-22")  # Friday
    assert bt.expiry_date(days, pd.Period("2022-09")) == pd.Timestamp("2022-09-20")  # Sunday


def test_cost_uses_the_curve_for_hedged_and_settlement_for_unhedged_volume():
    curve, settle = np.full(4, 80.0), np.full(4, 100.0)
    assert bt.cost_per_barrel(np.zeros(4), curve, settle) == pytest.approx(100.0)
    assert bt.cost_per_barrel(np.ones(4), curve, settle) == pytest.approx(80.05)
    assert bt.cost_per_barrel([1, 1, 0, 0], curve, settle) == pytest.approx(90.025)


def test_decision_ignores_later_prices():
    days = pd.bdate_range("2010-01-01", periods=2300)
    spot = pd.Series(70 * np.exp(np.random.default_rng(0).normal(0, 0.02, 2300).cumsum()), days)
    now = days[2200]
    case = {"date": now, "curve": np.full(4, spot[now])}
    changed = spot.copy()
    changed[changed.index > now] *= 3
    first, second = (bt.decide(case, s, RiskAppetite(), n_paths=256) for s in (spot, changed))
    np.testing.assert_array_equal(first, second)
