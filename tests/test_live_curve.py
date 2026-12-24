import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api
from hedging_assistant.data.loader import _wti_expiry, roll_spot_forward
from hedging_assistant.engines.forward_curve import build_curve_from_dated_futures

AS_OF = pd.Timestamp("2026-12-24")
EXPIRIES = [_wti_expiry(pd.Period("2027-02") + k) for k in range(26)]


def _futures(front=80.0, step=-1.0):
    days = pd.bdate_range(end=AS_OF, periods=10)
    row = front + step * np.arange(len(EXPIRIES)) * 0.5
    return pd.DataFrame([row] * 10, index=days, columns=EXPIRIES)


def test_expiry():
    assert _wti_expiry(pd.Period("2027-02")) == pd.Timestamp("2027-01-20")


def test_prices_are_read_at_each_period_end():
    futures = _futures()
    monthly = build_curve_from_dated_futures(futures, 84.0, 6, "M").prices
    # 24 January falls just after the first expiry, between contracts 1 and 2.
    assert 79.5 < monthly[0] < 80.0
    assert np.all(np.diff(monthly) < 0)
    weekly = build_curve_from_dated_futures(futures, 84.0, 12, "W").prices
    # Before the first expiry the price moves from spot towards the front contract.
    assert 84.0 > weekly[0] > weekly[1] > weekly[2] > 80.0
    assert weekly[-1] == pytest.approx(monthly[2], abs=0.3)  # 12 weeks vs 3 months


def test_spot_moves_with_the_front_contract_to_the_curve_date():
    futures = _futures()
    futures.iloc[-1, 0] = 88.0
    spot = pd.DataFrame({"date": [futures.index[-3]], "price": [82.0]})
    rolled = roll_spot_forward(spot, futures)
    assert rolled["date"].iloc[-1] == AS_OF
    assert rolled["price"].iloc[-1] == pytest.approx(82.0 * 1.1)
    with pytest.raises(ValueError, match="too long before"):
        roll_spot_forward(spot.assign(date=pd.Timestamp("2026-01-05")), futures)


@pytest.fixture
def client(monkeypatch):
    dates = pd.bdate_range(end="2026-12-22", periods=2500)
    prices = np.random.default_rng(0).normal(0, 0.02, 2500).cumsum()
    history = pd.DataFrame({"date": dates, "price": 80 * np.exp(prices - prices[-1])})
    monkeypatch.setattr(api, "_get_price_history", lambda: history)
    monkeypatch.setitem(api._FUTURES_CACHE, "df", None)
    return TestClient(api.app)


def test_api_uses_the_live_curve(client, monkeypatch):
    monkeypatch.setattr(api, "fetch_live_wti_futures", _futures)  # front is unchanged
    body = client.post("/recommend", json={"use_live_curve": True, "n_paths": 256}).json()
    expected = build_curve_from_dated_futures(_futures(), 80.0, 6).prices.round(2)
    assert body["forward_curve"] == pytest.approx(expected)
    assert body["curve_as_of"] == "2026-12-24"


def test_api_reports_a_failed_fetch_instead_of_inventing_a_curve(client, monkeypatch):
    def fail():
        raise ValueError("blocked")

    monkeypatch.setattr(api, "fetch_live_wti_futures", fail)
    response = client.post("/recommend", json={"use_live_curve": True, "n_paths": 256})
    assert response.status_code == 502
    assert "manual curve" in response.json()["detail"]
