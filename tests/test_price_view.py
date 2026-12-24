import numpy as np
import pytest

from hedging_assistant.contracts import PriceForecast
from hedging_assistant.engines.price_view import cautious_view


def test_expects_the_higher_of_spot_and_forward_and_keeps_the_spread():
    paths = 80 * np.exp(np.random.default_rng(0).normal(0, 0.1, (500, 3)))
    view = cautious_view(PriceForecast(paths=paths, start_price=80.0), 80.0, [75.0, 80.0, 90.0])
    assert view.paths.mean(axis=0) == pytest.approx([80.0, 80.0, 90.0])
    before, after = (p.std(axis=0) / p.mean(axis=0) for p in (paths, view.paths))
    assert after == pytest.approx(before)
