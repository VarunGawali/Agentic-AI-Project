import numpy as np
import pandas as pd
import pytest

from hedging_assistant.backtest.forecast_eval import DEFAULT_MODEL, evaluate, load_wti
from hedging_assistant.contracts import PriceHistory
from hedging_assistant.engines import ensemble_forecaster
from hedging_assistant.engines.forecaster import MODEL_ALIASES, forecast
from hedging_assistant.engines.har_vol_forecaster import predict_har_vol


def _history(returns):
    dates = pd.bdate_range("2005-01-01", periods=len(returns))
    return PriceHistory(dates=dates.to_numpy(), prices=80 * np.exp(np.cumsum(returns)))


@pytest.fixture(scope="module")
def returns():
    return np.random.default_rng(0).normal(0, 0.02, 3000)


def test_default_model_beats_naive_on_real_prices():
    table = evaluate(load_wti())
    assert table.loc[DEFAULT_MODEL, "low"] > 0
    assert 0.75 < table.loc[DEFAULT_MODEL, "coverage_80"] < 0.9


def test_har_recovers_constant_volatility(returns):
    assert predict_har_vol(returns, 126) == pytest.approx(0.02, rel=0.1)


@pytest.mark.parametrize("model", ["har-garch", "har", *MODEL_ALIASES])
def test_monthly_models_have_zero_median_drift(returns, model):
    history = _history(returns)
    result = forecast(history, horizon=6, n_paths=2000, model=model)
    assert result.paths.shape == (2000, 6)
    median = np.median(result.paths, axis=0) / history.prices[-1]
    assert median == pytest.approx(np.ones(6), abs=0.03)


def test_calibration_window_does_not_shorten_har_history(returns):
    history = _history(returns)
    full = forecast(history, horizon=6, n_paths=500)
    short = forecast(history, horizon=6, n_paths=500, calibration_window=300)
    np.testing.assert_array_equal(full.paths, short.paths)


def test_forecast_survives_an_april_2020_style_shock(returns):
    shocked = np.append(returns, [-0.72, 0.43, 0.32, -0.28, 0.2])
    ratio = forecast(_history(shocked), horizon=6, n_paths=2000).paths / _history(shocked).prices[-1]
    assert np.isfinite(ratio).all()
    assert ratio.mean(axis=0).max() < 1.5


def test_ensemble_falls_back_to_har_when_garch_fails(returns, monkeypatch):
    def fail(_):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(ensemble_forecaster, "fit_garch_t_on_residuals", fail)
    assert forecast(_history(returns), horizon=6, n_paths=500).model_name == "HAR-t"


def test_too_little_history_is_rejected(returns):
    with pytest.raises(ValueError, match="needs at least"):
        forecast(_history(returns[:500]), horizon=6)


@pytest.mark.parametrize("frequency", ["W", "M"])
def test_gbm_uses_available_history_when_the_window_is_longer(returns, frequency):
    result = forecast(
        _history(returns), horizon=6, frequency=frequency, n_paths=500,
        model="student-t", calibration_window=1000, use_cache=False,
    )
    assert result.paths.shape == (500, 6)
