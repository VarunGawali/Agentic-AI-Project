"""
HAR volatility forecaster with driftless Student-t simulation.

A linear regression predicts log volatility over the forecast horizon from log
volatility over the last 5, 21, 63 and 250 days. Paths have zero median drift.
See docs/PIPELINE_CHANGES.md section 12 for the backtest behind these choices.
"""

from __future__ import annotations

import logging

import numpy as np

from hedging_assistant.contracts import PriceForecast, PriceHistory
from hedging_assistant.engines.xgb_garch_forecaster import (
    generate_student_t_shocks,
    prepare_daily_price_series,
)

logger = logging.getLogger(__name__)

DAILY_VOL_FLOOR = 0.004
DAILY_VOL_CEIL = 0.12
STUDENT_T_DF = 5.0

_VOL_WINDOWS = (5, 21, 63, 250)
_MIN_TRAINING_ROWS = 250
_RECOMMENDED_HISTORY = 2000


def daily_returns(history: PriceHistory) -> tuple[np.ndarray, float]:
    """Daily log returns over the full history, and the latest price."""
    prices = prepare_daily_price_series(history=history).to_numpy(dtype=float)
    return np.diff(np.log(prices)), float(prices[-1])


def predict_har_vol(returns: np.ndarray, horizon_days: int) -> float:
    """Predict average daily volatility over the next `horizon_days` days."""
    longest = max(_VOL_WINDOWS)
    n = len(returns)
    if n < longest + horizon_days + _MIN_TRAINING_ROWS:
        raise ValueError(
            f"HAR volatility over {horizon_days} days needs at least "
            f"{longest + horizon_days + _MIN_TRAINING_ROWS} daily returns; got {n}."
        )
    if n < _RECOMMENDED_HISTORY:
        logger.warning(
            "HAR volatility trained on %d days; accuracy degrades below about %d.",
            n, _RECOMMENDED_HISTORY,
        )

    cumulative = np.concatenate([[0.0], np.cumsum(returns ** 2)])

    def log_vol(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        variance = (cumulative[end] - cumulative[start]) / (end - start)
        return 0.5 * np.log(variance + 1e-10)

    def features(t: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.ones(len(t))] + [log_vol(t - window, t) for window in _VOL_WINDOWS]
        )

    # The last training target ends at the last observed return.
    t = np.arange(longest, n - horizon_days + 1)
    coefficients = np.linalg.lstsq(
        features(t), log_vol(t, t + horizon_days), rcond=None
    )[0]
    predicted = float(np.exp(features(np.array([n])) @ coefficients)[0])
    return float(np.clip(predicted, DAILY_VOL_FLOOR, DAILY_VOL_CEIL))


def simulate_constant_vol(
    start_price: float, daily_vol: float, shocks: np.ndarray, daily_steps: int
) -> np.ndarray:
    """Driftless price paths sampled at the end of each period."""
    log_paths = np.cumsum(daily_vol * shocks, axis=1)
    return start_price * np.exp(log_paths[:, daily_steps - 1::daily_steps])


def forecast_har_vol(
    history: PriceHistory,
    horizon: int,
    n_paths: int = 4096,
    seed: int | None = 42,
    daily_steps: int = 21,
) -> PriceForecast:
    """Forecast `horizon` periods of `daily_steps` trading days each."""
    returns, start_price = daily_returns(history)
    days = horizon * daily_steps
    vol = predict_har_vol(returns, days)
    shocks = generate_student_t_shocks(n_paths, days, STUDENT_T_DF, seed=seed)
    return PriceForecast(
        paths=simulate_constant_vol(start_price, vol, shocks, daily_steps),
        model_name="HAR-t",
        start_price=start_price,
        mu=0.0,
        sigma=vol,
        frequency="M",
        seed=seed,
        calibration_window=len(returns),
    )
