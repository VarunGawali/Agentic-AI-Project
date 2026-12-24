"""
Default forecaster: an equal mixture of HAR and GJR-GARCH volatility paths.

HAR sets one volatility level for the whole horizon; GARCH lets volatility react
to each simulated shock. Both have zero median drift.
"""

from __future__ import annotations

import logging

import numpy as np

from hedging_assistant.contracts import PriceForecast, PriceHistory
from hedging_assistant.engines.har_vol_forecaster import (
    DAILY_VOL_CEIL,
    STUDENT_T_DF,
    daily_returns,
    predict_har_vol,
    simulate_constant_vol,
)
from hedging_assistant.engines.xgb_garch_forecaster import (
    fit_garch_t_on_residuals,
    generate_student_t_shocks,
)

logger = logging.getLogger(__name__)

GARCH_WINDOW = 1000


def simulate_garch(
    start_price: float, params: dict, shocks: np.ndarray, daily_steps: int
) -> np.ndarray:
    """Driftless GJR-GARCH price paths sampled at the end of each period."""
    n_paths, days = shocks.shape
    variance = np.full(n_paths, params["last_sigma2_pct"])
    residual = np.full(n_paths, params["last_residual_pct"])
    max_variance = (100.0 * DAILY_VOL_CEIL) ** 2
    log_price = np.zeros(n_paths)
    periods = []
    for day in range(days):
        reaction = params["alpha"] + params["gamma"] * (residual < 0)
        variance = np.clip(
            params["omega"] + reaction * residual ** 2 + params["beta"] * variance,
            1e-10,
            max_variance,
        )
        residual = np.sqrt(variance) * shocks[:, day]
        log_price += residual / 100.0
        if (day + 1) % daily_steps == 0:
            periods.append(start_price * np.exp(log_price))
    return np.column_stack(periods)


def forecast_ensemble(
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
    model_name = "HAR-GARCH-t"

    try:
        recent = returns[-GARCH_WINDOW:]
        garch = fit_garch_t_on_residuals(recent - recent.mean())
        # The second half of `shocks` mirrors the first, so alternate rows keep
        # both members symmetric.
        paths = np.vstack([
            simulate_constant_vol(start_price, vol, shocks[::2], daily_steps),
            simulate_garch(start_price, garch, shocks[1::2], daily_steps),
        ])
    except Exception as exc:
        logger.warning("GARCH member failed (%s); using HAR only.", exc)
        paths = simulate_constant_vol(start_price, vol, shocks, daily_steps)
        model_name = "HAR-t"

    return PriceForecast(
        paths=paths,
        model_name=model_name,
        start_price=start_price,
        mu=0.0,
        sigma=vol,
        frequency="M",
        seed=seed,
        calibration_window=len(returns),
    )
