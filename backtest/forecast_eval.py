"""
Rolling-origin evaluation of price forecasters against a naive benchmark.

    python -m hedging_assistant.backtest.forecast_eval [--csv prices.csv]

Without --csv it uses the WTI spot series (1986-2019) bundled with `arch`.
Skill is the percentage reduction in CRPS relative to naive (random walk with
trailing 250-day volatility). Exits non-zero if the default model does not beat
naive with 90% confidence.
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from hedging_assistant.contracts import PriceHistory
from hedging_assistant.engines.ensemble_forecaster import forecast_ensemble
from hedging_assistant.engines.har_vol_forecaster import (
    STUDENT_T_DF,
    daily_returns,
    forecast_har_vol,
    simulate_constant_vol,
)
from hedging_assistant.engines.xgb_garch_forecaster import generate_student_t_shocks

DEFAULT_MODEL = "HAR-GARCH"
HORIZON = 6
DAILY_STEPS = 21
MIN_HISTORY = 2000


def _naive(history: PriceHistory, horizon: int, n_paths: int) -> np.ndarray:
    returns, start_price = daily_returns(history)
    shocks = generate_student_t_shocks(n_paths, horizon * DAILY_STEPS, STUDENT_T_DF, seed=42)
    return simulate_constant_vol(start_price, returns[-250:].std(), shocks, DAILY_STEPS)


MODELS = {
    "naive": _naive,
    "HAR": lambda h, horizon, n: forecast_har_vol(h, horizon, n_paths=n).paths,
    DEFAULT_MODEL: lambda h, horizon, n: forecast_ensemble(h, horizon, n_paths=n).paths,
}


def load_wti() -> pd.Series:
    """Daily WTI spot prices, 1986-2019, bundled with the arch package."""
    from arch.data import wti

    return wti.load().iloc[:, 0].dropna()


def crps(samples: np.ndarray, actual: float) -> float:
    """Continuous ranked probability score of a sample forecast (lower is better)."""
    x = np.sort(samples)
    n = len(x)
    spread = ((2 * np.arange(1, n + 1) - n - 1) * x).sum() / n ** 2
    return float(np.abs(x - actual).mean() - spread)


def _score_origin(origin: int, prices: pd.Series, n_paths: int) -> dict:
    logging.disable(logging.WARNING)
    past = prices.iloc[:origin]
    spot = float(past.iloc[-1])
    actual = prices.to_numpy()[origin - 1 + DAILY_STEPS * np.arange(1, HORIZON + 1)] / spot
    history = PriceHistory(dates=past.index.to_numpy(), prices=past.to_numpy())
    scores = {}
    for name, model in MODELS.items():
        paths = model(history, HORIZON, n_paths) / spot
        low, high = np.percentile(paths, [10, 90], axis=0)
        scores[name] = (
            [crps(paths[:, j], actual[j]) for j in range(HORIZON)],
            ((actual >= low) & (actual <= high)).mean(),
        )
    return scores


def evaluate(
    prices: pd.Series, step: int = 42, n_paths: int = 2000, workers: int = 4
) -> pd.DataFrame:
    """Skill vs naive (%), its 90% block-bootstrap interval, and p10-p90 coverage."""
    origins = range(MIN_HISTORY, len(prices) - HORIZON * DAILY_STEPS + 1, step)
    score = partial(_score_origin, prices=prices, n_paths=n_paths)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(score, origins, chunksize=4))

    n = len(results)
    losses = {m: np.array([r[m][0] for r in results]) for m in MODELS}
    # Weight horizons equally rather than letting long ones dominate.
    losses = {m: (v / losses["naive"].mean(axis=0)).mean(axis=1) for m, v in losses.items()}

    # Forecast windows overlap, so resample blocks at least one window long.
    block = min(n, 2 * int(np.ceil(HORIZON * DAILY_STEPS / step)))
    rng = np.random.default_rng(0)
    starts = rng.integers(0, n, (2000, int(np.ceil(n / block))))
    samples = ((starts[:, :, None] + np.arange(block)) % n).reshape(2000, -1)

    rows = {}
    for name, loss in losses.items():
        boot = 100 * (1 - loss[samples].mean(axis=1) / losses["naive"][samples].mean(axis=1))
        rows[name] = {
            "skill_pct": 100 * (1 - loss.mean() / losses["naive"].mean()),
            "low": np.percentile(boot, 5),
            "high": np.percentile(boot, 95),
            "coverage_80": np.mean([r[name][1] for r in results]),
            "origins": n,
        }
    return pd.DataFrame(rows).T


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="CSV with date and price columns")
    args = parser.parse_args()
    if args.csv:
        frame = pd.read_csv(args.csv, parse_dates=["date"]).sort_values("date")
        prices = frame[frame["price"] > 0].set_index("date")["price"]
    else:
        prices = load_wti()
    table = evaluate(prices)
    print(table.round(2).to_string())
    return 0 if table.loc[DEFAULT_MODEL, "low"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
