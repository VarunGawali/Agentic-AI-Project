"""
Backtest of the CVaR-LP hedge on real WTI futures, 1994-2024.

    python -m hedging_assistant.backtest.hedge_backtest

At each month-end the live pipeline (forecast, hedge prior, CVaR-LP) sees only
data up to that day and hedges the next four months with futures contracts 1-4.
Contract k expires in month k; that month's volume is bought at its final
settlement price, so hedged and unhedged costs refer to the same barrel.
Hedged volume pays 0.05 USD/bbl.

Prices are downloaded once from www.eia.gov, which stopped publishing futures in
April 2024. Yahoo Finance removes expired contracts, so it cannot supply history.
"""

from __future__ import annotations

import io
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from hedging_assistant.agent.langgraph_workflow import solve_schedule
from hedging_assistant.contracts import ExposureBook, PriceHistory, RiskAppetite
from hedging_assistant.engines.forecaster import forecast
from hedging_assistant.engines.price_view import cautious_view

HORIZON = 4
EXECUTION_COST = 0.05
FIRST_DECISION = "1994-01"
CONTRACTS = [f"RCLC{k}" for k in range(1, HORIZON + 1)]
CACHE = Path(__file__).resolve().parents[1] / "data" / "raw" / "wti_futures_eia.csv"


def load_prices() -> pd.DataFrame:
    """Daily settlements of contracts 1-4 (RCLC1-4) and WTI spot (RWTC)."""
    if CACHE.exists():
        return pd.read_csv(CACHE, index_col=0, parse_dates=True)

    import requests

    columns = {}
    for name in [*CONTRACTS, "RWTC"]:
        response = requests.get(
            f"https://www.eia.gov/dnav/pet/hist_xls/{name}d.xls", timeout=60
        )
        response.raise_for_status()
        sheet = pd.read_excel(io.BytesIO(response.content), sheet_name="Data 1", header=2)
        sheet.columns = ["date", name]
        columns[name] = sheet.dropna().set_index("date")[name]
    prices = pd.DataFrame(columns)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(CACHE)
    return prices


def expiry_date(trading_days: pd.DatetimeIndex, month: pd.Period) -> pd.Timestamp:
    """Last trading day: three business days before the 25th, or before the last
    business day preceding the 25th when the 25th is not a business day."""
    before = trading_days[trading_days <= month.start_time + pd.Timedelta(days=24)]
    return before[-4]


def build_cases(prices: pd.DataFrame) -> list[dict]:
    """One case per month-end with a complete curve and four known settlements."""
    curve = prices[CONTRACTS].dropna()
    front = prices["RCLC1"].dropna()
    cases = []
    for month in pd.period_range(FIRST_DECISION, front.index[-1], freq="M"):
        days = curve.index[curve.index.to_period("M") == month]
        last = month + HORIZON
        if len(days) == 0 or (month.end_time - days[-1]).days > 7:
            continue
        if front.index[-1] < last.start_time + pd.Timedelta(days=24):
            break
        expiries = [expiry_date(front.index, month + k) for k in range(1, HORIZON + 1)]
        cases.append(
            {
                "date": days[-1],
                "curve": curve.loc[days[-1]].to_numpy(),
                "settle": front.loc[expiries].to_numpy(),
            }
        )
    return cases


def decide(case: dict, spot: pd.Series, risk: RiskAppetite, n_paths: int) -> np.ndarray:
    """The schedule the live pipeline would have recommended on that date."""
    known = spot[: case["date"]]
    history = PriceHistory(dates=known.index.to_numpy(), prices=known.to_numpy())
    view = cautious_view(
        forecast(history, HORIZON, n_paths=n_paths, use_cache=False),
        history.prices[-1], case["curve"],
    )
    params, _ = solve_schedule(
        view, ExposureBook(volumes=[1e5] * HORIZON), risk, case["curve"], history.prices,
    )
    return np.asarray(params.fixed_fractions)


def cost_per_barrel(schedule, curve, settle) -> np.ndarray:
    schedule = np.asarray(schedule)
    return (schedule * (curve + EXECUTION_COST) + (1 - schedule) * settle).mean(axis=-1)


def block_ci(values: np.ndarray, block: int = 12, n_boot: int = 5000) -> tuple[float, float]:
    """90% interval of the mean; blocks cover the overlap between decisions."""
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(values) - block + 1, (n_boot, -(-len(values) // block)))
    samples = values[(starts[..., None] + np.arange(block)).reshape(n_boot, -1)]
    return tuple(np.percentile(samples[:, : len(values)].mean(axis=1), [5, 95]))


def summarize(costs: dict[str, np.ndarray], budget: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Saving against no hedge, and overrun against the curve at decision time."""
    rows = {}
    for name, cost in costs.items():
        saving = 100 * ((costs["No hedge"] - cost) / budget)[mask]
        overrun = 100 * (cost / budget - 1)[mask]
        tail = np.sort(overrun)[-max(1, round(0.05 * len(overrun))):]
        low, high = block_ci(saving)
        rows[name] = {
            "saving %": saving.mean(), "90% low": low, "90% high": high,
            "overrun std %": overrun.std(), "worst 5% overrun": tail.mean(),
            "worst overrun": overrun.max(),
        }
    return pd.DataFrame(rows).T


def main(n_paths: int = 2048) -> None:
    logging.disable(logging.WARNING)
    prices = load_prices()
    spot = prices["RWTC"].dropna()
    spot = spot[spot > 0]  # 20 April 2020 settled below zero
    cases = build_cases(prices)
    dates = pd.DatetimeIndex([c["date"] for c in cases])
    curve = np.array([c["curve"] for c in cases])
    settle = np.array([c["settle"] for c in cases])

    with ProcessPoolExecutor() as pool:
        run = partial(decide, spot=spot, risk=RiskAppetite(), n_paths=n_paths)
        lp = np.array(list(pool.map(run, cases, chunksize=4)))

    average = lp.mean()
    costs = {
        "No hedge": cost_per_barrel(np.zeros(HORIZON), curve, settle),
        "50% hedge": cost_per_barrel(np.full(HORIZON, 0.5), curve, settle),
        "100% hedge": cost_per_barrel(np.ones(HORIZON), curve, settle),
        "CVaR-LP": cost_per_barrel(lp, curve, settle),
        f"Constant {average:.0%}": cost_per_barrel(np.full(HORIZON, average), curve, settle),
    }
    budget = curve.mean(axis=1)

    print(f"{len(cases)} decisions, {dates[0]:%Y-%m} to {dates[-1]:%Y-%m}")
    print(f"LP hedge: mean {average:.0%}, 10th-90th percentile of the monthly average "
          f"{np.percentile(lp.mean(axis=1), 10):.0%} to {np.percentile(lp.mean(axis=1), 90):.0%}")
    for label, mask in (
        ("All", dates.year > 0), ("1994-2008", dates.year <= 2008), ("2009-2023", dates.year > 2008)
    ):
        print(f"\n{label}\n{summarize(costs, budget, mask).round(2).to_string()}")

    timing = 100 * (costs[f"Constant {average:.0%}"] - costs["CVaR-LP"]) / budget
    print("\nLP saving over a constant hedge of the same average size: "
          "{:+.2f}% [{:+.2f}, {:+.2f}]".format(timing.mean(), *block_ci(timing)))
    return dates, curve, settle, lp, costs


if __name__ == "__main__":
    main()
