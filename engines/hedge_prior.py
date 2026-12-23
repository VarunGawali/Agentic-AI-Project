"""
Hedge Prior: Curve Diagnosis -> business-aware per-period hedge shape.

This is the "DP prior" referenced in the design notes — NOT a Bellman/grid
dynamic-programming solve. It is a closed-form diagnostic that reads the
forward curve against the forecast distribution and produces a sensible,
smooth starting hedge shape per period. The LP optimizer (engines/optimizer.py)
then takes this prior as a regularization target, so the final schedule stays
close to a business-explainable shape while still being numerically optimal
against simulated cost + CVaR + execution risk.

Per period t, the diagnosis reads:
    - expected edge   = E[spot_t] - forward_t         (is the forward cheap?)
    - tail edge       = p90[spot_t] - forward_t        (upside tail protection value)
    - P(spot_t > forward_t)                            (probability hedging saves money)
    - trigger signal  = spot_now / short-MA            (momentum: are prices breaking out?)

These are combined into a hedge fraction in [0, max_hedge], centered at a
neutral baseline and pushed up/down by how attractive/risky each period looks.
"""

from __future__ import annotations

import numpy as np

from hedging_assistant.contracts import PriceForecast
from hedging_assistant.engines.utils import resolve_forward_curve

# Trigger thresholds on spot/MA ratio (breakout up -> hedge more; breakdown -> hedge less).
_TRIGGER_UP = 1.03
_TRIGGER_DOWN = 0.97
_TRIGGER_ADJ = 0.15

# Neutral baseline the prior is centered on before signals push it up/down.
_NEUTRAL = 0.5

# Relative weights on the three forecast/curve signals (sum need not be 1;
# they are combined additively in fraction-space and then clipped).
_W_EDGE = 0.6
_W_TAIL = 0.3
_W_PROB = 0.3


def compute_hedge_prior(
    forecast_obj: PriceForecast,
    forward_price,
    price_history: "np.ndarray | None" = None,
    ma_window: int = 21,
    max_hedge: float = 1.0,
    neutral: float = _NEUTRAL,
) -> np.ndarray:
    """
    Curve Diagnosis -> Hedge Prior: a closed-form, per-period hedge shape.

    Returns
    -------
    np.ndarray of shape (horizon,), values in [0, max_hedge].
    """
    paths = np.asarray(forecast_obj.paths, dtype=float)
    if paths.ndim != 2:
        raise ValueError("forecast_obj.paths must be 2D: (n_paths, horizon)")

    n_paths, horizon = paths.shape
    if n_paths == 0 or horizon == 0:
        raise ValueError("forecast_obj.paths cannot be empty")

    fwd = resolve_forward_curve(forward_price=forward_price, horizon=horizon)
    S0 = float(getattr(forecast_obj, "start_price", None) or paths[:, 0].mean())
    if S0 <= 0:
        S0 = float(np.mean(paths))

    forecast_mean = paths.mean(axis=0)              # (H,)
    forecast_p90 = np.percentile(paths, 90, axis=0)  # (H,)
    prob_above_fwd = (paths > fwd[None, :]).mean(axis=0)  # (H,) in [0,1]

    # Normalize dollar signals by spot so they're comparable across price regimes.
    edge_pct = (forecast_mean - fwd) / S0
    tail_pct = (forecast_p90 - fwd) / S0
    prob_component = (prob_above_fwd - 0.5) * 2.0   # rescale [0,1] -> [-1,1]

    # Trigger signal from realized price history (momentum breakout/breakdown).
    trigger_adj = 0.0
    if price_history is not None:
        hist = np.asarray(price_history, dtype=float)
        hist = hist[hist > 0]
        if len(hist) >= ma_window:
            ma = float(hist[-ma_window:].mean())
            spot_now = float(hist[-1])
            if ma > 0:
                ratio = spot_now / ma
                if ratio > _TRIGGER_UP:
                    trigger_adj = _TRIGGER_ADJ
                elif ratio < _TRIGGER_DOWN:
                    trigger_adj = -_TRIGGER_ADJ

    raw_score = _W_EDGE * edge_pct + _W_TAIL * tail_pct + _W_PROB * prob_component + trigger_adj
    prior = neutral + raw_score

    return np.clip(prior, 0.0, max_hedge)
