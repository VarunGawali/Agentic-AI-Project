"""
Cautious price view used for the hedging decision.

The volatility forecast says how far prices may move, not where to. Centring it
on today's spot made hedging look expensive whenever the curve was in contango,
typically after a crash, and left the buyer exposed to the rebound. A buyer
planning cautiously expects each period to cost today's spot price or the
forward price, whichever is higher.

Chosen on WTI 1994-2008 and tested on later WTI, heating oil and natural gas;
see docs/PIPELINE_CHANGES.md, section 18.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from hedging_assistant.contracts import PriceForecast
from hedging_assistant.engines.utils import resolve_forward_curve


def cautious_view(forecast_obj: PriceForecast, spot: float, forward_price) -> PriceForecast:
    """Rescale each period so its mean is max(spot, forward); spread is unchanged in %."""
    paths = np.asarray(forecast_obj.paths, dtype=float)
    target = np.maximum(float(spot), resolve_forward_curve(forward_price, paths.shape[1]))
    return dataclasses.replace(forecast_obj, paths=paths * (target / paths.mean(axis=0)))
