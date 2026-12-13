"""Forecasting horizons.

A horizon is derived from a forecast's *lead time*: the gap between when the
forecast was issued and when its question is expected to resolve. The same
question therefore moves through horizons as the event approaches, which is
what lets the track record answer "do forecasts improve as events get closer?".
"""

from __future__ import annotations

from datetime import timedelta
from enum import Enum


class Horizon(str, Enum):
    IMMEDIATE = "immediate"  # up to 24 hours
    SHORT_TERM = "short_term"  # 1 to 7 days
    MEDIUM_TERM = "medium_term"  # 7 days to 3 months
    LONG_TERM = "long_term"  # 3 to 12 months
    STRATEGIC = "strategic"  # beyond 12 months (nominally 1 to 5 years)


# Upper bounds (inclusive) for each horizon, in order.
_BOUNDS: tuple[tuple[timedelta, Horizon], ...] = (
    (timedelta(days=1), Horizon.IMMEDIATE),
    (timedelta(days=7), Horizon.SHORT_TERM),
    (timedelta(days=92), Horizon.MEDIUM_TERM),
    (timedelta(days=366), Horizon.LONG_TERM),
)


def horizon_for(lead_time: timedelta) -> Horizon:
    """Return the horizon for a given lead time. Negative lead times are immediate."""
    for bound, horizon in _BOUNDS:
        if lead_time <= bound:
            return horizon
    return Horizon.STRATEGIC
