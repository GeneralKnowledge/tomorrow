from datetime import timedelta

import pytest

from tomorrow import Horizon, horizon_for


@pytest.mark.parametrize(
    "lead, expected",
    [
        (timedelta(minutes=-5), Horizon.IMMEDIATE),
        (timedelta(minutes=30), Horizon.IMMEDIATE),
        (timedelta(hours=24), Horizon.IMMEDIATE),
        (timedelta(hours=25), Horizon.SHORT_TERM),
        (timedelta(days=7), Horizon.SHORT_TERM),
        (timedelta(days=30), Horizon.MEDIUM_TERM),
        (timedelta(days=180), Horizon.LONG_TERM),
        (timedelta(days=366), Horizon.LONG_TERM),
        (timedelta(days=3 * 365), Horizon.STRATEGIC),
    ],
)
def test_horizon_for(lead, expected):
    assert horizon_for(lead) is expected
