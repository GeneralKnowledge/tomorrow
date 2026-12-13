from datetime import datetime, timedelta, timezone

import pytest

from tomorrow import Ledger

START = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, start: datetime = START) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> datetime:
        self.now += timedelta(**kwargs)
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def ledger(clock: FakeClock) -> Ledger:
    with Ledger(mode="backtest", clock=clock) as led:
        yield led


@pytest.fixture
def bill(ledger: Ledger):
    """A binary division question resolving in two days."""
    return ledger.add_question(
        id="commons-2026-12-03-example-bill-2r",
        title="Example Bill passes second reading",
        resolution_criteria="Resolves 'passes' if the Ayes exceed the Noes at the second reading division.",
        outcomes=("passes", "fails"),
        domain="uk-parliament",
        resolves_at=START + timedelta(days=2),
        tags=("division",),
    )
