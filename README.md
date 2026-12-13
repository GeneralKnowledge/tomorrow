# Tomorrow

**A continuous forecasting intelligence.** Understand today. Anticipate tomorrow. Explore what comes next.

Tomorrow ingests information about the world, forecasts what happens next across several time
horizons, records every forecast permanently, and checks afterwards what actually happened. A
generated "tomorrow's newspaper" front page is the presentation layer on top. It is always labelled as
prediction and never presented as reporting.

## Status

This repository currently contains the foundation everything else writes to and reads from:

- **Forecast ledger** (`tomorrow.ledger`): an append-only SQLite store of questions, versioned
  forecasts, evidence and resolutions, with guards against hindsight leaking into predictions.
- **Scoring** (`tomorrow.scoring`): Brier score, log score, Brier skill against an even split, and
  calibration (reliability) tables, grouped by model, domain or horizon.

It also contains **Phase 0** (`tomorrow.parliament`), one complete pipeline on real data. It ingests
Commons divisions, asks "Do the Ayes win?", forecasts with transparent baselines, preserves the
forecasts, resolves them and scores them:

```bash
python -m tomorrow.parliament.backtest --start 2024-07-17 --end 2026-12-12 \
    --ledger runs/phase0.sqlite3 --snapshots runs/snapshots --report runs/phase0-report.md
```

Start with the [constitution](docs/CONSTITUTION.md) and the [architecture](docs/ARCHITECTURE.md). The
[Political Digital Twin](docs/DIGITAL_TWIN.md) is an experimental subsystem, so far only designed.

**Public Sentiment vs Political Behaviour** (`tomorrow.sentiment`) is a separate research track. It
does not predict Commons votes. It asks why measured public sentiment and actual voting disagree,
using a provenance-pinned historical dataset of UK polls and election results with an explicit error
decomposition. See [docs/SENTIMENT_VS_BEHAVIOUR.md](docs/SENTIMENT_VS_BEHAVIOUR.md).

## Quick start

```bash
pip install -e ".[dev]"
pytest
```

```python
from datetime import datetime, timedelta, timezone
from tomorrow import Ledger, Evidence, score_ledger, summarise, calibration

ledger = Ledger("tomorrow.sqlite3")  # live mode, real UTC clock

q = ledger.add_question(
    id="commons-2027-01-14-example-bill-2r",
    title="Example Bill passes second reading",
    resolution_criteria="Resolves 'passes' if the Ayes exceed the Noes at the second reading division.",
    outcomes=("passes", "fails"),
    domain="uk-parliament",
    resolves_at=datetime(2027, 1, 14, 19, 0, tzinfo=timezone.utc),
)

ledger.issue_forecast(
    question_id=q.id,
    model="party-line",
    model_version="0.1",
    method="baseline",  # or "evidence_informed", "reasoned"
    probabilities={"passes": 0.76, "fails": 0.24},
    quantities={"ayes": 328, "noes": 291},
    rationale="Government majority holds despite a possible backbench rebellion.",
)

# ...after the division:
ledger.resolve(q.id, outcome="passes", resolved_at=..., source="Commons Votes division 1234")

summarise(score_ledger(ledger), by=("model", "horizon"))
calibration(score_ledger(ledger))

# Turn back the clock: what did Tomorrow think three months ago?
ledger.as_of(datetime.now(timezone.utc) - timedelta(days=90)).latest_forecasts()
```

See [docs/ledger.md](docs/ledger.md) for the rules the ledger enforces and why.
