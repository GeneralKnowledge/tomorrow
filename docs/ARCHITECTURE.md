# Tomorrow architecture

This document describes the system Tomorrow is growing into, and marks what exists today. Read the
[constitution](CONSTITUTION.md) first. Every layer here exists to serve it.

```
  External sources: APIs · RSS · official records · market feeds · statistics
              │
  1. Ingestion          connectors fetch raw data; every record stamped with source,
              │         published_at and retrieved_at; raw payloads kept as snapshots
              ▼
  2. Normalisation      dedupe, parse, extract facts, score source credibility
              │
              ▼
  3. World model        entities · events · relationships, each with a time-stamped
              │         history, queryable "as of" any moment
              ▼
  4. Forecasting        question generation → specialist forecasters
              │         (statistical, ML, LLM reasoning) → ensembles
              ▼
  5. Ledger and         immutable questions, forecast versions, evidence, resolutions;
     verification       resolvers settle outcomes from cited sources; scoring
              │
              ▼
  6. Editorial          selects forecasts and writes the labelled front page;
              │         never alters a probability
              ▼
  7. API and products   Tomorrow's Paper · The Forecast · The Track Record · alerts
```

Data flows down the stack only. Nothing in a lower layer may change a record in a higher one, and
nothing may change the ledger.

## Status

| Layer | Status |
| --- | --- |
| Ledger and scoring | **Built** (`src/tomorrow/ledger.py`, `scoring.py`, see [ledger.md](ledger.md)) |
| Ingestion: UK Parliament | Phase 0 built (Commons Votes connector, snapshots) |
| Forecasting: division baseline | Phase 0 built (`base-rate`, `category-rate`) |
| Resolution: divisions | Phase 0 built (backtest replay) |
| Normalisation, world model, other domains, editorial, API | Not started |

## 1. Ingestion

Each data source is a **connector** with a fixed interface: fetch records for a time window and
return them with `source`, `published_at`, `retrieved_at` and the raw payload. Connectors are
interchangeable. A market-data connector for Alpha Vantage and one for Twelve Data return the same
shape, so a provider can be swapped without touching forecasters.

Raw payloads are stored as **snapshots** (content-addressed, never overwritten). A forecast's
evidence points at snapshots, so the exact information it saw can be replayed later.

Planned domains: UK Parliament (Commons Votes, Members, Bills APIs), elections and polling,
economics (ONS, Bank of England, FRED), markets (pluggable market-data providers), world events
(GDELT, official announcements), and prediction markets (Polymarket) as an external benchmark.

## 2. Normalisation and verification

This layer turns raw records into clean facts. It removes duplicates across sources, parses
structured fields, uses LLMs to extract facts from text (with the source span kept), and gives each
source a credibility score. Facts keep the timestamps of the snapshot they came from.

## 3. World model

A temporal knowledge graph made of three things:

- **Entities**: people, parties, companies, governments, countries, commodities, institutions.
- **Events**: divisions, elections, announcements, results, resignations, acquisitions, disasters.
- **Relationships**: membership, ownership, alliances, competition, dependency, influence.

Every node and edge has a validity interval (`valid_from`, `valid_to`) and a recorded-at time, so the
graph can be queried as it was known at any past moment. Forecasters read only through an
`as_of(cutoff)` view, which is how the no-leakage principle reaches beyond the ledger.

The world model is deliberately left until a single domain works from end to end. Phase 0 keeps the
small amount of state it needs (MPs, parties, past votes) in domain-specific tables shaped so they
can move into the graph later.

## 4. Forecasting

- **Questions** are generated from scheduled events (the Commons business, economic release
  calendars, earnings dates) with explicit resolution criteria, or written by hand.
- **Forecasters** are named, versioned models that read an `as_of` view and issue forecasts to the
  ledger. Examples include a party-line division model, a rebellion model, a polling aggregator, a
  volatility model and an LLM analyst.
- **Ensembles** are forecasters too. They combine other forecasters' ledger entries and are scored
  like any other model, so the system can find out whether combining actually helps.
- **Horizons** are derived from lead time (immediate, short, medium, long, strategic) and scored
  separately.
- **Chains** (event → reaction → consequence → second-order effect) come later. They are modelled as
  conditional questions that refer to their parent question.

## 5. Ledger and verification

Built. Questions, forecast versions, evidence and resolutions are append-only, timestamped by the
ledger clock, and guarded against leakage. Live and backtest ledgers are separate files. See
[ledger.md](ledger.md).

**Resolvers** are per-domain jobs that settle questions from authoritative sources, citing the
record they used. A question whose event didn't happen (for example a vote that was pulled) is
annulled rather than guessed.

## 6. Editorial

The editor reads the latest forecasts, chooses the most newsworthy and writes headlines and short
explainers. It may describe uncertainty and alternative outcomes. It may not invent events,
change probabilities or drop the "forecast" label. Each edition is stored with the as-of time it was
built from, so any past front page can be rebuilt exactly.

## 7. API and products

- **Tomorrow's Paper**: the daily front page for the next day.
- **The Forecast**: a searchable list of open questions with probabilities, evidence and
  disagreement between models.
- **The Track Record**: scores and calibration charts by domain, horizon and model, plus every
  resolved forecast.
- **Turn back the clock**: any page rendered as of a past date.

## Phase 0: one complete pipeline

The goal is to prove the loop end to end on real data before broadening: **ingest → question →
forecast → preserve → resolve → score**.

Domain: House of Commons divisions.

1. **Ingest**: fetch divisions from the Commons Votes API, keeping every raw response as a
   content-addressed snapshot (`src/tomorrow/parliament/`).
2. **Question**: one question per division, "Do the Ayes win?", with the outcomes `ayes` and `noes`.
3. **Forecast**: two transparent baselines that learn only from the ledger as it stood at forecast
   time. `base-rate` uses the overall share of divisions the Ayes won. `category-rate` uses the share
   for the same kind of division, classified from its order-paper title (opposition day, second
   reading, new clause, Lords amendment and so on), and projects ayes and noes from that category's
   average counts. Per-MP vote prediction, using individual votes and the Members API, is Phase 1.
4. **Preserve**: write questions and forecasts to the ledger.
5. **Resolve**: settle each question from the recorded division result.
6. **Score**: Brier score, log loss and calibration, compared with a naive base-rate model.

Phase 0 runs as a **backtest** (a separate ledger, a simulated clock and data restricted to before
each division) because it needs many resolved divisions to say anything about calibration. The
Commons sits rarely over Christmas, so live forecasting starts once the House returns in January.
Phase 0 is successful when `category-rate` clearly beats `base-rate` on held-out divisions.
Its weaknesses, such as free votes, rebellions and opposition-day motions, then guide Phase 1.
