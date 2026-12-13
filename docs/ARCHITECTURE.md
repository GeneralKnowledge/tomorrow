# Tomorrow architecture

This document describes how Tomorrow is built and what exists today. Read the
[constitution](CONSTITUTION.md) first, because every part of the design serves it.

## Direction: forecasting from day one

Tomorrow makes real predictions from its first release and improves its forecasting as it grows.
It does not build a data platform first and forecast later. Each capability starts as the simplest
version that works end to end, and gets deeper only once the loop is running and being scored.

## The five capabilities

```
  OBSERVE      connectors pull news, market, government and economic data;
     │         every record stamped with source, published_at, retrieved_at;
     │         raw payloads kept as immutable snapshots
     ▼
  UNDERSTAND   turn observations into questions: upcoming events with explicit
     │         resolution criteria, outcomes and resolution dates
     ▼
  PREDICT      several independent forecasters per question, each labelled
     │         baseline / evidence-informed / reasoned; includes the experimental
     │         Political Digital Twin (actor models + simulation → outcome distributions)
     ▼
  LEDGER       immutable questions, forecast versions, evidence, resolutions
     │         (the one component every other part writes to or reads from)
     ├───────────────────────┐
     ▼                       ▼
  PUBLISH                 VERIFY
  daily newspaper,        resolvers settle outcomes from cited sources;
  forecast reports        Brier, log loss, calibration, method comparison
```

Data only flows forward. Nothing downstream may change an upstream record, and nothing may change
the ledger.

### Observe

Each source is a **connector** with a fixed interface: fetch records for a time window and return
them with `source`, `published_at`, `retrieved_at` and the raw payload. Connectors are interchangeable.
Two market-data providers return the same shape, so one can replace the other without touching
forecasters. Raw payloads are stored as content-addressed **snapshots** that are never overwritten,
and forecast evidence points at them so anyone can replay what a forecast saw.

### Understand

Questions come from scheduled events, such as Commons business, economic release calendars, earnings
dates, central bank meetings and announced launches. They can also come from recurring templates
("Does the FTSE 100 close higher tomorrow?") or be written by hand. Every question has written
resolution criteria, a fixed outcome set and a resolution date before anyone forecasts it.

This is also where a **world model** of entities, events and relationships with time-stamped history
will grow. It grows only as fast as forecasters need it, not as a project of its own. Forecasters
always read through an `as_of(cutoff)` view, so the no-leakage rule covers everything they see.

### Predict

Each question gets several independent forecasts, and each forecast records its method:

| Method | What it is | Examples |
| --- | --- | --- |
| `baseline` | Statistical models of historical patterns | category base rates for divisions; historical frequency of the FTSE rising; persistence or random-walk models for indicators |
| `evidence_informed` | Models that also use current information | polling-adjusted election models; models that read market-implied rates and consensus estimates |
| `reasoned` | LLM research and causal reasoning over the evidence | an analyst model that reads the news and argues through the drivers |

Forecasters are named and versioned. An ensemble is just another forecaster, scored like the rest.
Forecasts are always published, including uncertain ones. Disagreement between models stays
visible.

### Simulation: the Political Digital Twin (experimental)

This is a major subsystem, not a separate project. It holds models of MPs, parties, the Government,
whips, committees and the Lords, plus a simulation engine that plays out parliamentary procedure and
interactions many times under different assumptions. Its outcome distributions and scenarios become
ordinary forecasts in the ledger, labelled with their method. **Twins model actors, simulations model
interactions, forecasting evaluates outcomes.** It is tested with chronological holdouts against
simpler systems (voting history alone, then individual twins, then full simulation), and feeds the
newspaper only once it beats them. See [DIGITAL_TWIN.md](DIGITAL_TWIN.md) for the design, existing
work, test plan and open questions. The same approach could later model the Bank of England, other
legislatures, companies and international institutions.

### Ledger

Built. It is append-only, timestamped by the ledger clock, guarded against leakage, and keeps live
and backtest ledgers in separate files. See [ledger.md](ledger.md).

### Publish

- **Tomorrow's Paper** is a daily front page dated the next day. The editor (an LLM) picks the most
  newsworthy forecasts and writes headlines and short explainers. It must show each probability as
  issued and label everything as a forecast. It may not invent events or change numbers. Each
  edition records the as-of time it was built from, so any past paper can be rebuilt exactly.
- **Forecast reports** list every open question with its probability, expected outcome, evidence,
  uncertainty, horizon and method.

### Verify

**Resolvers** are per-domain jobs that settle questions automatically from authoritative sources
wherever possible, citing the record they used. Everything else is resolved by hand against a cited
source. Questions whose event didn't happen are annulled. **Reports** show Brier score, log loss and
calibration by domain, horizon, model and method. Above all they show whether reasoned forecasts beat
baselines, and whether Tomorrow is getting better over time.

## First release (milestone 1)

Within the first development phase Tomorrow produces:

- a daily newspaper;
- at least 20 genuine forecasts across several domains, each with resolution criteria;
- forecasts across several time horizons;
- explicit probabilities, with evidence and an explanation for each;
- a permanent prediction ledger;
- automatic outcome verification where possible;
- initial accuracy and calibration reports, including a comparison between methods.

The 20 forecasts are a product target, not a statistical threshold. Conclusions about accuracy need
many more resolved forecasts.

Candidate starting domains, each needing one connector, one question template and at least a
baseline:

| Domain | Example question | Resolves from |
| --- | --- | --- |
| Politics | Does the Government's motion pass? | Commons Votes API |
| Elections | Which party wins the by-election? | Returning officer declaration |
| Markets | Does the FTSE 100 close higher tomorrow? | End-of-day index data |
| Economics | Is CPI inflation above X% in the next ONS release? | ONS |
| Monetary policy | Does the Bank of England hold Bank Rate? | Bank of England |
| Companies | Does company X beat consensus EPS? | Earnings release |
| World events / technology | Does the scheduled summit or launch happen as announced? | Official statements |

## Status

| Part | Status |
| --- | --- |
| Ledger, scoring, method comparison | **Built** (`src/tomorrow/ledger.py`, `scoring.py`) |
| Politics: Commons divisions | **Built**: connector, snapshots, baseline forecasters, backtest replay (`src/tomorrow/parliament/`) |
| Live forecasting run (daily job) | Next |
| Other domains | Next: markets, economics and monetary policy are the cheapest to verify automatically |
| Newspaper and reports | Next |
| Evidence-informed and reasoned forecasters | Next |
| Political Digital Twin | Design ([DIGITAL_TWIN.md](DIGITAL_TWIN.md)). The MP-level voting-history baseline (S1) is built (`parliament/mp_history.py`); individual twins (S2) are not |
| World model | Grows with need |

## The Commons divisions pipeline

This is the first domain wired end to end, and the template for the others:

1. **Observe**: fetch divisions from the Commons Votes API and keep every raw response as a
   snapshot.
2. **Understand**: one question per division, "Do the Ayes win?", with the outcomes `ayes` and
   `noes`.
3. **Predict**: two `baseline` forecasters that learn only from the ledger as it stood at forecast
   time. `base-rate` uses the overall share of divisions the Ayes won. `category-rate` uses the
   share for the same kind of division, classified from its order-paper title (opposition day,
   second reading, new clause, Lords amendment and so on), and projects ayes and noes from that
   category's averages. Per-MP vote prediction, using individual votes and the Members API, comes
   later as an `evidence_informed` model.
4. **Verify**: resolve from the recorded division result and score.

Backtest results so far: Phase 0 gave `category-rate` a Brier of about 0.06 over 628 divisions. In
Phase 0.1 (`parliament/phase01.py`), on chronological holdouts over 605 divisions in 2025–26,
`category-rate` scored 0.0587, a hierarchical category model 0.0538 and the party-level `party-bloc`
model 0.0536. That is the bar every later division model, including the Digital Twin, has to beat.
All these backtests are **retrospective**: titles come from Commons Votes records retrieved after
the votes, so forecasts that use them carry retrospective evidence with its real timestamps, which
only a backtest ledger accepts. Ties resolve on the Speaker's casting vote from a documented source,
or stay unresolved; they are never annulled. The Phase 0 and first Phase 0.1 reports predate both
fixes and are kept unchanged. In them, the one tie (9 December 2025, decided for the Ayes) was dropped.

It can be replayed over history as a **backtest** in a separate ledger with a simulated clock, so
there is a calibration baseline before live divisions resume in January. The backtest is never
counted as live track record.
