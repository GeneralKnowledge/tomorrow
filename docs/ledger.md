# The forecast ledger

The ledger is Tomorrow's permanent record. Every other component, including forecasters, the
newspaper, the dashboard and the track record, writes to it or reads from it. Its job is to make the
track record trustworthy. For each forecast it must be possible to say exactly what was predicted,
when, by which model, from what information, and how it turned out.

## Records

| Record | What it holds |
| --- | --- |
| **Question** | A forecastable question with fixed wording, explicit resolution criteria, an exhaustive set of mutually exclusive outcomes, a domain (e.g. `uk-parliament`) and an expected resolution time. |
| **Forecast** | One version of one model's probability distribution over a question's outcomes, with optional point estimates (`quantities`, such as predicted ayes and noes), a rationale, the evidence used, the model name and version, the method (`baseline`, `evidence_informed` or `reasoned`), the issue time and the knowledge cutoff. |
| **Evidence** | A source, summary and optional URL, plus when it was published and when Tomorrow retrieved it. |
| **Resolution** | The outcome (or `None` if the question was annulled, e.g. a vote pulled from the order paper), when the event happened, when the result was recorded, and the source. |

## Rules

1. **The ledger stamps the time.** Questions, forecasts and resolutions are timestamped by the ledger's
   clock, not by the caller, so a forecast cannot be backdated.
2. **Records are immutable.** SQLite triggers reject every `UPDATE` and `DELETE`. Revising a forecast
   appends a new version that `supersedes` the previous one, and every version stays visible.
3. **No hindsight.** A forecast's knowledge cutoff cannot be later than its issue time. Every piece of
   evidence must have been published before the cutoff and retrieved before the forecast was issued.
   A question cannot be forecast once it has resolved.
4. **Only forecasts made before the event count.** Scoring ignores any forecast issued at or after
   the event happened (`resolved_at`), even if the result hadn't yet been recorded.
5. **Explicit resolution criteria.** A question needs written criteria and a fixed outcome set before
   anyone can forecast it, and a question resolves exactly once.
6. **Disagreement is kept.** Each model has its own version history per question. Nothing averages
   models away; an ensemble is just another model with its own name. Every forecast records its
   method, so scores can be compared by approach (`summarise(..., by=("method",))`).
7. **Live and backtest never mix.** A ledger file is created in `live` or `backtest` mode and refuses
   to open in the other. Backtests that replay history with a simulated clock therefore can't be
   mistaken for real forecasts in the track record.

## Horizons

Horizon is derived from each forecast's lead time (expected resolution time minus issue time), so a
question moves through horizons as the event approaches:

| Horizon | Lead time |
| --- | --- |
| `immediate` | up to 24 hours |
| `short_term` | 1 to 7 days |
| `medium_term` | 7 days to 3 months |
| `long_term` | 3 to 12 months |
| `strategic` | over 12 months |

The vision had medium as 1 to 3 months and long as 6 to 12 months. The 3 to 6 month gap is folded into
`long_term` so every forecast has exactly one horizon.

## Scoring

- **Brier score**: `0.5 * Σ (p_i − o_i)²`. It runs from 0 (perfect) to 1 (certain and wrong), and for a
  yes/no question it equals the usual `(p − o)²`.
- **Log loss**: `−ln(p of what happened)`. This punishes confident misses much harder than Brier does.
- **Brier skill**: `1 − Brier / Brier of an even split`. Above zero means the model beat spreading
  probability evenly across the outcomes.
- **Calibration**: a reliability table. For each probability bin it shows how often the things given
  that probability actually happened.

`score_ledger` judges each model on its final pre-event version by default. With `final_only=False`
it scores every version, which shows whether forecasts improve as events get closer. With `as_of` it
reproduces the track record as it stood on a past date.

## Not yet built

- Correcting a wrong resolution. Planned as an appended correction record, never an edit.
- Comparing against outside probabilities such as prediction markets. These can be stored as forecasts from a
  model named after the source, but ingestion doesn't exist yet.
- A world model, data connectors, forecasters and the newspaper.
