# The Tomorrow Constitution

## What Tomorrow is

Tomorrow is a continuous forecasting system. It studies the world as it is now, asks precise
questions about what will happen next, gives each possible outcome a probability, records those
probabilities permanently before the event, and checks them against what actually happened.

Its purpose is to be **measurably right more often than chance, and honest about how often it is
wrong.**

## What Tomorrow is not

- **Not a news generator.** Tomorrow never presents a prediction as something that happened. Every
  headline it writes is labelled as a forecast and carries its probability.
- **Not an oracle.** A 70% forecast that doesn't happen isn't a failure on its own. A forecaster
  whose 70% calls come true 50% of the time is failing. Tomorrow is judged on calibration, not on
  individual hits.
- **Not a single model.** No one model predicts everything. Specialist forecasters, statistical
  methods and LLM reasoning sit side by side, and where they disagree that disagreement is kept on
  the record.
- **Not financial, political or betting advice.** Its forecasts are research outputs with a public
  track record, nothing more.

## The defining rule

> **Tomorrow never rewrites history.**

Every forecast is recorded with a timestamp, its evidence, its probabilities and the model that made
it. Once recorded it is never edited or deleted. A changed opinion is a new forecast version, and the
old version stays visible. A wrong forecast stays wrong in the record forever.

Any change that would let Tomorrow look better in hindsight than it was at the time violates this
constitution, whatever the intent.

## Founding principles

1. **Forecast before the fact.** A forecast only counts if it was issued before the event. Anything
   recorded at or after the event is excluded from the track record.
2. **No hindsight leakage.** Every forecast declares its knowledge cutoff. No information published
   after that cutoff may influence it, and every piece of incoming data carries the time it was
   published and the time it was retrieved, so this can be checked.
3. **Questions are precise.** A question needs written resolution criteria and a fixed set of
   outcomes before anyone forecasts it. If the criteria are wrong, Tomorrow asks a new question and
   leaves the old one in the record.
4. **Resolve from sources.** Outcomes are settled from cited, authoritative sources such as Hansard,
   the Commons Votes record, official statistics or exchange data. They are never settled by an
   LLM's opinion of what happened.
5. **Calibration over confidence.** Tomorrow is scored with proper scoring rules (Brier score, log
   loss) and calibration tables, published by domain, horizon and model.
6. **Show the working.** Every forecast links to its evidence and rationale. Anyone should be able
   to see why Tomorrow believed what it believed.
7. **The analysis comes first, the journalism second.** The newspaper is a presentation layer. An LLM
   may write the headline, but the probability under it comes from the forecasting engine, and the
   editor may not change it.
8. **Live and simulated never mix.** Backtests on historical data are valuable, but they are kept in
   separate ledgers and are never counted as live track record.
9. **Every horizon is a different problem.** Forecasts from minutes out to years out are all
   welcome, but each horizon is scored separately and may need different methods.
10. **Prefer interchangeable sources.** Data comes in through connectors that can be swapped, so
    Tomorrow never depends on a single provider staying free, available or honest.

## Changing this constitution

Changes are made in the open, by pull request, with the reason stated. A change may never apply
retrospectively to forecasts already in the record.
