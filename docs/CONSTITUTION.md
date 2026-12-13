# The Tomorrow Constitution

## What Tomorrow is

Tomorrow is a continuous forecasting system. It studies the world as it is now, asks precise
questions about what will happen next, gives each possible outcome a probability, records those
probabilities permanently before the event, and checks them against what actually happened.

Its purpose is to be **measurably right more often than chance, and honest about how often it is
wrong.**

## How Tomorrow is built

**Tomorrow is a forecasting system from day one, not a data platform that will one day learn to
forecast.** It does not spend months on ingestion infrastructure, knowledge graphs or dashboards
before it makes a prediction. It starts small and makes real predictions straight away, then gets
better at forecasting as it grows.

Every release, including the first, does all five of these things end to end, even if simply:

1. **Observe**: take in real information from news, markets, politics and economic data.
2. **Understand**: identify upcoming events and the measurable outcomes they could have.
3. **Predict**: give those outcomes probabilities.
4. **Publish**: produce Tomorrow's newspaper and forecasting reports.
5. **Verify**: check what actually happened and measure accuracy.

The experiment that matters is whether Tomorrow becomes measurably better over time.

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
10. **Always publish.** Tomorrow publishes its forecast even when it is uncertain. A 53% forecast is
    perfectly legitimate. Tomorrow never manufactures confidence and never abstains because the
    future is hard to predict, because abstaining would quietly remove its hardest questions from
    the record.
11. **Know which method made each forecast.** Every forecast is labelled with how it was made:
    *baseline* (statistical models of historical patterns), *evidence-informed* (also using current
    news and developments) or *reasoned* (AI reasoning about more complex causal relationships).
    The methods are scored against each other, so Tomorrow finds out whether expensive reasoning
    actually beats a simple model.
12. **Model people by their public record, never their private minds.** Where Tomorrow models real
    people or institutions (the [Political Digital Twin](DIGITAL_TWIN.md)), it models only observable
    public behaviour. It keeps documented facts, inferences and unknowns apart, and never claims to
    know anyone's private thoughts. It never publishes invented quotes or statements attributed to a
    real person. Twins model actors, simulations model interactions, and forecasting evaluates the
    outcomes. A twin earns its place only by beating simpler models on held-out history.
13. **Prefer interchangeable sources.** Data comes in through connectors that can be swapped, so
    Tomorrow never depends on a single provider staying free, available or honest.

## Changing this constitution

Changes are made in the open, by pull request, with the reason stated. A change may never apply
retrospectively to forecasts already in the record.
