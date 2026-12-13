# Splitting the polling error with British Election Study respondents

Part of the Public Sentiment vs Political Behaviour track (`docs/SENTIMENT_VS_BEHAVIOUR.md`).
That analysis found the final-week polls understated the Conservatives in 8 of 9 general
elections, by more than sampling and house effects can explain, with timing worth under a point.
National toplines cannot say *why*. This step uses BES respondents to split the error.

## What "validated vote" means

BES vote validation matches respondents to the marked electoral register. It confirms **whether**
someone voted, never **how**: the ballot is secret. So:

- turnout can be checked person by person (reported vs validated turnout);
- vote choice cannot. It is tested in aggregate instead: a probability sample, restricted to people
  the register shows voted, against the official count.

## The decomposition

For each election and party (and the Con–Lab lead), a chain of estimates whose differences add up
exactly to the poll error `P − R`:

| Step | Estimate | Difference | Reads as |
|---|---|---|---|
| P | final-week pollster average (`analysis/ge_decomposition.csv`) | | |
| A | BES internet panel, final pre-election week: stated intention, weighted by stated likelihood to vote | **method** `P − A` | published polls vs a large online panel asked the standard way |
| B | same respondents, stated intention, only those who say afterwards that they voted | **turnout** `A − B` | translation: people who said they would vote and didn't |
| C | same respondents, the party they say they voted for | **switching** `B − C` | late swing plus intention that was never firm (measurement of intention) |
| F | face-to-face / random-probability survey: reported vote among **validated** voters | **coverage** `C − F` | online opt-in sample vs probability sample, both among voters |
| R | official GB result (`results_national.csv`) | **residual** `F − R` | misreported vote choice, non-response in the best sample, noise |

Each component has a bootstrap standard error (respondents resampled, 200 draws, fixed seed), so
"insufficient data" is a number per component rather than a judgement.

Mapping to the four failures in the track brief: *measurement* is `switching` and `residual`;
*translation* is `turnout`; *coverage* is `coverage` (and part of `method`); *uncertainty* is
the standard errors.

Known limits, stated before seeing any data:

- **Panel turnout in B is self-reported**, and people over-report voting. The face-to-face survey
  measures over-reporting directly (`f2f_reported_x_validated_turnout`), which bounds how much this
  can bias `turnout`.
- **The panel is one online pollster (YouGov)**, so `method` mixes house effects with differences
  between BES and published question wording.
- **Weights.** The face-to-face surveys may ship a weight already calibrated to the result
  (`wt_vote`). Using it would force `residual` towards zero, so the decomposition uses the design /
  demographic weight and reports the vote-weighted figure only as a diagnostic (`F_vote_weight`).
- **Attrition.** Only panel respondents present in both waves enter A–C; the count left out is in
  `bes_summary.json`.
- **GB only.** Both surveys cover Great Britain, as do the results used.

## Data and licence

BES data are free for research, but downloads need a free account login, and the terms forbid
giving the data to anyone who has not agreed to them. This repository is public, so:

- raw `.dta` files and the respondent-level tables live under `data/sentiment/raw/bes/`
  (git-ignored);
- committed: `data/sentiment/bes/sources.json` (SHA-256 of each file and of the zip as downloaded,
  the BES page, version, and the column mapping), the append-only `data/sentiment/bes/fetch_log.jsonl`,
  and aggregate outputs in `data/sentiment/analysis/bes_*` (cells under 10 respondents suppressed).

Every respondent row carries `source_id` and `source_row` (row in the BES file); panel rows also
carry `post_source_id` and `post_source_row`.

### Files

| Election | Probability survey | Internet panel waves (pre → post) |
|---|---|---|
| 2015 | 2015 Face-to-Face Post-Election Survey v3.0 | W4, W5 → W6 |
| 2017 | 2017 Face-to-Face Post-Election Survey v1.5 | W11, W12 → W13 |
| 2019 | 2019 Post-Election Random Probability Survey v1.3.0 | W17, W18 → W19 |
| 2024 | 2024 Post-Election Random Probability Survey v1.0.1 | W27, W28 → W29 |

Check wave dates on the BES panel page before ingesting; only the final 7 days before polling day
are used from a pre-election wave when it carries an interview date.

### Running it

```bash
pip install -e '.[bes]'
python -m tomorrow.sentiment.bes ingest ~/Downloads/bes_rps_2019_1.3.0_dta.zip \
    --id bes-rps-2019-v1.3.0 --election GE2019 --kind f2f --version 1.3.0 \
    --page https://www.britishelectionstudy.com/data-object/2019-british-election-study-post-election-random-probability-survey/
python -m tomorrow.sentiment.bes describe bes-rps-2019-v1.3.0   # shows variables + suggested mapping
# write the mapping into data/sentiment/bes/sources.json ("columns"), then:
python -m tomorrow.sentiment.bes run
```

`run` refuses to start if any registered file is missing or its hash has changed, and refuses any
file whose columns have not been mapped by hand.
