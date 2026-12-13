# The Invisible Vote: predicting support for emerging parties

An experiment in the **Public Sentiment vs Political Behaviour** track (see
[SENTIMENT_VS_BEHAVIOUR.md](SENTIMENT_VS_BEHAVIOUR.md)). It uses that track's rules: only what was
knowable before the cutoff, every number traced to a pinned or dated source, no tuning to outcomes.

**The hypothesis (Reuben, 13 Dec 2026):** Restore Britain is underestimated because the indicators
people rely on do not capture the support that is there. It is split into four parts that can each
be confirmed or refuted:

| Part | Claim | What would confirm it | What would refute it |
|---|---|---|---|
| Undercounted support | voters pick Restore when prompted, but otherwise land in Other or Don't know | Restore higher when named on the first screen, and the extra is new support rather than relabelled Other | no prompt gap, or a gap that only moves votes between Other and Restore |
| Enthusiasm | Restore supporters are more committed than other parties' supporters | higher certainty to vote; pollsters' turnout filters favour Restore | certainty to vote no higher than other parties' |
| Hidden geography | support is concentrated where national averages hide it | regional spread beyond noise; local results above the national share | local results in line with national polls |
| Late conversion | people who might vote Restore come round later | a rising trend, or results beating late polls | flat or falling trend; results matching late polls |

**Cutoff:** 13 December 2026, 19:45 UTC. Code: `src/tomorrow/sentiment/invisible_vote.py`.
Outputs: `data/sentiment/invisible_vote/analysis/`. Frozen forecasts: `ledger/invisible-vote-live.*`.

```bash
python -m tomorrow.sentiment.fetch                                        # PR 3 sources
python -c "from pathlib import Path; from tomorrow.sentiment import fetch; fetch.fetch_all(Path('data/sentiment/invisible_vote'))"
python -m tomorrow.sentiment.invisible_vote                               # analyses
```

## Sources

| Source | Used for | Provenance |
|---|---|---|
| The Times poll tracker, commit `ff06f15` (2026-12-11): pollsters' published tables | every 2024-26 GB poll with Restore where reported; per-pollster prompt audit; BMG and More in Common crosstabs | pinned by commit and SHA-256 in `data/sentiment/sources.json` and `data/sentiment/invisible_vote/sources.json` |
| UK Parliament results (`ukparliament/psephology`, pinned in PR 3) | Makerfield and Holborn by-elections; UKIP, Brexit Party and Reform by-elections 2010-26 | official |
| Democracy Club by-election export (`candidates.democracyclub.org.uk/data/export_csv/`) | every single-seat GB council by-election with a Restore candidate, Aug-Dec 2026, with all candidates' votes (38 contests) | `restore_contests.csv`, `source_tier = democracy_club`; raw export SHA-256 in `data/sentiment/evidence/fetch_log.jsonl` |
| PollCheck council by-election pages | two Scottish STV contests Democracy Club has no votes for (Cumnock, Annandale East) | `source_tier = secondary` |
| Wikipedia (Makerfield, Greater Manchester mayoral) | constituency polls that named Restore, mayoral result | `restore_local_polls.csv`, wikitext SHA-256 per row |
| PollCheck "Restore or Others?", YouGov voter study | checking Reuben's figures; enthusiasm context | `claims_check.csv` |

## Checking the figures in the brief

| Figure | Status | Primary source says |
|---|---|---|
| PollCheck 5.4% (main list) vs 2.8% (second screen) | **partly confirmed** | 4.97% vs 2.83% over 18 weeks, or 5.17% vs 2.80% excluding Opinium's June test and Techne. 2.8% is right; 5.4% does not appear on either PollCheck page. PollCheck itself says the comparison is observational. |
| YouGov: 88% of Restore supporters very favourable to Lowe | **confirmed** | YouGov, 13 July 2026. Fieldwork dates and the number of Restore supporters are not on the page. |
| YouGov: 61% no reservations | **confirmed** | Against 43% for Reform voters and 21-28% for the established parties. |
| Cumnock and New Cumnock 15% | **confirmed, with context** | East Ayrshire council ward by-election, 10 Dec 2026, one seat by STV: Restore 14.9% of first preferences (408 votes), fourth behind Labour 27.0, SNP 24.1, Reform 21.3. Turnout 25%. |
| Pollsters disagree, some show no separate figure | **confirmed** | From pollsters' own tables (UK Decides itself was not reachable from here). |

One classification is disputed between the two audits: The Times tracker puts **Survation** on the
first screen (flagged "probably stale boilerplate; ask Survation"), PollCheck puts it on the second.
Survation is the lowest Restore pollster (about 2%), so this matters. Every prompt result is shown
under both classifications and under "agreed" (Survation left out).

## Findings

### 1. Prompting: a real measurement effect, about 2 points

| Comparison (equal weight per pollster) | Restore | All non-mainstream (Restore + Your Party + Other) | Reform | Reform + Restore |
|---|---|---|---|---|
| First screen: BMG, More in Common, Trajectory | **5.2** | 6.8 | 21.4 | 26.6 |
| Second screen: YouGov, Ipsos (+ Opinium for the totals) | **3.1** | 4.3 | 22.1 | 24.1 |
| Not named: Find Out Now, Freshwater | in Other | 5.2 | 22.1 | 22.1 |
| Gap, first minus second | +2.1 (ratio 1.7) | +2.4 | −0.7 | +2.5 |
| Exact permutation p (one-sided) | 0.10 (smallest possible with 3 v 2) | 0.05 | 0.90 | 0.05 |

Sep 1 to Dec 12 2026. With PollCheck's classification (Survation as second screen) the Restore gap is
2.5 (p = 0.05); with the tracker's (Survation as first screen) it is 1.3 (p = 0.20).

Two within-pollster checks point the same way:

- **When a pollster started naming Restore** (difference in differences against pollsters that never
  did): More in Common's non-mainstream total rose 3.1 points and BMG's 4.2, while Reform moved
  −1.3 and +0.6. YouGov starting to *report* its second-screen Restore figure added only 0.8.
  Trajectory's "Other" had already risen before it named Restore (+0.3).
- **Find Out Now's paired polls** (same panel, same method, only the option list differs, within a
  week of its regular tracker): naming Restore produced 7.0-9.1% for Restore against 6.5-6.9% for
  *all* of "Other" in the tracker. The non-mainstream total rose 2.3-5.7 points and Reform fell
  0-5.0 (mean −2.4). **Three of the four were commissioned by Restore Britain itself** (the tracker
  marks them self-funded; the tables say "Client: Restore Britain"). The one uncommissioned poll
  (21 Feb) shows +2.8 for the non-mainstream total and −2.3 for Reform.

**Reading:** putting Restore on the list adds about 2 to 3 points to "not the big parties" and takes
up to about 2 from Reform. So part of the gap is new support revealed by the prompt and part is
Reform voters choosing Restore when it is offered. These data **cannot say which list is right**,
because neither is a ballot paper. The behaviour test is below.

### 2. Where polls named Restore, they got it right

Constituency polls name every candidate, as a ballot paper does. In both contests where such polls
were published before the vote, they matched Restore's result:

| Contest | Polls | Polls' Restore mean | Result | Polls' Reform error |
|---|---|---|---|---|
| Makerfield by-election, 18 Jun 2026 | 5 (Survation ×2, Opinium, More in Common, Convergent) | 7.0 | 6.8 | **+4.9** (polls 39.4, result 34.5) |
| Greater Manchester mayor, 30 Jul 2026 | 3 (Find Out Now, YouGov, More in Common) | 8.0 | 8.7 | −0.3 |

Two contests are not a test of anything on their own, but neither shows support hidden from a poll
that names the party. The miss in Makerfield was Reform being overstated, which is the pattern of
earlier challengers (finding 5).

### 3. Enthusiasm: committed, but not more likely to vote

- YouGov: 61% of Restore voters have no reservations about their choice (Reform 43%). Confirmed.
- **BMG certainty to vote (10/10), four polls that name Restore:** Restore 62.9% (n = 229),
  Reform 66.2%, all other parties 64.2%. Ratio to other parties 0.98, to Reform 0.95. Per poll it
  swings from 35% to 74%, so the sample is small.
- **More in Common's own turnout and don't-know adjustments** (headline share ÷ raw first-question
  share, relative to all parties, 16 polls): Restore 0.83, Reform 1.01. The pollster's turnout model
  *shrinks* Restore relative to everyone else.

Attachment to the party is high; turnout propensity is not. The enthusiasm-adjusted forecasts use a
factor of **0.90** (geometric mean of 0.98 and 0.83), which lowers Restore.

### 4. Geography: concentrated, and stronger where it chooses to stand

- **BMG headline crosstabs, pooled over 4 polls:** Restore highest in East of England 9.8,
  Scotland 8.0, North East 7.4, West Midlands 7.2; lowest London 2.5, Wales 3.3, North West 3.7.
  Heterogeneity χ² = 48 on 10 df (overstated, because BMG's design effect is ignored). In
  **Scotland Restore is 36% of the Reform + Restore vote**, against 11-26% everywhere else, which fits
  Cumnock (Restore 14.9 with Reform only 21.3).
- **Council by-elections where Restore stood:** mean **7.3%** over the last 12 weeks (37 contests,
  median 6.4), against a national first-screen average of 5.3 and second-screen 3.2 on the same dates
  (about 1.4× and 2.3×). It is **not rising**: 7.0% in 26 Aug-10 Nov (12 contests; PollCheck's own
  aggregate is 7.0% over 13) and 7.6% in 11 Nov-12 Dec (26 contests, median down from 6.8 to 5.6) as
  Restore stands in more, less favourable wards. Best: Huncoat (Hyndburn) 28%, Shard End (Birmingham)
  18%, Cumnock 15%; worst: Bryn (Conwy) 2.2%, Caversham Heights (Reading) 2.6%.
- **Correction (v1.1).** The first version of this record (8.8%, "rising to 9.7%") was read from
  PollCheck's weekly pages through a summarising web reader. It dropped many low Restore results and
  inflated one (Castle Bromwich, a 3-seat contest, read as 9% where the true average is 3.6%). The
  record is now rebuilt from Democracy Club's complete export. The Q1 geographic and combined forecasts
  were re-issued as v1.1; the v1.0 forecasts stay in the ledger and will be scored too.
- **Westminster:** Makerfield 6.8% (2.1× the national second-screen level then), Holborn and St
  Pancras 2.5% (0.4× the first-screen level). Greater Manchester mayor 8.7%.

These local figures are selected: the party chooses where to stand, and council by-elections have
about 25% turnout. That is why the backtest matters.

### 5. Backtest: UKIP, the Brexit Party and Reform UK

**General elections: polls overstated the challenger, not understated it.**

| Election | Party | Final-week poll average | Result (GB) | Poll error | Seats stood | Its by-elections in the prior 2 years: median ratio to national polls |
|---|---|---|---|---|---|---|
| 2015 | UKIP | 12.8 | 12.9 | −0.1 | 614 / 632 | **2.48×** |
| 2017 | UKIP | 4.5 | 1.9 | +2.6 | 378 | 1.01× |
| 2019 | Brexit Party | 3.1 | 2.1 | +1.0 | 275 | 0.79× |
| 2024 | Reform UK | 16.4 | 14.7 | +1.75 | 609 | 0.65× |

UKIP ran at two and a half times its national poll share in by-elections before 2015, and the
national polls were still right about its general election vote. By-election strength did not
reveal a hidden national vote for any predecessor.

**By-elections (55 where the challenger stood, 2010-26, scored chronologically, no leakage):**

| Forecast of the challenger's by-election share | MAE (points) | Mean error |
|---|---|---|
| Conventional: its national poll share | 7.03 | −2.5 (too low) |
| Geographic: national share × median ratio of all earlier by-elections | 6.99 | −0.9 |
| Combined (precision-weighted) | 6.84 | −1.8 |
| Uniform swing from its last general election result (35 seats where it stood before) | 5.75 | +1.0 |

The challenger's median by-election share is 0.84× its national poll share (UKIP 1.42×, Reform
0.60×), but the spread is huge (SD of the log ratio 0.80) and the mean is pulled up by defections and
celebrity candidates (Clacton, Rochester, Runcorn). Local history beats national polls; nothing here
says national polls hide a challenger.

**What cannot be backtested yet:** prompt effects (no historical prompt metadata; pre-2024 polls have
no mode or option list in this dataset) and enthusiasm (needs BES validated turnout, which the
sibling BES thread is adding).

### 6. Late conversion: no sign yet

First-screen pollsters' Restore share drifted down slightly from September to December
(−0.15 points a month). This is frozen as a check for March 2027.

### Verdict at the cutoff

| Part | Verdict on present evidence |
|---|---|
| Undercounted support | **Partly supported as a measurement effect.** Polls that hide Restore show about 2 points less. But where a poll named Restore the way a ballot does, it matched the result. |
| Enthusiasm | **Not supported for turnout.** Supporters are attached, not more likely to vote. |
| Hidden geography | **Supported.** Real regional concentration (Scotland, East of England) and local results well above national polls where it stands. Predecessors show this is normal and did not signal a national polling miss. |
| Late conversion | **No evidence yet.** Frozen for March 2027. |

## The case study: Restore Britain

Recorded 13 December 2026, before any of the events below.

**What we expect.** In council by-elections in Q1 2027, about **7.0%** where it stands (80% interval
4.3-11.3; v1.1, revised from 8.4 after the council record was corrected). At the next Westminster by-election it contests, about **4.8%** (80% interval 1.8-12.6),
because a Westminster seat is not chosen the way a council ward is and Holborn shows the downside.
First-screen polls around **4.9%** in March 2027, and a first-screen/second-screen gap still at least
1.5 points (72%).

**Why conventional polling might miss it.** Half the pollsters (YouGov, Ipsos, Opinium and possibly
Survation) only show Restore after "another party"; Find Out Now, Freshwater and Deltapoll do not show
it at all. A poll-of-polls mixes them, so it sits between the two levels. National averages also hide
a vote that is concentrated in Scotland and the East of England and in the wards Restore picks.

**What would prove us wrong.**

- *The hidden-vote hypothesis is right* if Restore beats the constituency polls that name it by more
  than 3 points in a Westminster by-election, or if the council mean comes in at 13% or above (the
  v1.1 combined forecast gives that 5%).
- *The measurement story is right and nothing is hidden* if pollsters that move Restore to the first
  screen jump by about 2 points while results keep matching named-candidate polls.
- *We are too generous* if the council mean falls below 6% (v1.1 combined: 34%) as Restore stands in more,
  less favourable wards, or the Westminster share is below 3% (combined: 27%).
- *Enthusiasm matters after all* if BES validated-vote data show Restore identifiers turning out more
  than others.

**Which measurement failed?** The forecasts are frozen as five competing models so that, when they
resolve, the scores say which information helped: the national polls (conventional), the prompt
correction, the turnout correction, or the local results.

## Frozen forecasts

Issued 2026-12-13 19:46:41 UTC to a live-mode ledger (`ledger/invisible-vote-live.sqlite`, export
`ledger/invisible-vote-live.jsonl`). Immutable: any change is a new version. Full resolution criteria
are in the ledger and in `QUESTIONS` in the code.

**Q1. Restore's mean share in GB council by-elections it contests, 1 Jan-31 Mar 2027**
(PollCheck pages; annulled if fewer than 5 contests).

| Model | Median | 80% interval | <4 | 4-6 | 6-8 | 8-10 | 10-13 | ≥13 |
|---|---|---|---|---|---|---|---|---|
| conventional | 3.8 | 1.6-9.1 | .53 | .22 | .11 | .06 | .04 | .04 |
| prompt-adjusted | 4.9 | 2.0-11.7 | .39 | .23 | .15 | .09 | .07 | .08 |
| enthusiasm-adjusted | 4.4 | 1.8-10.6 | .44 | .23 | .13 | .08 | .06 | .06 |
| geographic (v1.0, superseded) | 8.8 | 5.5-14.1 | .02 | .13 | .25 | .24 | .22 | .15 |
| combined (v1.0, superseded) | 8.4 | 5.3-13.5 | .02 | .16 | .27 | .24 | .20 | .12 |
| **geographic v1.1** | 7.3 | 4.5-11.8 | .06 | .25 | .29 | .20 | .14 | .06 |
| **combined v1.1** | 7.0 | 4.3-11.3 | .07 | .27 | .30 | .19 | .12 | .05 |

v1.1 was issued 2026-12-13 20:12:26 UTC, after the council record was rebuilt from Democracy Club
(see the correction under finding 4). Both versions stay in the ledger and both will be scored, so the
cost of the error is on the record. At resolution, read PollCheck's pages directly (not through a
summariser) and cross-check every contest against Democracy Club.

**Q2. Restore's share at the next Westminster by-election it contests, by 31 Dec 2027**
(official result; annulled if none).

| Model | Median | 80% interval | <3 | 3-6 | 6-10 | 10-15 | ≥15 |
|---|---|---|---|---|---|---|---|
| conventional | 3.8 | 1.2-12.5 | .40 | .29 | .16 | .08 | .07 |
| prompt-adjusted | 4.9 | 1.5-16.1 | .30 | .29 | .19 | .11 | .11 |
| enthusiasm-adjusted | 4.4 | 1.3-14.5 | .34 | .29 | .18 | .10 | .09 |
| geographic | 5.3 | 1.5-18.7 | .28 | .27 | .19 | .11 | .15 |
| combined | 4.8 | 1.8-12.6 | .27 | .35 | .22 | .10 | .07 |

**Q3. First-screen pollsters' Restore average, March 2027** (late-conversion check): persistence
4.9 (P ≥ 6: 25%); trend model 4.4 (P ≥ 6: 16%).

**Q4. First-screen minus second-screen gap still ≥ 1.5 points in March 2027:** 72% yes.

### How the variants are built

- **National levels** are equal-weight pollster means over the last 8 weeks (every monthly pollster
  appears at least once): all pollsters reporting Restore 3.8; first screen 4.9; second screen 3.1.
- **Conventional** = the national level of all reporting pollsters. **Prompt-adjusted** = first-screen
  pollsters only. **Enthusiasm-adjusted** = first-screen × 0.90.
- **Geographic** = Restore's own results: the mean of its last 12 weeks of council by-elections (Q1),
  or the geometric mean of Makerfield, Holborn and Greater Manchester (Q2).
- **Combined** = precision-weighted mix, in logs, of the poll family and the geographic estimate. The
  three poll variants reuse the same polls, so the poll family counts **once** (the
  enthusiasm-adjusted member). Future national movement affects both, so it is added once after
  weighting instead of being averaged away (PR 3 found ten correlated polls are worth about 1.3).
- **Uncertainty** comes from the backtest, not from judgement: translating a national share into an
  average over many local contests has a log-SD of 0.59 (spread of earlier challengers' half-yearly
  by-election ratios); a single seat 0.80; national movement over three months 0.34 (2012-26
  challenger poll averages).

## The controlled experiment worth commissioning

The cleanest test of the prompt effect is a split-sample survey: one fieldwork period, one panel,
respondents randomly assigned to (a) Restore on the first screen in a random position, (b) Restore only
after "another party", (c) Restore not named. About 3,000 per arm gives 80% power to detect a 1.5-point difference in
Restore's share. Recording past vote and certainty to vote in all arms would show where the extra
comes from (Reform, don't know, non-voters). It still measures stated preference only; the ledger
questions above are what test it against votes.

## Gaps and next steps

- Lesson from the v1.1 correction: a summarising web reader is not a data source. Tables are now
  taken from complete exports (Democracy Club) with a SHA-256 per download.
- Constituency polls for earlier challengers' by-elections would let finding 2 be backtested; the
  PR 3 thread is adding Wikipedia by-election polls.
- BES validated vote (sibling thread) can test the enthusiasm claim for UKIP and Reform.
- May 2027 local elections: once nominations close (April 2027), add a question on Restore's share
  in the wards it contests.
