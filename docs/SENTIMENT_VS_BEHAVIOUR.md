# Public Sentiment vs Political Behaviour

A research track of its own. It is **not** part of the Commons division experiments, and nothing
here borrows their Brier scores. Those experiments predict what MPs do in the division lobbies; this
track asks what happens when measured public sentiment disagrees with what voters then do.

## The question

When public sentiment disagrees with how people actually vote, which of these are we observing?

| Explanation | What it would look like | Test that can separate it |
|---|---|---|
| **Sampling / coverage bias** | the people measured are not the electorate | errors shared across pollsters and constant over the campaign; concentrated in particular groups or places |
| **Measurement bias** | stated preference ≠ firm intention (wording, social desirability, don't-knows) | stated vote vs validated vote for the *same* respondents (needs BES) |
| **Expression bias** | online volume measures loudness, not prevalence | online sentiment vs representative polls on the same question (not yet collected) |
| **Timing** | opinion moved between poll and vote | trend inside the final weeks; error of polls by distance from polling day |
| **Behavioural gap / translation** | preference doesn't become a vote (abstention, tactical voting, local factors) | turnout-linked errors; constituency and by-election deviations from national swing |
| **Insufficient data** | the signal is real but too noisy | is the error larger than sampling plus house-effect noise? |

The first deliverable answers the parts these data can answer and says plainly which parts they cannot.

## Rules for this track

1. **Only what was knowable before the vote.** A poll counts for an election only if its fieldwork
   ended before polling day and it was published by polling day. Where the source gives no
   publication date, the dataset says `published_basis = assumed:fieldwork_end+1` rather than
   inventing one. Polls with no publication date at all are never treated as knowable.
2. **Every number traces to a pinned source.** `data/sentiment/sources.json` lists each upstream file
   with a git-commit-pinned URL and SHA-256. `fetch.py` refuses a file whose hash differs.
   `fetch_log.jsonl` is append-only and records when each file was retrieved. Each derived row
   carries `source_id` and `source_row`.
3. **Official results where they exist, flagged otherwise.** 2010–2024 general election and all
   2010–2026 by-election results come from the UK Parliament's own results repository (House of
   Commons Library returns). 1992–2005 national results are the rows printed in Wikipedia's poll
   tables and are marked `tier = secondary`, with their GB/UK base unverified.
4. **Fixed methods, no tuning.** The final-week window (7 days), trend window (28 days) and
   by-election window (14 days, with 21 and 28 as sensitivity checks) were set before looking at
   results. Nothing is fitted to outcomes, so there is no holdout to leak into.
5. **No headline number without its decomposition.**

## The dataset (`data/sentiment/`)

| File | Rows | What it is |
|---|---|---|
| `polls.csv` | 7,677 | national voting-intention polls, 1992–2026, one row per poll: pollster (and canonical `pollster_id`), client, fieldwork dates, publication date and its basis, sample size, population, mode, headline method, shares, source |
| `results_national.csv` | 9 | GB shares per general election 1992–2024 |
| `results_constituency.csv` | 3,966 | every GB+NI constituency result for GE2010–GE2024, notional 2019 on 2024 boundaries, and 66 by-elections, with electorate, valid votes and turnout |
| `elections.csv` | 75 | 9 general elections and 66 by-elections (with writ dates) |
| `wiki_by_election_polls.csv` | 42 | constituency polls for 17 by-elections, read from each by-election's Wikipedia page and pinned to the revision read (`revision_id`); named-candidate scenarios flagged `scenario = hypothetical` |
| `wiki_ge_final_week_polls.csv` | 98 | final-week national polls for 2015–2024 read directly from Wikipedia, used to check the scrapes |
| `wiki_pages.jsonl` | 66 | append-only log of every Wikipedia page read: title, revision, time, hash of the extracted rows |
| `sources.json`, `fetch_log.jsonl` | | provenance |
| `analysis/` | | outputs of `analysis.py` |

Parties are `CON, LAB, LD, POPR, GRN, SNP, PC, OTH`. `POPR` is the populist-right challenger of the
day: UKIP to 2017, the Brexit Party in 2019, Reform UK from 2021. In 2019 UKIP counts as `OTH`.

Pollsters that renamed or merged keep one `pollster_id` (MORI/Ipsos MORI/Ipsos → `ipsos`;
ComRes/Savanta ComRes/Savanta → `savanta`; TNS/TNS BMRB/Kantar/Verian → `kantar`). MRPs are kept
but flagged `poll_type = mrp` and left out of the analysis.

Known gaps, all recorded in the data rather than filled in:

- **Method metadata is missing before 2024.** Wikipedia's tables do not carry mode, weighting or
  turnout model, so historical polls have `mode = unknown`. Only the 504 post-2024 polls (read from
  pollsters' own tables by The Times tracker) have mode and headline method.
- **Publication dates are assumed for 7,173 polls.** Of the 504 post-2024 polls with real dates,
  72 have none and 93 were published more than 30 days after fieldwork (tables back-filled later).
  Both are excluded from anything that needs knowability.
- **890 polls have no sample size** (all of 1992 and 1997). The analysis uses the median known size
  for that election, or 1,000, and says so.
- **Constituency polls exist for only 17 of 66 by-elections**, mostly from 2013 on. Wikipedia gives
  no publication dates for them, so these are assumed too, and a poll added to a page after the
  vote cannot be told apart from one that was public at the time.
- No BES respondent data, demographics or online sentiment yet. See *What is blocked* below.

Rebuild everything:

```bash
python -m tomorrow.sentiment.fetch      # download pinned sources, verify SHA-256
python -m tomorrow.sentiment.build      # normalise into data/sentiment/*.csv
python -m tomorrow.sentiment.wikipedia  # optional (pip install .[wikipedia]): by-election polls
python -m tomorrow.sentiment.analysis   # write data/sentiment/analysis/
```

## The analyses

1. **General election decomposition** (`ge_decomposition.csv`). For each election and party, take
   each pollster's last knowable poll in the final 7 days. The average's error is split into
   - a **timing** part: the late movement the polls themselves were already showing (pooled
     within-pollster trend over the final 28 days, projected to polling day), and
   - a **residual systematic** part, which is everything else: measurement, coverage, turnout
     translation, and any late swing after the last fieldwork. National toplines cannot split
     this part further.

   The residual is compared with the noise one would expect from sampling plus between-pollster
   house effects (`residual_z`), and each poll is checked against its own nominal 95% margin.
2. **Pollster error correlation** (`analysis.json`). For pollsters present in at least 4 elections,
   the pairwise correlation of their final-poll errors over election × party, the same after
   removing the all-pollster average (house effects only), and the effective number of
   independent pollsters `k / (1 + (k−1)ρ)`.
3. **Constituency translation**. Apply uniform national swing to the previous result twice: once
   with the polled swing and once with the true swing. The difference is the national poll error;
   what is left is local variation in how national sentiment became votes. Reported by region and
   against turnout change.
4. **By-election translation** (`by_election_translation.csv`). For 61 GB by-elections, compare
   "history only" (the constituency's last general election result) with uniform and proportional
   swing from national polls in the 14 days before. Measures whether national sentiment says
   anything about local behaviour, how much the governing party underperforms it, and whether that
   tracks the fall in turnout.
5. **Constituency polls** (`by_election_constituency_polls.csv`). For the 15 by-elections with a
   standard constituency poll in the final 28 days, compare that poll (last per pollster, averaged)
   with the national-swing projection and with history alone, on the same party cases.

## First findings (dataset built 2026-12-13)

Signs: positive error = polls overstated the party. Lead = Con minus Lab.

**Polls overstate Labour and understate the Conservatives, and this is not noise.** The final-week
pollster average understated the Conservatives in 8 of 9 elections and overstated Labour in 7 of 9.
The Con–Lab lead error was −8.7 (1992), −3.5 (1997†), −5.2 (2001†), −2.7 (2005), +0.8 (2010),
−5.9 (2015), +4.4 (2017), −2.0 (2019) and −7.2 (2024). († results possibly on a UK rather than GB
base, which would inflate these by about a point.) In 7 of 9 elections the residual lead error is
more than two standard errors from zero after allowing for sampling and house effects, so
"insufficient data" does not explain it. Only 43% of individual final polls (162 of 378
poll × party checks) landed inside their own nominal 95% margin.

**Timing explains very little.** The late trend visible in the polls accounts for at most 0.9
points of any error, and usually under 0.5. Movement after the last fieldwork cannot be ruled out
from these data, but the polls were not catching a shift in progress.

**Pollsters' errors are highly correlated.** Among the 8 pollsters in at least 4 elections, the
mean pairwise correlation of final-poll errors is 0.74. Ten such polls are worth about **1.3**
independent measurements. The RMSE of a single final poll is 3.0 points; the RMSE of the pollster
average is 2.5, against 1.0 if their errors were independent. Once the shared error is removed,
house effects are uncorrelated (mean −0.05), so the problem is a common error, not pairs of
pollsters copying each other.

**Constituency misses are mostly local, not national.** Even with the true national swing, uniform
swing misses constituency shares by 4–10 points RMSE. The national poll error is under 10% of the
constituency-level error in most election × party cases. Exceptions are the big national misses:
Con 2015 (48%), Lab 2017 (56%), UKIP 2017 (22%), Con 2024 (18%) and Lab 2024 (13%). The largest regional deviations
are Scotland (Labour −19 points against swing in 2015, +15 in 2024) and London. Turnout change and
local deviation are correlated (e.g. Labour 2017 r = +0.43, Conservatives 2017 r = −0.50), which is
consistent with differential turnout but is ecological and does not establish it.

**By-elections: national sentiment helps, but it does not tell the whole story.** Across 61 GB
by-elections from 2010 to 2026, applying the national polling swing to the previous result cuts
the mean absolute error from 9.3 points to 6.9 (better in 42 of 61). National swing explains 29% of
the variance in local party change, with a slope of 0.9. The governing party does 4.9 points worse
than national polling implies. Turnout falls by an average of 24 points, but the size of the fall
is not related to the governing party's underperformance (r = 0.02). So "the people who would
have backed the government stayed at home" is not supported in this simple form. These results
change by less than 0.2 points with 21- or 28-day poll windows.

**Local measurement beats translated national sentiment.** Across 15 by-elections with constituency
polls (59 party comparisons), the constituency polls missed by 3.4 points on average. On the same
cases, national swing missed by 7.1 and the previous result by 10.6. So in by-elections most of
the gap between national sentiment and local votes is translation (local candidates, campaigns,
tactical voting), and polling the right population closes much of it. Constituency polls are
commissioned for unusual contests, so these 15 are not a random sample of by-elections. The larger single misses
look like late or local movement. In Batley and Spen 2021 the only poll, taken two weeks out, put
"others" at 8%. On the day George Galloway (Workers Party) alone won 21.9%, and the poll had
overstated the Conservatives by 12.6 points. In Uxbridge 2023 the only poll
was taken two weeks out (Con −12.2). In Gorton and Denton 2026, the Greens were understated by 10
points. The governing party was understated by 1.8 points on average, and the populist right
overstated by 1.4 (13 cases), but both samples are small.

**The scrapes match the source.** For 2015, 2017, 2019 and 2024, all 98 final-week national polls
read directly from Wikipedia (pinned revisions) match the third-party scrape used here: same
pollster, same fieldwork end date, same Con and Lab figures, with none missing on either side.

### What these results can and cannot say

- They establish a **persistent, shared, directional** polling error that is not sampling noise
  and not late movement visible in the polls. In the framework above, that leaves sampling or
  coverage, measurement, or turnout translation.
- National toplines **cannot** tell these three apart, and no amount of extra topline polls would
  help, because ten more polls with the same error are worth about one. Separating them needs
  respondent-level data with validated turnout: the British Election Study post-election
  face-to-face survey and its vote validation. That is the next step.
- Expression bias (online sentiment) is untested; no historical online dataset with a known
  collection method has been assembled yet.

## What is blocked, and the domains that would unblock it

Reuben added these hosts to the environment on 2026-12-13. They take effect only in new sessions:
in the session that built this, Wikipedia, the BPC and Nomis became reachable, but the BES host was
still refused, and the Commons Library site answered 403 itself. The BES step runs in a fresh session.

| Domain | Unlocks |
|---|---|
| `www.britishelectionstudy.com` | BES face-to-face and internet panel data with validated turnout: separates measurement, coverage and turnout translation |
| `en.wikipedia.org` | by-election constituency polls; original poll tables, so the third-party scrapes can be checked against the source |
| `www.britishpollingcouncil.org` | historical pollster methodology disclosures (mode, weighting, turnout model) |
| `commonslibrary.parliament.uk`, `researchbriefings.files.parliament.uk` | official 1918–2019 results, replacing the secondary 1992–2005 national figures |
| `www.nomisweb.co.uk` | Census constituency demographics for coverage tests |

## Experiments in this track

- **[The Invisible Vote](INVISIBLE_VOTE.md)** (13 Dec 2026): is support for an emerging party
  (Restore Britain) hidden from conventional indicators? Prompt-visibility comparison, enthusiasm,
  geography, a backtest on UKIP, the Brexit Party and Reform UK, and five competing forecast variants
  frozen in a live ledger (`ledger/invisible-vote-live.*`).
- **[The political evidence model](EVIDENCE_MODEL.md)** (13 Dec 2026): polls as one sensor among
  several. A sensor registry (what each source measures, who it covers, what it misses, what drives it),
  observations kept apart from interpretations, and tests of independence, lead/lag and incremental
  predictive value across UKIP, the Brexit Party, Reform and Restore, case by case.
