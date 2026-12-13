# The political evidence model: polls as one sensor among several

Part of the **Public Sentiment vs Political Behaviour** track. It follows on from
[INVISIBLE_VOTE.md](INVISIBLE_VOTE.md) and answers Reuben's reframing of 13 December 2026:

> What evidence of political support exists outside the conventional polling measurement process, and
> how does it develop into observable electoral behaviour?

The broader hypothesis under test: **conventional polling under-observes emerging political support,
and we can say under what conditions.** Five cases, analysed separately rather than as one pattern:
UKIP after the referendum (Jul 2016-Jan 2019), the Brexit Party (Feb 2019-Dec 2020), Reform UK from
its relaunch to GE2024 (Jan 2021-Jul 2024), Reform UK after GE2024 (Aug 2024-Dec 2026) and Restore
Britain (Feb-Dec 2026).

Code: `src/tomorrow/sentiment/evidence.py` (model and analysis), `evidence_fetch.py` (collection).
Data: `data/sentiment/evidence/`. Run:

```bash
python -m tomorrow.sentiment.evidence_fetch      # snapshots live APIs (slow: GDELT and Wikimedia throttle)
python -m tomorrow.sentiment.evidence            # observations -> interpretations
```

## Design

**Observations are kept apart from interpretations.**

- *Observations* (`observations.csv`): one row per entity, month and sensor, holding only what a source
  reported, with the source named. Raw responses are kept under `raw/` with a SHA-256 and retrieval time
  per download in `fetch_log.jsonl`. Live APIs change, so a re-fetch adds a snapshot and never replaces
  the one an analysis used. (The Democracy Club export, 3.4 MB, is git-ignored; its hash is logged.)
- *Interpretations* (`analysis/`): co-movement, lead/lag, incremental value and visibility. They can be
  rerun or replaced without touching the observations.

**Every sensor is described the same way** (`SENSORS` in the code, `sensors.json`): what it measures,
which population it covers, what it misses, and which underlying **drivers** move it. Sensors that share
a driver are not independent confirmations. Search, news and social media mostly move with one driver,
national attention, so a spike in all three is one event, not three.

**Every claim is tested on outcomes.** A sensor earns a place only if adding it lowers the error of
predictions about real votes that the model had not seen.

## The sensors, and which ones are reachable

| Sensor | Measures | Population | Misses | Drivers | Source and coverage |
|---|---|---|---|---|---|
| `national_poll` | stated vote intention when asked by a pollster (prompted list) | online panel members (mostly), weighted to GB adults; turnout-filtered | people outside panels; parties not on the first screen; weak or unstable preferences; people unwilling to name a party | stated preference, national attention | PR 3 dataset (Wikipedia scrapes to 2024; The Times tracker 2024-26), 1992-2026 toplines; prompt metadata only 2024-26 |
| `constituency_poll` | stated vote intention with every local candidate named | a few hundred respondents in one seat | most contests (only high-profile by-elections are polled); small samples | stated preference, local campaign | Wikipedia by-election pages, about 20 by-elections 2010-26 |
| `news_volume` | how often UK online news mentions the party | UK news outlets in GDELT's crawl | tone (praise and attack count the same); TV, radio, print-only; social media; names GDELT cannot search | national attention, news events | GDELT DOC 2.0 API, 2017-2026 |
| `wiki_pageviews` | people looking the party up (a proxy for search interest) | English Wikipedia readers worldwide, not only UK voters | people who search elsewhere or never look anything up; curiosity is not support | national attention, news events, curiosity | Wikimedia pageviews API, July 2015-Nov 2026 |
| `candidates` | organisation: whether the party finds a candidate | every GB council by-election in Democracy Club | paper candidates (a name on a ballot is not a campaign); main elections | organisation, strategy | Democracy Club export, 2016-2026 |
| `council_by_election_share` | actual votes where the party stood | voters in contested wards (turnout about 25-30%) | wards the party skipped (selection); low, unrepresentative turnout | votes, organisation, local campaign, strategy | Democracy Club export (votes for every candidate), 2016-2026 |
| `westminster_result` | actual votes at general and parliamentary by-elections | voters | rare; candidate effects | votes | UK Parliament results (pinned), 2010-2026 |

**Not reachable from here**, recorded in the registry so the gap stays visible:

| Sensor Reuben listed | Why not |
|---|---|
| Unprompted recognition | No pollster in The Times tracker publishes an unprompted vote question. Pollsters ask unprompted "most important issue", not unprompted party choice. It would need a commissioned question. |
| Search (Google Trends) | No official API, and it blocks automated access. Wikipedia pageviews stand in. |
| Social media | X's API is paid; Reddit and Bluesky are not on the allowed hosts. Even with access, volume measures loudness, not prevalence. |
| Donations | `search.electoralcommission.org.uk` is allowed in the environment but its Cloudflare challenge refuses automated clients (HTTP 403). The quarterly reports could be downloaded by hand and added. |
| Volunteering and membership | No public series. Party membership claims are self-reported and unaudited. |

Two collection problems worth knowing:

- **GDELT cannot search "Reform UK".** It drops two-letter words, so the phrase matched 3 UK articles in
  June 2024, the month of the general election campaign. The broken snapshots are kept; Reform is
  measured with the phrase "Reform party" (1,365 UK articles that month), summed with "Brexit Party".
- **Both GDELT and Wikimedia throttle this machine hard** (one success every few minutes at worst), and
  Python's HTTP client stalled behind the sandbox proxy where curl got through, so fetching uses curl.

## Results

**Short version.** Across the five cases, no sensor outside polls and past local results improved
predictions of real votes. Attention sensors (news and pageviews) are one signal, not two. Restore does
look different from its predecessors: per poll point it gets less news than UKIP or the Brexit Party did
and is looked up about four times as often. That fits Reuben's "outside the mainstream news" picture,
but nothing yet shows that this attention turns into votes the polls miss.

### 1. Independence: news and pageviews are one signal

Spearman correlation of month-on-month changes (`analysis/co_movement.csv`):

| Case | News vs pageviews | Polls vs news | Polls vs pageviews |
|---|---|---|---|
| UKIP after the referendum | **0.58** (24 months) | −0.03 | −0.26 |
| Brexit Party | **0.73** (23) | 0.33 | 0.25 |
| Reform, emergence to GE2024 | **0.61** (43) | 0.15 | −0.02 |
| Reform after GE2024 | 0.29 (28) | −0.17 | **0.42** |
| Restore Britain | 0.49 (10) | −0.88 (8 months) | −0.21 |

Bold = beyond the 95% noise band. News and pageviews move together in every case with enough months, so
they count as one "attention" observation. Attention mostly does not move with the polls. Restore's
−0.88 rests on 8 months: its two news peaks (launch in February, the Makerfield by-election in June)
were months of flat or falling polls. 115 correlations were computed and 17 passed the 95% band, against
about 6 expected by chance, so single results should be read with care; the news-pageviews link is the
one that repeats.

### 2. Lead and lag: attention sometimes runs a month ahead of the polls

Correlation of a change in the sensor with the change in polls *k* months later (`analysis/lead_lag.csv`):

- Pageviews led the polls by one month for the **Brexit Party** (0.47) and **Reform before GE2024**
  (0.33). Pooled over all cases the one-month lead is 0.21.
- For **Restore** the sign is reversed (−0.83, 8 months): spikes in attention were followed by polls
  going down, not up.
- Candidate recruitment led the polls by a month in the pooled data (0.26), driven by Reform.

### 3. Incremental value: does a sensor improve predictions of real votes?

Each council by-election where the party stood is predicted from what was known the month before,
fitted only on earlier contests and scored half-year by half-year (`analysis/incremental_predictions.csv`).
The figures are mean absolute errors in points; lower is better. Every row in a column is scored on the
same contests.

| Information used | UKIP (35) | Reform to GE2024 (45) | Reform after GE2024 (581) | Restore (35) |
|---|---|---|---|---|
| National poll share, as is | **2.82** | 3.21 | **9.86** | 3.57 |
| Polls, fitted | 2.92 | 3.43 | 10.89 | 3.50 |
| Party's own recent local results | 2.88 | 3.59 | 10.79 | **3.09** |
| Polls + local results | 3.46 | 3.15 | 10.00 | 3.28 |
| + organisation (candidate rate) | 2.99 | 3.33 | 9.96 | 3.57 |
| + attention (news, pageviews) | 4.19 | **3.08** | 10.12 | 3.60 |
| Everything | 3.44 | 3.30 | 10.07 | 3.71 |

The Brexit Party stood in only 3 single-seat council by-elections, so it cannot be scored here.

- **Attention adds nothing reliable.** It helps Reform before GE2024 by 0.07 points and makes UKIP and
  Restore worse.
- **Organisation adds nothing reliable** either; its sign changes from case to case.
- **For Restore, its own local record is the best guide** (3.09 against 3.57 for the national poll).
  This is why the Invisible Vote's geographic variant leans on it.
- Most of the error is contest-to-contest variety (candidates, wards, turnout) that no national sensor
  sees. After GE2024 Reform's errors are about 10 points whatever is used.

### 4. Visibility at the same poll level

Months in which each party polled between 2% and 8% nationally (`analysis/visibility.csv`):

| Case | Months | Mean poll | News per poll point | Pageviews per poll point | Share of council by-elections contested, per poll point | Local result ÷ national poll |
|---|---|---|---|---|---|---|
| UKIP after the referendum | 21 | 4.1 | 1,155 | 12,000 | 9.1 | 1.5 |
| Brexit Party | 10 | 2.9 | 1,934 | 13,000 | 0.7 | n/a |
| Reform, emergence to GE2024 | 35 | 4.1 | 259* | 11,500 | 2.4 | 0.7 |
| Restore Britain | 10 | 3.8 | **497** | **47,000** | 11.2 | 2.0 (4 months) |

\* Reform's news figure is too low to compare: it uses the phrase "Reform party" because GDELT cannot
search "Reform UK". UKIP, the Brexit Party and Restore all have distinctive names.

- **Restore gets less news per poll point**: about 40% of UKIP's and 25% of the Brexit Party's. The
  phrase "Restore Britain" also picks up ordinary uses of the words, so the true gap is, if anything,
  bigger. This supports Reuben's observation.
- **Restore is looked up far more**: about 4 times as many Wikipedia views per poll point as any
  predecessor. Some of this is international interest (the page is English Wikipedia worldwide).
- **Restore is organised**: it has candidates in 70-80% of council by-elections held or scheduled in November and December 2026,
  and its average held at about 7% as it went from a few chosen wards to most contests. For UKIP, more
  candidates went with lower average shares (−0.58), so holding steady while expanding is worth watching.

## The broader hypothesis: when do polls under-observe emerging support?

| Condition | Evidence | Verdict |
|---|---|---|
| National vote at general elections | Polls overstated UKIP (2017), the Brexit Party (2019) and Reform (2024), and were right about UKIP in 2015 (PR 3 and the Invisible Vote backtest) | **Not seen.** No case of hidden national support. |
| Party left off the first screen of the poll | Restore 2 points lower with pollsters that list it only after "another party" | **Seen.** A design effect, and it can be fixed by the pollster. |
| Places the party chooses to fight | Local results 1.5× national polls for UKIP and 2× for Restore, but 0.7× for Reform before GE2024; UKIP's 2.5× by-election ratio before 2015 did not carry into its national result | **Seen, but it is selection**, not hidden voters. |
| Attention outside the mainstream news | Restore has this pattern (low news, very high look-ups); attention has not predicted votes in any case | **Untested for Restore.** Its first real tests are the Q1 2027 council results and the next Westminster by-election, already in the ledger. |

The two polling-underestimation questions Reuben asked to hold back were not frozen.

## What would change this

- **Donations** (Electoral Commission quarterly returns) are the most important missing organisational
  sensor. They need a manual download, or the Cloudflare block lifted.
- **An unprompted vote-intention question** would test unprompted recognition directly. It needs a
  commissioned poll.
- **BES panel** data (sibling thread) would show whether people who look parties up or follow them online
  later vote for them.
- Re-run the incremental test after the Q1 2027 council by-elections, when Restore has 70 or more
  contests instead of 35.
