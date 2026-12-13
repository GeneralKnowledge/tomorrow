# Source reliability experiment

**Question.** Can what sources say before an event be trusted, and does it improve forecasts? This
experiment starts with the Commons. It logs what MPs say in debate about how they, their party or the
Government will vote. Then it scores each claim against the recorded division. The experiment is built so that
the record decides. It does not assume that sources are honest or dishonest.

**Code.**

- `tomorrow.parliament.hansard` reads debate text and attributes speeches to MPs.
- `tomorrow.parliament.claims` extracts claims and checks them against votes.
- `tomorrow.parliament.source_reliability` runs the experiment and writes the report.

**Data.** Two sources are used:

- **Commons Votes API.** It provides the division list and every MP's vote. These are stored as snapshots, as in Phase 0.1.
- **Commons debate text.** The Hansard API is not reachable from the build environment, so the reader takes
  the Open Parliament Licence mirror on Hugging Face, `JayJayThrowThrow/uk-parliament-hansard-modern`
  (parquet shards, ends on 18 December 2025). Any source with the same text can replace it.

**No-leakage rules.**

- Division counts in the debate text are dropped when it is read.
- A claim is attached only to a division that comes after it in the same debate.
- Claims-based forecasts are issued one second before the division. Hansard does not time individual speeches.
- Every reliability estimate and every learnt weight uses only divisions that had already been resolved.
- Prior strengths are tuned on claims before 2025 and scored on 2025.

**Extraction.** Extraction uses fixed, readable patterns rather than a language model. A sentence counts as a claim only
if its target can be tied to a later division: an amendment or clause number, the Bill, a reasoned amendment
or the motion. Conditionals, questions, hopes and reported speech are skipped. "I will not vote for it" only
rules out one lobby, so abstaining is consistent with it. See [source-reliability-audit.md](source-reliability-audit.md)
for the hand audit.

**Run.**

```bash
pip install -e ".[dev,hansard]"
# 1. Snapshots: both Parliaments' division searches plus every division's detail record.
python - <<'PY'
from datetime import date
from tomorrow.parliament.commons_votes import CommonsVotesClient
from tomorrow.parliament.snapshots import SnapshotStore
c = CommonsVotesClient(SnapshotStore("runs/snap"))
divs = list(c.divisions(date(2019, 12, 17), date(2024, 5, 30))) + list(c.divisions(date(2024, 7, 9), date(2026, 12, 12)))
for d in divs:
    c.division_detail(d.division_id)
PY
# 2. Debate text: download shard_0000{0..8}.parquet from the Hugging Face dataset into data/hansard/.
# 3. Run.
python -m tomorrow.parliament.source_reliability --snapshots runs/snap --hansard data/hansard/*.parquet \
    --ledger runs/claims.sqlite3 --claims runs/claims.jsonl --audit docs/source-reliability-audit.md \
    --report runs/source-reliability-report.md
```

**Limits.**

- This tests stated voting intentions only. It does not cover factual claims, promised effects of policies,
  statements outside the chamber, or media.
- Recall is low on purpose: most sentences cannot be tied to a specific division.
- Hansard timestamps are per debate, not per speech.
