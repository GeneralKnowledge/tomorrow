"""Source reliability: score what sources say before a vote against what happens.

The question is whether public statements made before a Commons division can be
trusted, and whether they add anything to forecasts built from voting history
alone. The experiment does not assume an answer. It logs every claim, checks
each one against the recorded votes, and lets the record decide.

Two tests run on the same claims (see ``claims`` for how they are extracted):

1. **Say and do.** A claim says how someone will vote ("I will vote against the
   Bill", "the Government cannot accept new clause 3"). It is *kept* if the
   speaker, or most of the party it names, then votes that way; *reversed* if
   they vote the other way; *absent* if they do not vote. Reliability is
   reported per source group and per circumstance (vote family, expected
   closeness, a backbencher breaking from their own front bench), with
   hierarchical shrinkage so small groups are not over-read.

2. **Is unreliability a signal?** Each claim's chance of being kept is predicted
   from earlier claims only: from the overall rate, from the source group's
   rate, and from the source group's rate *in that circumstance*. If the
   conditional estimate predicts later claims better, "this source is
   unreliable when X" is a usable signal.

3. **Do claims improve forecasts?** Forecasts of "Do the Ayes win?" are issued
   as the House divides (one second before the division), with and without the
   claims made in the debate, and compared with the Phase 0.1 baselines issued
   at the same moment and one hour earlier. Forecasts go in a backtest ledger;
   claims used by a forecast are attached to it as evidence.

Run it:

    python -m tomorrow.parliament.source_reliability --snapshots runs/snap01 \\
        --hansard data/hansard/*.parquet --ledger runs/claims.sqlite3 \\
        --claims runs/claims.jsonl --report runs/source-reliability-report.md
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from ..ledger import Ledger
from ..models import Evidence, Method
from ..scoring import ScoredForecast, outcome_calibration, score_ledger, summarise
from .categories import categorise
from .claims import Claim, Verdict, check_claim, extract_all, government_party, main_opposition, norm_party
from .commons_votes import BASE_URL, Division, divisions_from_snapshots, parse_division
from .hansard import MemberIndex, index_divisions, read_debates
from .models import CATEGORY_TAG_PREFIX
from .phase01 import (DOMAIN, LEAD, PARLIAMENT_2024_START, RESULT_DELAY, Experiment, Past, SimClock, family,
                      history_from_view, paired_bootstrap, party_tallies, question_id, tune_hierarchical)
from .snapshots import SnapshotStore

MODEL_VERSION = "0.2.0"
AT_DIVISION = timedelta(seconds=1)
HANSARD_END = datetime(2025, 12, 18, 23, 59, tzinfo=timezone.utc)
HOLDOUTS: tuple[tuple[str, date, date], ...] = (
    ("2025 H1", date(2025, 1, 1), date(2025, 6, 30)),
    ("2025 H2", date(2025, 7, 1), date(2025, 12, 18)),
)
RELIABILITY_SPLIT = datetime(2025, 1, 1, tzinfo=timezone.utc)


# ------------------------------------------------------------ circumstances


def source_group(c: Claim) -> str:
    """Who is speaking, relative to the government of the day."""
    gov = government_party(c.division_at)
    if c.minister:
        return "minister"
    if c.speaker_party == gov:
        return "government backbencher"
    if c.speaker_party == main_opposition(c.division_at):
        return "main opposition"
    return "other opposition"


def claim_kind(c: Claim) -> str:
    if c.actor == "self":
        return {"commend": "commends", "urge": "urges the House"}.get(c.strength, "own vote")
    return "own party" if c.actor_party == c.speaker_party or c.actor == "Government" and c.minister else "another party"


def against_front_bench(c: Claim, claims_before: Sequence[Claim]) -> bool:
    """A backbencher says they will vote against a stance their own front bench stated earlier in the debate."""
    if c.minister or c.actor != "self":
        return False
    for other in claims_before:
        if other.division_id != c.division_id or other.speaker_id == c.speaker_id:
            continue
        own_front = (other.minister and c.speaker_party == government_party(c.division_at)) or \
                    (other.actor_party == c.speaker_party and other.actor != "self")
        if own_front and other.stance != c.stance:
            return True
    return False


@dataclass(frozen=True)
class Context:
    group: str
    kind: str
    family: str
    close: bool  # expected closeness from the pre-vote category forecast
    rebel: bool
    strength: str
    parliament: str


def closeness_by_division(divisions: Sequence[Division]) -> dict[int, float]:
    """Pre-vote probability the Ayes win from the category model, one step ahead, within each Parliament."""
    from .phase01 import category_rate

    out: dict[int, float] = {}
    history: list[Past] = []
    current = None
    for d in sorted(divisions, key=lambda d: (d.occurred_at, d.division_id)):
        parliament = d.occurred_at >= PARLIAMENT_2024_START
        if parliament != current:
            history, current = [], parliament
        cat = categorise(d.title)
        visible = [p for p in history if p.when + RESULT_DELAY <= d.occurred_at - LEAD]
        out[d.division_id] = category_rate(visible, cat).p_ayes
        if d.ayes_won is not None:
            history.append(Past(d.division_id, d.occurred_at, cat, d.ayes_won, d.aye_count, d.no_count))
    return out


def contexts(claims: Sequence[Claim], p_category: Mapping[int, float]) -> dict[str, Context]:
    out = {}
    ordered = sorted(claims, key=lambda c: (c.division_at, c.claim_id))
    by_div: dict[int, list[Claim]] = defaultdict(list)
    for c in ordered:
        p = p_category.get(c.division_id, 0.5)
        out[c.claim_id] = Context(
            group=source_group(c), kind=claim_kind(c), family=family(c.category), close=0.2 <= p <= 0.8,
            rebel=against_front_bench(c, by_div[c.division_id]), strength=c.strength,
            parliament="2024 Parliament" if c.division_at >= PARLIAMENT_2024_START else "2019-24 Parliament",
        )
        by_div[c.division_id].append(c)
    return out


# ----------------------------------------------------------- reliability


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def kept(v: Verdict) -> bool:
    return v.result == "kept"


Key = Callable[[Context], tuple]
LEVELS: tuple[tuple[str, Key], ...] = (
    ("overall", lambda x: ()),
    ("source", lambda x: (x.group, x.kind)),
    ("source x circumstance", lambda x: (x.group, x.kind, x.family, x.close, x.rebel)),
)


class ShrunkRate:
    """P(claim kept) from a hierarchy of groupings, each level shrunk towards the one above.

    With ``depth`` = 1 it is the overall rate; 2 adds the source group; 3 adds
    the circumstance. ``strength`` is the prior weight (in claims) a level gives
    to its parent.
    """

    def __init__(self, depth: int, strength: float) -> None:
        self.depth, self.strength = depth, strength
        self.counts: list[dict[tuple, list[int]]] = [defaultdict(lambda: [0, 0]) for _ in LEVELS]

    def add(self, ctx: Context, was_kept: bool) -> None:
        for i, (_, key) in enumerate(LEVELS):
            row = self.counts[i][key(ctx)]
            row[0] += was_kept
            row[1] += 1

    def predict(self, ctx: Context) -> float:
        k, n = self.counts[0][()]
        p = (k + 1) / (n + 2)
        for i in range(1, self.depth):
            k, n = self.counts[i].get(LEVELS[i][1](ctx), (0, 0))
            p = (k + self.strength * p) / (n + self.strength)
        return p


def one_step(verdicts: Sequence[Verdict], ctxs: Mapping[str, Context], depth: int, strength: float) -> list[tuple[Verdict, float]]:
    """Predict each claim from claims on divisions that had already resolved."""
    model = ShrunkRate(depth, strength)
    ordered = sorted(verdicts, key=lambda v: (v.claim.division_at, v.claim.claim_id))
    pending: list[Verdict] = []
    out = []
    for v in ordered:
        ready = [p for p in pending if p.claim.division_at + RESULT_DELAY <= v.claim.division_at]
        for p in ready:
            model.add(ctxs[p.claim.claim_id], kept(p))
        pending = [p for p in pending if p not in ready]
        out.append((v, model.predict(ctxs[v.claim.claim_id])))
        pending.append(v)
    return out


def tune_strength(verdicts: Sequence[Verdict], ctxs: Mapping[str, Context], depth: int,
                  grid: Iterable[float] = (1, 2, 4, 8, 16, 32, 64)) -> float:
    """Prior strength with the best one-step Brier on claims before the reliability split only."""
    train = [v for v in verdicts if v.claim.division_at < RELIABILITY_SPLIT]
    best = None
    for s in grid:
        preds = one_step(train, ctxs, depth, s)
        score = statistics.mean((p - kept(v)) ** 2 for v, p in preds)
        if best is None or score < best[1]:
            best = (s, score)
    assert best is not None
    return best[0]


# --------------------------------------------------------- forecast models


def claim_features(claims: Sequence[Claim], weight: Callable[[Claim], float] | None = None) -> np.ndarray:
    """Signed stances by source (+1 Aye, -1 No), averaged within each source.

    Columns: government front bench, government backbenchers' own votes,
    main opposition (party claims), other parties (party claims), and
    movers/urgers' own votes outside the government.
    """
    buckets: list[list[float]] = [[], [], [], [], []]
    for c in claims:
        sign = 1.0 if c.stance == "aye" else -1.0
        w = weight(c) if weight else 1.0
        gov = government_party(c.division_at)
        if c.minister or c.actor == "Government":
            buckets[0].append(sign * w)
        elif c.actor == "self" and c.speaker_party == gov:
            buckets[1].append(sign * w)
        elif c.actor != "self" and c.actor_party == main_opposition(c.division_at):
            buckets[2].append(sign * w)
        elif c.actor != "self":
            buckets[3].append(sign * w)
        else:
            buckets[4].append(sign * w)
    return np.array([statistics.mean(b) if b else 0.0 for b in buckets])


FEATURE_NAMES = ("government front bench", "government backbenchers", "main opposition", "other parties",
                 "other MPs' own votes")


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def fit_offset_logistic(x: np.ndarray, offset: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge logistic regression with a fixed offset (the baseline's log-odds). Returns [intercept, coefs...]."""
    X = np.hstack([np.ones((len(x), 1)), x])
    w = np.zeros(X.shape[1])
    penalty = np.full(X.shape[1], ridge)
    for _ in range(50):
        z = offset + X @ w
        p = 1 / (1 + np.exp(-z))
        grad = X.T @ (p - y) + penalty * w
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


@dataclass
class ClaimsModel:
    """Baseline log-odds plus learnt weights on what each source said before the vote.

    Refitted before every forecast on divisions already resolved, so weights
    only ever reflect the past. ``weight`` optionally scales each claim by its
    source's estimated reliability in that circumstance.
    """

    ridge: float = 1.0
    rows: list[tuple[np.ndarray, float, float]] = None  # features, baseline log-odds, outcome

    def __post_init__(self) -> None:
        self.rows = []

    def predict(self, features: np.ndarray, base_p: float) -> tuple[float, np.ndarray | None]:
        if len(self.rows) < 30:
            return base_p, None
        x = np.array([r[0] for r in self.rows])
        off = np.array([r[1] for r in self.rows])
        y = np.array([r[2] for r in self.rows])
        w = fit_offset_logistic(x, off, y, self.ridge)
        z = logit(base_p) + w[0] + features @ w[1:]
        return min(max(1 / (1 + math.exp(-z)), 0.01), 0.99), w

    def add(self, features: np.ndarray, base_p: float, outcome: bool) -> None:
        self.rows.append((features, logit(base_p), float(outcome)))


# ----------------------------------------------------------------- replay


def replay(divisions: Sequence[Division], claims_by_div: Mapping[int, list[Claim]], ledger: Ledger, clock: SimClock,
           experiment: Experiment, reliability: Callable[[Claim, datetime], float]) -> None:
    """Phase 0.1 replay, plus forecasts as the House divides, with and without the debate's claims."""
    ordered = sorted(divisions, key=lambda d: (d.occurred_at, d.division_id))
    events = []
    for d in ordered:
        events.append((d.occurred_at - LEAD, 0, d))
        if d.occurred_at >= PARLIAMENT_2024_START:
            events.append((d.occurred_at - AT_DIVISION, 1, d))
        events.append((d.occurred_at + RESULT_DELAY, 2, d))
    events.sort(key=lambda e: (e[0], e[1], e[2].occurred_at, e[2].division_id))
    models = experiment.models()
    plain, weighted = ClaimsModel(), ClaimsModel()
    pending: list[tuple[Division, np.ndarray, np.ndarray, float]] = []
    for when, kind, d in events:
        clock.set(when)
        qid = question_id(d)
        category = categorise(d.title)
        if kind == 0:
            ledger.add_question(
                id=qid, title=f"Division {d.number}: {d.title}",
                resolution_criteria=(
                    "Resolves 'ayes' if the recorded Aye count exceeds the No count in Commons division "
                    f"{d.division_id}, 'noes' if lower. Annulled on a tie (Speaker's casting vote)."),
                outcomes=("ayes", "noes"), domain=DOMAIN, resolves_at=d.occurred_at,
                tags=(f"{CATEGORY_TAG_PREFIX}{category}", f"family:{family(category)}", "division", "backtest"),
            )
            if d.occurred_at < PARLIAMENT_2024_START:
                continue
            _issue_baselines(ledger, d, clock, models, category, suffix="")
        elif kind == 1:
            base = _issue_baselines(ledger, d, clock, {"party-bloc": models["party-bloc"]}, category,
                                    suffix="@division")
            said = [c for c in claims_by_div.get(d.division_id, []) if c.division_at <= d.occurred_at]
            f_plain = claim_features(said)
            f_weighted = claim_features(said, lambda c: 2 * reliability(c, clock()) - 1)
            evidence = [Evidence(source=f"Hansard, {c.sitting}: {c.speaker} ({c.speaker_party}"
                                        f"{', minister' if c.minister else ''})",
                                 summary=f"{c.sentence[:400]} [read as: {c.actor} votes {c.stance}]",
                                 published_at=clock(), retrieved_at=clock()) for c in said]
            note = "said before the division in the debate; Hansard does not time individual speeches"
            for name, model, feats in (("claims-informed", plain, f_plain),
                                       ("claims-reliability-weighted", weighted, f_weighted)):
                p, w = model.predict(feats, base)
                weights = "" if w is None else ", ".join(f"{n} {v:+.2f}" for n, v in zip(FEATURE_NAMES, w[1:]))
                ledger.issue_forecast(
                    question_id=qid, model=name, model_version=MODEL_VERSION, method=Method.EVIDENCE_INFORMED,
                    probabilities={"ayes": p, "noes": 1 - p}, evidence=evidence,
                    rationale=(f"Party-bloc {base:.2f} adjusted by {len(said)} pre-vote claims ({note}). "
                               + (f"Learnt weights: {weights}." if weights else "Too little history: baseline used.")),
                )
            pending.append((d, f_plain, f_weighted, base))
        else:
            won = d.ayes_won
            ledger.resolve(qid, outcome=None if won is None else ("ayes" if won else "noes"),
                           resolved_at=d.occurred_at,
                           source=f"{BASE_URL}/division/{d.division_id}.json"
                           + (f" (snapshot {d.snapshot_sha256[:12]})" if d.snapshot_sha256 else ""),
                           notes=f"ayes={d.aye_count} noes={d.no_count}")
            for item in [x for x in pending if x[0].division_id == d.division_id]:
                if won is not None:
                    plain.add(item[1], item[3], won)
                    weighted.add(item[2], item[3], won)
                pending.remove(item)


def _issue_baselines(ledger: Ledger, d: Division, clock: SimClock, models, category: str, *, suffix: str) -> float:
    history = history_from_view(ledger.as_of(clock()))
    evidence = [Evidence(source="House of Commons order paper (title of the question put)", summary=d.title,
                         published_at=clock(), retrieved_at=clock())]
    p_out = 0.5
    for name, model in models.items():
        prediction = model(history, category)
        ledger.issue_forecast(
            question_id=question_id(d), model=name + suffix, model_version=MODEL_VERSION, method=Method.BASELINE,
            probabilities={"ayes": prediction.p_ayes, "noes": 1.0 - prediction.p_ayes},
            evidence=evidence if name != "base-rate" else [], rationale=prediction.rationale,
            quantities=prediction.quantities,
        )
        p_out = prediction.p_ayes
    return p_out


# ----------------------------------------------------------------- report


def holdout_of(s: ScoredForecast) -> str | None:
    day = s.question.resolves_at.date()
    for name, lo, hi in HOLDOUTS:
        if lo <= day <= hi:
            return name
    return None


def _rate_row(label: str, vs: Sequence[Verdict]) -> str:
    n = len(vs)
    k = sum(kept(v) for v in vs)
    rev = sum(v.result == "reversed" for v in vs)
    absent = sum(v.result == "absent" for v in vs)
    lo, hi = wilson(k, n)
    return f"| {label} | {n} | {k / n:.1%} | {lo:.0%}–{hi:.0%} | {rev} | {absent} |" if n else f"| {label} | 0 | – | – | – | – |"


def render_report(*, claims: Sequence[Claim], verdicts: Sequence[Verdict], ctxs: Mapping[str, Context],
                  ledger: Ledger, tuning: Mapping[int, float], audit: str, coverage: Mapping[str, int]) -> str:
    L: list[str] = []
    add = L.append
    add("# Source reliability: pre-vote claims against Commons outcomes")
    add("")
    add("This is a **backtest** (simulated clock, separate ledger), not a live track record.")
    add("")
    add("## What was measured")
    add("")
    add(f"* Debates: {coverage['debates']} Commons debates with divisions, 17 December 2019 to 18 December 2025, "
        "from a Hansard text mirror (the Hansard API itself is not reachable from here).")
    add(f"* Claims: {len(claims)} statements of how someone would vote, each tied to a later division in the same "
        f"debate ({len({c.division_id for c in claims})} divisions). {coverage['linked']} of "
        f"{coverage['divisions']} non-deferred divisions in the period could be matched to their debate.")
    add("* Each claim is kept if the speaker (or most of the party it names) then voted that way, reversed if they "
        "voted the other way, and absent if they did not vote.")
    add("")
    add("### Extraction accuracy")
    add("")
    add(audit)
    add("")
    add("## 1. Say and do, by source")
    add("")
    header = ["| Group | Claims | Kept | 95% interval | Reversed | Absent |", "| --- | ---: | ---: | --- | ---: | ---: |"]
    for title, key in (
        ("Source", lambda c, x: x.group),
        ("Kind of claim", lambda c, x: x.kind),
        ("Party of the speaker", lambda c, x: c.speaker_party),
        ("Firm or hedged wording", lambda c, x: x.strength),
        ("Parliament", lambda c, x: x.parliament),
    ):
        add(f"### {title}")
        add("")
        L.extend(header)
        groups: dict[str, list[Verdict]] = defaultdict(list)
        for v in verdicts:
            groups[str(key(v.claim, ctxs[v.claim.claim_id]))].append(v)
        for g, vs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            if len(vs) >= 3:
                add(_rate_row(g, vs))
        add("")

    add("## 2. Reliability by circumstance")
    add("")
    add("Kept rate for each source in each circumstance. *Close* means the category model, before the vote, gave "
        "the Ayes between 20% and 80%. *Against own front bench* means a backbencher's stated vote differs from a "
        "stance their own front bench stated earlier in the same debate. Rows with fewer than 5 claims are left out.")
    add("")
    for title, key in (
        ("Source x vote family", lambda x: (x.group, x.family)),
        ("Source x expected closeness", lambda x: (x.group, "close" if x.close else "not close")),
        ("Backbenchers against their own front bench", lambda x: (x.group, "against own front bench" if x.rebel else "no conflict")),
    ):
        add(f"### {title}")
        add("")
        L.extend(header)
        groups = defaultdict(list)
        for v in verdicts:
            groups[" / ".join(map(str, key(ctxs[v.claim.claim_id])))].append(v)
        for g, vs in sorted(groups.items()):
            if len(vs) >= 5:
                add(_rate_row(g, vs))
        add("")

    add("## 3. Is \"unreliable under these circumstances\" a signal?")
    add("")
    add("Each claim's chance of being kept is predicted from claims on earlier divisions only. Prior strengths were "
        f"chosen on claims before 1 January 2025 ({tuning}) and the models are scored on claims from 2025, which "
        "none of the tuning saw. Lower Brier is better.")
    add("")
    add("| Model | Claims scored | Mean Brier | Difference from source-only | 95% interval |")
    add("| --- | ---: | ---: | ---: | --- |")
    preds = {depth: dict((v.claim.claim_id, p) for v, p in one_step(verdicts, ctxs, depth, tuning[depth]))
             for depth in (1, 2, 3)}
    test = [v for v in verdicts if v.claim.division_at >= RELIABILITY_SPLIT]
    names = {1: "overall kept rate", 2: "source group", 3: "source group x circumstance"}
    ref = [(preds[2][v.claim.claim_id] - kept(v)) ** 2 for v in test]
    for depth in (1, 2, 3):
        errs = [(preds[depth][v.claim.claim_id] - kept(v)) ** 2 for v in test]
        if depth == 2:
            add(f"| {names[depth]} | {len(test)} | {statistics.mean(errs):.4f} | – | – |")
        else:
            mean, lo, hi = paired_bootstrap([a - b for a, b in zip(errs, ref)])
            add(f"| {names[depth]} | {len(test)} | {statistics.mean(errs):.4f} | {mean:+.4f} | {lo:+.4f} to {hi:+.4f} |")
    add("")
    lowest = sorted(test, key=lambda v: preds[3][v.claim.claim_id])
    q = max(len(lowest) // 5, 1)
    for label, chunk in (("least trusted fifth", lowest[:q]), ("most trusted fifth", lowest[-q:])):
        k = sum(kept(v) for v in chunk)
        add(f"* Claims the conditional model trusted least ({label}): predicted "
            f"{statistics.mean(preds[3][v.claim.claim_id] for v in chunk):.0%} kept, actually {k}/{len(chunk)} "
            f"({k / len(chunk):.0%}).") if label.startswith("least") else add(
            f"* Claims it trusted most ({label}): predicted "
            f"{statistics.mean(preds[3][v.claim.claim_id] for v in chunk):.0%}, actually {k}/{len(chunk)} ({k / len(chunk):.0%}).")
    add("")

    add("## 4. Do claims improve forecasts of the result?")
    add("")
    scored = [s for s in score_ledger(ledger) if holdout_of(s) is not None]
    by_model: dict[str, list[ScoredForecast]] = defaultdict(list)
    for s in scored:
        by_model[s.model].append(s)
    common = set.intersection(*(set(s.question.id for s in v) for v in by_model.values()))
    with_claims = {s.question.id for s in by_model.get("claims-informed", [])
                   if s.forecast.evidence}
    add("Every model forecasts \"Do the Ayes win?\" on the same divisions, scored on the 2025 holdouts (to "
        "18 December 2025, where the Hansard mirror ends). Phase 0.1 models forecast one hour before each "
        "division; the `@division` and claims models forecast one second before it, after the debate. Claims "
        "models start from the party-bloc forecast at the same moment and learn how much to move it from each "
        "source, refitted on earlier divisions only.")
    add("")
    add("| Model | All holdout divisions | Mean Brier | Divisions with claims | Mean Brier there |")
    add("| --- | ---: | ---: | ---: | ---: |")
    order = ["base-rate", "category-rate", "hierarchical-category", "party-bloc", "party-bloc@division",
             "claims-informed", "claims-reliability-weighted"]
    for m in order:
        items = [s for s in by_model.get(m, []) if s.question.id in common]
        sub = [s for s in items if s.question.id in with_claims]
        if items:
            add(f"| {m} | {len(items)} | {statistics.mean(s.brier for s in items):.4f} | {len(sub)} | "
                + (f"{statistics.mean(s.brier for s in sub):.4f} |" if sub else "– |"))
    add("")
    add("Paired differences from `party-bloc@division` (negative means the claims helped), 95% bootstrap intervals:")
    add("")
    add("| Model | Divisions | Difference | 95% interval |")
    add("| --- | --- | ---: | --- |")
    reference = {s.question.id: s.brier for s in by_model["party-bloc@division"]}
    for m in ("claims-informed", "claims-reliability-weighted", "party-bloc"):
        for label, ids in (("all", common), ("with claims", with_claims & common)):
            diffs = [s.brier - reference[s.question.id] for s in by_model[m] if s.question.id in ids]
            if diffs:
                mean, lo, hi = paired_bootstrap(diffs)
                add(f"| {m} | {label} ({len(diffs)}) | {mean:+.4f} | {lo:+.4f} to {hi:+.4f} |")
    add("")
    last = [f for f in ledger.forecasts(model="claims-informed") if "Learnt weights" in f.rationale]
    if last:
        add(f"Weights the claims model had learnt by its last forecast: {last[-1].rationale.split('Learnt weights: ')[1]}")
        add("")
    for m in ("party-bloc@division", "claims-informed"):
        add(f"### Calibration: {m}")
        add("")
        add("| Predicted | Count | Mean predicted | Observed |")
        add("| --- | ---: | ---: | ---: |")
        for b in outcome_calibration([s for s in by_model[m] if s.question.id in common], "ayes", bins=10):
            if b.count:
                add(f"| {b.lower:.1f}–{b.upper:.1f} | {b.count} | {b.mean_predicted:.3f} | {b.observed_rate:.3f} |")
        add("")

    add("## Claims not kept")
    add("")
    add("Every claim the record does not bear out, for checking by hand. The extractor can misread a sentence, so "
        "each row is a lead to verify, not a finding about the speaker.")
    add("")
    add("| Date | Division | Speaker | Read as | Recorded | Sentence |")
    add("| --- | --- | --- | --- | --- | --- |")
    for v in sorted((v for v in verdicts if v.result != "kept"), key=lambda v: v.claim.division_at):
        c = v.claim
        sentence = c.sentence.replace("|", "/")[:220]
        add(f"| {c.sitting} | {c.division_title[:70]} | {c.speaker} ({c.speaker_party}) | {c.actor} votes {c.stance} "
            f"| {v.detail} | {sentence} |")
    add("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------- main


def load_votes(store: SnapshotStore):
    """Per-division member votes and party lobbies, and an MP name index, from stored detail responses."""
    votes: dict[int, dict[int, str]] = {}
    lobbies: dict[int, dict[str, tuple[int, int]]] = {}
    tallies: dict[int, dict[str, tuple[int, int]]] = {}
    members = MemberIndex()
    for snap in store.entries():
        if "/division/" not in snap.url:
            continue
        item = snap.json()
        d = parse_division(item)
        members.add_division(item, d.occurred_at)
        mv: dict[int, str] = {}
        for key, vote in (("Ayes", "aye"), ("AyeTellers", "aye"), ("Noes", "no"), ("NoTellers", "no")):
            for m in item.get(key) or []:
                mv[int(m["MemberId"])] = vote
        votes[d.division_id] = mv
        from .commons_votes import parse_member_votes

        mvotes = parse_member_votes(item)
        tallies[d.division_id] = party_tallies(mvotes)
        lob: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for v in mvotes:
            lob[norm_party(v.party)][0 if v.vote == "aye" else 1] += 1
        lobbies[d.division_id] = {k: (a, n) for k, (a, n) in lob.items()}
    return votes, lobbies, tallies, members


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshots", type=Path, required=True, help="Commons Votes searches and division details")
    parser.add_argument("--hansard", type=Path, nargs="+", required=True, help="Hansard mirror parquet shards or JSONL")
    parser.add_argument("--ledger", type=Path, required=True, help="new backtest ledger file (must not exist)")
    parser.add_argument("--claims", type=Path, required=True, help="where to write the claim log (JSONL)")
    parser.add_argument("--audit", type=Path, help="markdown paragraph with the hand audit of extraction accuracy")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.ledger.exists():
        parser.error(f"{args.ledger} exists; a backtest writes a fresh ledger (records are immutable)")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)

    store = SnapshotStore(args.snapshots)
    divisions = divisions_from_snapshots(store)
    votes, lobbies, tallies, members = load_votes(store)
    index = index_divisions(divisions)
    debates = list(read_debates(args.hansard))
    claims = extract_all(debates, index, members)
    verdicts = [check_claim(c, votes.get(c.division_id, {}), lobbies.get(c.division_id, {}))
                for c in claims if c.division_id in votes]
    ctxs = contexts(claims, closeness_by_division(divisions))
    args.claims.parent.mkdir(parents=True, exist_ok=True)
    with args.claims.open("w", encoding="utf-8") as f:
        for v in verdicts:
            row = v.claim.to_json()
            ctx = ctxs[v.claim.claim_id]
            row.update(source_group=ctx.group, claim_kind=ctx.kind, family=ctx.family, expected_close=ctx.close,
                       against_own_front_bench=ctx.rebel, result=v.result, result_detail=v.detail)
            f.write(json.dumps(row) + "\n")

    tuning = {depth: tune_strength(verdicts, ctxs, depth) for depth in (1, 2, 3)}
    rel_model_strength = tuning[3]

    # Reliability used inside forecasts: the conditional model fitted on claims whose divisions had resolved.
    verdict_by_id = {v.claim.claim_id: v for v in verdicts}
    ordered = sorted(verdicts, key=lambda v: v.claim.division_at)

    def reliability(c: Claim, now: datetime) -> float:
        model = ShrunkRate(3, rel_model_strength)
        for v in ordered:
            if v.claim.division_at + RESULT_DELAY > now:
                break
            model.add(ctxs[v.claim.claim_id], kept(v))
        return model.predict(ctxs[c.claim_id])

    claims_by_div: dict[int, list[Claim]] = defaultdict(list)
    for c in claims:
        if c.claim_id in verdict_by_id:
            claims_by_div[c.division_id].append(c)

    old = [d for d in divisions if d.occurred_at < PARLIAMENT_2024_START]
    old_history = [Past(d.division_id, d.occurred_at, categorise(d.title), bool(d.ayes_won), d.aye_count, d.no_count)
                   for d in old if d.ayes_won is not None]
    kf, kc, _ = tune_hierarchical(old_history)
    in_range = [d for d in divisions if d.occurred_at <= HANSARD_END]
    clock = SimClock()
    with Ledger(args.ledger, mode="backtest", clock=clock) as ledger:
        replay(in_range, claims_by_div, ledger, clock, Experiment(kf, kc, tallies), reliability)
        linked_ids = {c.division_id for c in claims}
        audit = args.audit.read_text(encoding="utf-8").strip() if args.audit else "_No hand audit supplied._"
        report = render_report(
            claims=claims, verdicts=verdicts, ctxs=ctxs, ledger=ledger, tuning=tuning, audit=audit,
            coverage={"debates": len(debates), "linked": _linked_count(debates, index),
                      "divisions": sum(1 for d in in_range if not d.is_deferred)},
        )
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


def _linked_count(debates, index) -> int:
    from .hansard import link_divisions

    ids = set()
    for debate in debates:
        ids.update(d.division_id for d in link_divisions(debate, index).values())
    return len(ids)


if __name__ == "__main__":
    main()
