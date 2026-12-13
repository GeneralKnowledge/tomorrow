"""Phase 0.1: beyond category prediction.

Every model forecasts "Do the Ayes win?" one hour before each Commons division
and reads only the ledger as it stood at that moment, as in Phase 0. All models
are scored on the same chronological holdout periods, so their scores are
directly comparable.

Models (all are statistical baselines, ``Method.BASELINE``):

* ``base-rate``: Phase 0's overall rate, current Parliament only.
* ``category-rate``: Phase 0's category model, current Parliament only
  (the temporal baseline that reproduces the Phase 0 result).
* ``category-rate-all-history``: the same model, but also learning from the
  2019-24 Parliament. Tests whether category regularities survive a change
  of government.
* ``hierarchical-category``: category rate shrunk towards its family's rate,
  which is shrunk towards the overall rate. The two prior strengths are
  chosen on the 2019-24 Parliament only, before any holdout is seen.
* ``party-bloc``: models how each party votes. The largest party's side
  (aye, no, or not voting) is learnt per category; every other party's side
  is learnt conditional on the largest party's side. Turnout and loyalty per
  party come from recent divisions. Simulating the parties gives a
  probability and projected Aye and No counts.

Run it:

    python -m tomorrow.parliament.phase01 --snapshots runs/snap01 \\
        --ledger runs/phase01.sqlite3 --report runs/phase01-report.md
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping

from ..ledger import Ledger, LedgerSnapshot
from ..models import Method
from ..scoring import ScoredForecast, outcome_calibration, score_ledger, summarise
from .categories import categorise
from .commons_votes import (
    RESOLUTION_CRITERIA,
    Division,
    MemberVote,
    decided_outcome,
    details_from_snapshots,
    divisions_from_snapshots,
    title_evidence,
)
from .models import CATEGORY_TAG_PREFIX, Prediction
from .mp_history import MPHistoryModel, Roster, actual_party_states, auc, average_precision, members_from_snapshots
from .snapshots import SnapshotStore

DOMAIN = "uk-parliament"
LEAD = timedelta(hours=1)
RESULT_DELAY = timedelta(minutes=15)
MODEL_VERSION = "0.1.2"

# The 2024 Parliament first sat on 9 July 2024; the 2019 one was dissolved on 30 May 2024.
PARLIAMENT_2024_START = datetime(2024, 7, 9, tzinfo=timezone.utc)

HOLDOUTS: tuple[tuple[str, date, date], ...] = (
    ("2025 H1", date(2025, 1, 1), date(2025, 6, 30)),
    ("2025 H2", date(2025, 7, 1), date(2025, 12, 31)),
    ("2026 H1", date(2026, 1, 1), date(2026, 6, 30)),
    ("2026 H2", date(2026, 7, 1), date(2026, 12, 31)),
)

FAMILIES: Mapping[str, str] = {
    "lords_amendment": "government_business",
    "delegated_legislation": "government_business",
    "second_reading": "government_business",
    "third_reading": "government_business",
    "programme_motion": "government_business",
    "estimates": "government_business",
    "money_or_ways_and_means": "government_business",
    "amendment": "amendments",
    "new_clause": "amendments",
    "new_schedule": "amendments",
    "reasoned_amendment": "amendments",
    "opposition_day": "opposition_business",
    "ten_minute_rule": "backbench_business",
    "other": "other",
}

PARTY_ALIASES = {"Labour (Co-op)": "Labour", "Labour/Co-operative": "Labour"}


def family(category: str) -> str:
    return FAMILIES.get(category, "other")


def clip(p: float, lo: float = 0.01, hi: float = 0.99) -> float:
    return min(max(p, lo), hi)


# ------------------------------------------------------------------ history


@dataclass(frozen=True)
class Past:
    """One resolved division known at forecast time."""

    division_id: int
    when: datetime
    category: str
    ayes_won: bool
    ayes: int
    noes: int


def division_id_of(question_id: str) -> int:
    return int(question_id.rsplit("-", 1)[1])


def history_from_view(view: LedgerSnapshot) -> list[Past]:
    """Resolved, non-annulled divisions visible in the ledger at ``view.when``, oldest first."""
    resolved = {r.question_id: r for r in view.resolutions() if not r.annulled}
    out = []
    for q in view.questions(domain=DOMAIN):
        r = resolved.get(q.id)
        if r is None:
            continue
        category = next((t[len(CATEGORY_TAG_PREFIX):] for t in q.tags if t.startswith(CATEGORY_TAG_PREFIX)), "other")
        parts = dict(p.split("=", 1) for p in r.notes.split() if "=" in p)
        out.append(
            Past(division_id_of(q.id), q.resolves_at, category, r.outcome == "ayes",
                 int(parts.get("ayes", 0)), int(parts.get("noes", 0)))
        )
    out.sort(key=lambda p: (p.when, p.division_id))
    return out


def current_parliament(history: Iterable[Past]) -> list[Past]:
    return [p for p in history if p.when >= PARLIAMENT_2024_START]


# ------------------------------------------------------------ outcome models


def base_rate(history: list[Past]) -> Prediction:
    wins = sum(p.ayes_won for p in history)
    n = len(history)
    p = (wins + 1) / (n + 2)
    return Prediction(p, {}, f"Ayes won {wins} of {n} earlier divisions (Laplace-smoothed: {p:.2f}).")


def category_rate(history: list[Past], category: str, *, prior_strength: float = 4.0) -> Prediction:
    """Phase 0's category model, unchanged."""
    prior = base_rate(history).p_ayes
    same = [p for p in history if p.category == category]
    wins = sum(p.ayes_won for p in same)
    n = len(same)
    p = clip((wins + prior_strength * prior) / (n + prior_strength))
    quantities = {}
    if same:
        quantities = {"ayes": round(sum(x.ayes for x in same) / n), "noes": round(sum(x.noes for x in same) / n)}
    return Prediction(p, quantities, f"Category '{category}': Ayes won {wins} of {n} earlier divisions; "
                                     f"shrunk towards the overall rate {prior:.2f} gives {p:.2f}.")


def hierarchical_category(history: list[Past], category: str, *, k_family: float, k_category: float) -> Prediction:
    """Category rate shrunk to its family rate, which is shrunk to the overall rate.

    With little history a category borrows from its family (for example, a
    rare kind of government business looks like other government business),
    and a family with little history borrows from all divisions.
    """
    overall = base_rate(history).p_ayes
    fam = family(category)
    in_family = [p for p in history if family(p.category) == fam]
    fam_wins = sum(p.ayes_won for p in in_family)
    p_family = (fam_wins + k_family * overall) / (len(in_family) + k_family)
    same = [p for p in in_family if p.category == category]
    wins = sum(p.ayes_won for p in same)
    p = clip((wins + k_category * p_family) / (len(same) + k_category))
    quantities = {}
    if same:
        quantities = {"ayes": round(sum(x.ayes for x in same) / len(same)),
                      "noes": round(sum(x.noes for x in same) / len(same))}
    return Prediction(
        p, quantities,
        f"Category '{category}': Ayes won {wins} of {len(same)}; family '{fam}': {fam_wins} of {len(in_family)} "
        f"(rate {p_family:.2f}); overall {overall:.2f}. Prior strengths family={k_family:g}, "
        f"category={k_category:g}. Gives {p:.2f}.",
    )


def tune_hierarchical(history: list[Past], grid: Iterable[float] = (0.5, 1, 2, 4, 8, 16, 32, 64, 128)) -> tuple[float, float, float]:
    """Pick (k_family, k_category) with the best one-step-ahead Brier over ``history``.

    Each division is forecast from the divisions before it only. Returns the
    pair and its mean Brier.
    """
    grid = tuple(grid)
    best = None
    for kf in grid:
        for kc in grid:
            total = 0.0
            for i in range(1, len(history)):
                p = hierarchical_category(history[:i], history[i].category, k_family=kf, k_category=kc).p_ayes
                total += (p - history[i].ayes_won) ** 2
            score = total / max(len(history) - 1, 1)
            if best is None or score < best[2]:
                best = (kf, kc, score)
    assert best is not None
    return best


# --------------------------------------------------------- party-bloc model


def normalise_party(name: str) -> str:
    return PARTY_ALIASES.get(name, name)


def party_tallies(votes: Iterable[MemberVote]) -> dict[str, tuple[int, int]]:
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for v in votes:
        tally[normalise_party(v.party)][0 if v.vote == "aye" else 1] += 1
    return {k: (a, n) for k, (a, n) in tally.items()}


def party_state(t: Mapping[str, tuple[int, int]], party: str, typical: Mapping[str, float]) -> str:
    """'aye' or 'no' (the lobby most of the party's voting MPs used), or 'out' if under 30% of usual turnout voted."""
    a, n = t.get(party, (0, 0))
    if a + n < max(1.0, 0.3 * typical.get(party, 1)):
        return "out"
    return "aye" if a >= n else "no"


@dataclass(frozen=True)
class PartyStates:
    lead: str  # the largest party
    typical: dict[str, float]  # median MPs voting, by party
    p_lead: dict[str, float]  # the largest party's state probabilities
    conditional: dict[tuple[str, str], dict[str, float]]  # (party, lead state) -> state probabilities
    rows: list  # (Past, party tallies) used


@dataclass
class PartyBloc:
    """Learns party behaviour from past divisions' recorded votes.

    A party's *state* in a division is "aye" or "no" (the lobby most of its
    voting MPs used) or "out" if fewer than 30% of its usual turnout voted.
    """

    smoothing: float = 2.0
    recent: int = 40
    simulations: int = 400
    seed: int = 20241217

    def states(self, history: list[Past], tallies: Mapping[int, dict[str, tuple[int, int]]],
               category: str) -> "PartyStates | None":
        """Each party's likely state for a division of ``category``, from resolved divisions only."""
        rows = [(p, tallies[p.division_id]) for p in history if p.division_id in tallies]
        if not rows:
            return None
        cast: dict[str, list[int]] = defaultdict(list)
        for _, t in rows[-self.recent * 3:]:
            for party, (a, n) in t.items():
                cast[party].append(a + n)
        typical = {party: statistics.median(c) for party, c in cast.items()}
        lead = max(typical, key=lambda k: (sum(cast[k]), k))

        def state(t: dict[str, tuple[int, int]], party: str) -> str:
            return party_state(t, party, typical)

        states = ("aye", "no", "out")
        # Largest party's state: category counts smoothed towards family, then all divisions.
        lead_all = Counter(state(t, lead) for _, t in rows)
        lead_fam = Counter(state(t, lead) for p, t in rows if family(p.category) == family(category))
        lead_cat = Counter(state(t, lead) for p, t in rows if p.category == category)
        p_lead = _smooth3(lead_cat, _smooth3(lead_fam, _smooth3(lead_all, None, self.smoothing), self.smoothing),
                          self.smoothing)

        # Other parties: state given the largest party's state, category-specific then general.
        others = [k for k in typical if k != lead]
        conditional: dict[tuple[str, str], dict[str, float]] = {}
        for party in others:
            for ls in states:
                general = Counter(state(t, party) for _, t in rows if state(t, lead) == ls)
                specific = Counter(state(t, party) for p, t in rows if state(t, lead) == ls and p.category == category)
                conditional[party, ls] = _smooth3(specific, _smooth3(general, None, self.smoothing), self.smoothing)
        for ls in states:
            conditional[lead, ls] = {s: 1.0 if s == ls else 0.0 for s in states}
        return PartyStates(lead, typical, p_lead, conditional, rows)

    def predict(self, history: list[Past], tallies: Mapping[int, dict[str, tuple[int, int]]], category: str) -> Prediction:
        model = self.states(history, tallies, category)
        if model is None:
            return Prediction(0.5, {}, "No recorded party votes yet; 50%.")
        lead, typical, p_lead, conditional, rows = (model.lead, model.typical, model.p_lead, model.conditional,
                                                    model.rows)
        states = ("aye", "no", "out")

        def state(t: dict[str, tuple[int, int]], party: str) -> str:
            return party_state(t, party, typical)

        # Turnout and loyalty when the party votes, from recent divisions.
        turnout, loyalty = {}, {}
        for party in typical:
            voted = [(a, n) for _, t in rows[-self.recent * 3:] for (a, n) in [t.get(party, (0, 0))]
                     if state(t, party) != "out"][-self.recent:]
            turnout[party] = statistics.mean(a + n for a, n in voted) if voted else 0.0
            loyalty[party] = statistics.mean(max(a, n) / (a + n) for a, n in voted) if voted else 1.0

        rng = random.Random(self.seed + len(history))
        win = exp_a = exp_n = 0.0
        for ls in states:
            weight = p_lead[ls]
            wins = total_a = total_n = 0.0
            for _ in range(self.simulations):
                ayes = noes = 0.0
                for party in typical:
                    s = ls if party == lead else _draw(rng, conditional[party, ls])
                    if s == "out":
                        continue
                    t, l = turnout[party], loyalty[party]
                    ayes += t * l if s == "aye" else t * (1 - l)
                    noes += t * (1 - l) if s == "aye" else t * l
                wins += 1.0 if ayes > noes else (0.5 if ayes == noes else 0.0)
                total_a += ayes
                total_n += noes
            win += weight * wins / self.simulations
            exp_a += weight * total_a / self.simulations
            exp_n += weight * total_n / self.simulations
        p = clip(win)
        return Prediction(
            p, {"ayes": round(exp_a), "noes": round(exp_n)},
            f"Largest party ({lead}) in '{category}' votes: aye {p_lead['aye']:.2f}, no {p_lead['no']:.2f}, "
            f"not voting {p_lead['out']:.2f}. Simulating {len(typical)} parties' blocs gives Ayes {p:.2f}, "
            f"projected {round(exp_a)} to {round(exp_n)}.",
        )


def _smooth3(counts: Counter, prior: dict[str, float] | None, strength: float) -> dict[str, float]:
    states = ("aye", "no", "out")
    base = prior or {s: 1 / 3 for s in states}
    n = sum(counts[s] for s in states)
    return {s: (counts[s] + strength * base[s]) / (n + strength) for s in states}


def _draw(rng: random.Random, probs: Mapping[str, float]) -> str:
    x = rng.random()
    for s in ("aye", "no"):
        x -= probs[s]
        if x < 0:
            return s
    return "out"


# --------------------------------------------------------------- the replay

ModelFn = Callable[[list[Past], str, Division], Prediction]


@dataclass
class MPRun:
    """One MP-level model inside a replay, with the per-MP forecasts it issued."""

    model: MPHistoryModel
    log: list = field(default_factory=list)  # (division_id, issued_at, {member_id: MPForecast})

    def __call__(self, bloc: PartyBloc, tallies, history: list[Past], category: str, d: Division,
                 issued_at: datetime) -> Prediction:
        current = current_parliament(history)
        for p in current:
            self.model.learn(p.division_id, p.when.date(), family(p.category))
        states = bloc.states(current, tallies, category)
        p, exp_a, exp_n, per_mp = self.model.predict(d.occurred_at.date(), family(category), states,
                                                     salt=d.division_id)
        self.log.append((d.division_id, issued_at, per_mp))
        p = clip(p)
        kind = "own records" if self.model.individual else "party-average rates"
        return Prediction(p, {"ayes": round(exp_a), "noes": round(exp_n)},
                          f"{len(per_mp)} sitting MPs, party lines from the party-bloc state model, each MP's "
                          f"attendance and rebellion from {kind}. Ayes {p:.2f}, projected {round(exp_a)} to "
                          f"{round(exp_n)}.")


@dataclass
class Experiment:
    k_family: float
    k_category: float
    tallies: Mapping[int, dict[str, tuple[int, int]]]
    bloc: PartyBloc = field(default_factory=PartyBloc)
    mp_runs: dict[str, MPRun] = field(default_factory=dict)  # model name -> MP-level run
    clock: Callable[[], datetime] | None = None

    def models(self) -> dict[str, ModelFn]:
        models: dict[str, ModelFn] = {
            "base-rate": lambda h, c, d: base_rate(current_parliament(h)),
            "category-rate": lambda h, c, d: category_rate(current_parliament(h), c),
            "category-rate-all-history": lambda h, c, d: category_rate(h, c),
            "hierarchical-category": lambda h, c, d: hierarchical_category(
                current_parliament(h), c, k_family=self.k_family, k_category=self.k_category),
            "party-bloc": lambda h, c, d: self.bloc.predict(current_parliament(h), self.tallies, c),
        }
        for name, run in self.mp_runs.items():
            models[name] = (lambda run: lambda h, c, d: run(self.bloc, self.tallies, h, c, d,
                                                            self.clock() if self.clock else d.occurred_at))(run)
        return models


class SimClock:
    def __init__(self) -> None:
        self.now = datetime(1900, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def set(self, when: datetime) -> None:
        self.now = max(self.now, when)


def question_id(d: Division) -> str:
    return f"commons-division-{d.division_id}"


def replay(divisions: Iterable[Division], ledger: Ledger, clock: SimClock, experiment: Experiment,
           *, forecast_from: datetime = PARLIAMENT_2024_START) -> None:
    """Register every division and record every result; forecast those on or after ``forecast_from``.

    Earlier divisions (the previous Parliament) are history only.
    """
    ordered = sorted(divisions, key=lambda d: (d.occurred_at, d.division_id))
    events = []
    for d in ordered:
        events.append((d.occurred_at - LEAD, 0, d))
        events.append((d.occurred_at + RESULT_DELAY, 1, d))
    events.sort(key=lambda e: (e[0], e[1], e[2].occurred_at, e[2].division_id))
    models = experiment.models()
    for when, kind, d in events:
        clock.set(when)
        if kind == 0:
            category = categorise(d.title)
            ledger.add_question(
                id=question_id(d),
                title=f"Division {d.number}: {d.title}",
                resolution_criteria=RESOLUTION_CRITERIA.format(id=d.division_id),
                outcomes=("ayes", "noes"),
                domain=DOMAIN,
                resolves_at=d.occurred_at,
                tags=(f"{CATEGORY_TAG_PREFIX}{category}", f"family:{family(category)}", "division", "backtest"),
            )
            if d.occurred_at < forecast_from:
                continue
            history = history_from_view(ledger.as_of(clock()))
            evidence = [title_evidence(d)]
            for name, model in models.items():
                prediction = model(history, category, d)
                ledger.issue_forecast(
                    question_id=question_id(d), model=name, model_version=MODEL_VERSION,
                    method=Method.BASELINE,
                    probabilities={"ayes": prediction.p_ayes, "noes": 1.0 - prediction.p_ayes},
                    evidence=evidence if name != "base-rate" else [],
                    rationale=prediction.rationale, quantities=prediction.quantities,
                )
        else:
            outcome, source = decided_outcome(d)
            if outcome is None:
                continue  # a tie without a recorded casting vote stays unresolved, never annulled
            ledger.resolve(
                question_id(d),
                outcome=outcome,
                resolved_at=d.occurred_at,
                source=source + (f" (snapshot {d.snapshot_sha256[:12]})" if d.snapshot_sha256 else ""),
                notes=f"ayes={d.aye_count} noes={d.no_count}",
            )


# ------------------------------------------------------------------ report


def holdout_of(s: ScoredForecast) -> str | None:
    day = s.question.resolves_at.date()
    for name, lo, hi in HOLDOUTS:
        if lo <= day <= hi:
            return name
    return None


def _cat(s: ScoredForecast) -> str:
    return next(t for t in s.question.tags if t.startswith(CATEGORY_TAG_PREFIX))[len(CATEGORY_TAG_PREFIX):]


def paired_bootstrap(diffs: list[float], *, resamples: int = 4000, seed: int = 1) -> tuple[float, float, float]:
    """Mean of paired differences and a 95% percentile bootstrap interval."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(diffs) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def individual_metrics(log: list, roster: Roster, votes: Mapping[int, list[MemberVote]],
                       days: Mapping[int, date]) -> dict[str, float | int | None]:
    """Score per-MP forecasts on holdout divisions: each MP votes aye, no or not at all."""
    n = 0
    brier3 = logloss = correct = 0.0
    voted_n = 0
    side_brier = 0.0
    att_brier = 0.0
    reb_scores: list[float] = []
    reb_labels: list[bool] = []
    for division_id, _, per_mp in log:
        day = days.get(division_id)
        if day is None or division_id not in votes or not any(lo <= day <= hi for _, lo, hi in HOLDOUTS):
            continue
        cast = {v.member_id: v.vote for v in votes[division_id]}
        sitting = roster.on(day)
        states = actual_party_states(sitting, votes[division_id])
        for mid, f in per_mp.items():
            actual = cast.get(mid, "out")
            probs = {"aye": f.p_aye, "no": f.p_no, "out": f.p_out}
            n += 1
            brier3 += sum((probs[k] - (k == actual)) ** 2 for k in probs)
            logloss += -math.log(max(probs[actual], 1e-6))
            correct += max(probs, key=probs.get) == actual
            p_vote = f.p_aye + f.p_no
            att_brier += (p_vote - (actual != "out")) ** 2
            if actual != "out":
                voted_n += 1
                q = f.p_aye / p_vote if p_vote > 0 else 0.5
                side_brier += (q - (actual == "aye")) ** 2
                line = states.get(f.party, "out")
                if line != "out":
                    reb_scores.append(f.p_rebel)
                    reb_labels.append(actual != line)
    rebels = sum(reb_labels)
    return {
        "mp_votes": n,
        "brier3": brier3 / n if n else None,
        "log_loss": logloss / n if n else None,
        "accuracy": correct / n if n else None,
        "attendance_brier": att_brier / n if n else None,
        "side_brier": side_brier / voted_n if voted_n else None,
        "voted": voted_n,
        "line_votes": len(reb_labels),
        "rebellions": rebels,
        "rebellion_auc": auc(reb_scores, reb_labels),
        "rebellion_ap": average_precision(reb_scores, reb_labels),
        "rebellion_brier": (sum((sc - lb) ** 2 for sc, lb in zip(reb_scores, reb_labels)) / len(reb_labels)
                            if reb_labels else None),
    }


def render_report(ledger: Ledger, *, tuning: tuple[float, float, float], tuning_n: int, counts: dict[str, int],
                  detail_coverage: tuple[int, int], title: str = "Phase 0.1 backtest: beyond category prediction",
                  notes: Iterable[str] = (), individual: Mapping[str, dict] | None = None) -> str:
    scored = [s for s in score_ledger(ledger) if holdout_of(s) is not None]
    models = list(dict.fromkeys(s.model for s in scored))
    by_model: dict[str, list[ScoredForecast]] = defaultdict(list)
    for s in scored:
        by_model[s.model].append(s)
    kf, kc, tuned_brier = tuning
    n = len(by_model["category-rate"])
    lines = [
        f"# {title}",
        "",
        "This is a **backtest** (simulated clock, separate ledger), not a live track record. "
        "The Phase 0 report is kept unchanged as the first benchmark.",
        "",
        "It is **retrospective**. Every model except base-rate reads the division's title, which we hold only "
        "from the Commons Votes record published after the vote and retrieved in December 2026. That the title "
        "was on the order paper beforehand is assumed, not established, and each such forecast's evidence "
        "carries its real publication and retrieval times and is marked retrospective.",
        *[line for note in notes for line in ("", note)],
        "",
        "## Set-up",
        "",
        f"* Divisions: {counts['old']} from the 2019-24 Parliament (history only, never scored) and "
        f"{counts['new']} from the 2024 Parliament (17 July 2024 to 12 December 2026).",
        "* Every model forecasts each 2024-Parliament division one hour before it, reading only results "
        "recorded in the ledger by then (15 minutes after each division).",
        f"* Scored on four chronological holdout periods from 1 January 2025: {n} divisions. "
        "Divisions before 2025 are warm-up only. Every model is scored on exactly the same divisions.",
        f"* Hierarchical prior strengths were chosen on the 2019-24 Parliament only ({tuning_n} divisions, "
        f"one-step-ahead Brier {tuned_brier:.4f}): family {kf:g}, category {kc:g}. Nothing was tuned on the holdouts.",
        f"* Party votes come from each division's detail record ({detail_coverage[0]} of {detail_coverage[1]} "
        "2024-Parliament divisions). A party-bloc forecast only uses details of divisions already resolved.",
        "",
        "## Scores on the holdouts (lower is better)",
        "",
        "| Model | Forecasts | Mean Brier | Mean log loss | Brier skill vs 50/50 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summarise(scored, by=("model",)):
        lines.append(f"| {row.group[0]} | {row.count} | {row.mean_brier:.4f} | {row.mean_log_loss:.4f} | "
                     f"{row.brier_skill:+.3f} |")

    lines += ["", "## Difference from the Phase 0 category model", "",
              "Mean Brier minus category-rate's, paired on the same divisions (negative is better), with a 95% "
              "bootstrap interval over divisions. Divisions on the same bill are correlated, so the true "
              "intervals are somewhat wider.", "",
              "| Model | Difference | 95% interval |", "| --- | ---: | --- |"]
    reference = {s.question.id: s.brier for s in by_model["category-rate"]}
    for m in models:
        if m == "category-rate":
            continue
        diffs = [s.brier - reference[s.question.id] for s in by_model[m]]
        mean, lo, hi = paired_bootstrap(diffs)
        lines.append(f"| {m} | {mean:+.4f} | {lo:+.4f} to {hi:+.4f} |")

    lines += ["", "## Mean Brier by holdout period", "",
              "| Model | " + " | ".join(h[0] for h in HOLDOUTS) + " |",
              "| --- |" + " ---: |" * len(HOLDOUTS)]
    period_n = Counter(holdout_of(s) for s in by_model["category-rate"])
    for m in models:
        cells = []
        for name, _, _ in HOLDOUTS:
            items = [s for s in by_model[m] if holdout_of(s) == name]
            cells.append(f"{sum(s.brier for s in items) / len(items):.4f}" if items else "–")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("| *divisions* | " + " | ".join(str(period_n[h[0]]) for h in HOLDOUTS) + " |")

    lines += ["", "## Mean Brier by category", "",
              "| Category | Divisions | Ayes won | " + " | ".join(models) + " |",
              "| --- | ---: | ---: |" + " ---: |" * len(models)]
    cats = Counter(_cat(s) for s in by_model["category-rate"])
    for cat, count in cats.most_common():
        won = sum(1 for s in by_model["category-rate"] if _cat(s) == cat and s.resolution.outcome == "ayes")
        cells = []
        for m in models:
            items = [s for s in by_model[m] if _cat(s) == cat]
            cells.append(f"{sum(s.brier for s in items) / len(items):.4f}")
        lines.append(f"| {cat} | {count} | {won}/{count} | " + " | ".join(cells) + " |")

    lines += ["", "## Projected Aye and No counts", "",
              "Mean absolute error of the projected counts, on holdout divisions where the model projected them.", "",
              "| Model | Divisions | Ayes MAE | Noes MAE | Margin MAE |", "| --- | ---: | ---: | ---: | ---: |"]
    for m in models:
        rows = []
        for s in by_model[m]:
            q = s.forecast.quantities or {}
            parts = dict(p.split("=", 1) for p in s.resolution.notes.split() if "=" in p)
            if "ayes" in q and "ayes" in parts:
                rows.append((abs(q["ayes"] - int(parts["ayes"])), abs(q["noes"] - int(parts["noes"])),
                             abs((q["ayes"] - q["noes"]) - (int(parts["ayes"]) - int(parts["noes"])))))
        if rows:
            lines.append(f"| {m} | {len(rows)} | {statistics.mean(r[0] for r in rows):.1f} | "
                         f"{statistics.mean(r[1] for r in rows):.1f} | {statistics.mean(r[2] for r in rows):.1f} |")
    if individual:
        lines += ["", "## Individual MP votes", "",
                  "Every sitting MP in every holdout division: aye, no or not voting. Lower is better for Brier and "
                  "log loss. Per-MP forecasts are written to a separate file, not the ledger (see notes).", "",
                  "| Model | MP-votes | 3-way Brier | Log loss | Accuracy | Votes-at-all Brier | Aye/No Brier (if voted) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m, r in individual.items():
            lines.append(f"| {m} | {r['mp_votes']} | {r['brier3']:.4f} | {r['log_loss']:.4f} | {r['accuracy']:.3f} | "
                         f"{r['attendance_brier']:.4f} | {r['side_brier']:.4f} |")
        lines += ["", "## Rebellions", "",
                  "MPs who voted against their party's line, where the party had one. A party's line is the lobby most "
                  "of its voting MPs used, judged after the event for scoring only. The score is the model's pre-vote "
                  "rebellion probability for that MP and kind of business. AUC 0.5 is no better than chance.", "",
                  "| Model | Votes on a line | Rebellions | AUC | Average precision | Brier |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for m, r in individual.items():
            auc_v = f"{r['rebellion_auc']:.3f}" if r["rebellion_auc"] is not None else "–"
            ap_v = f"{r['rebellion_ap']:.3f}" if r["rebellion_ap"] is not None else "–"
            lines.append(f"| {m} | {r['line_votes']} | {r['rebellions']} | {auc_v} | {ap_v} | "
                         f"{r['rebellion_brier']:.4f} |")

    for m in models:
        lines += ["", f"## Calibration: {m}", "",
                  "Probability given to the Ayes winning; one row per forecast, so counts add up to "
                  f"{len(by_model[m])}.", "",
                  "| Predicted | Count | Mean predicted | Observed |", "| --- | ---: | ---: | ---: |"]
        for b in outcome_calibration(by_model[m], "ayes", bins=10):
            if b.count:
                lines.append(f"| {b.lower:.1f}–{b.upper:.1f} | {b.count} | {b.mean_predicted:.3f} | "
                             f"{b.observed_rate:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshots", type=Path, required=True,
                        help="snapshot store holding both Parliaments' searches and 2024 division details")
    parser.add_argument("--ledger", type=Path, required=True, help="new backtest ledger file (must not exist)")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--mp-level", action="store_true",
                        help="add the S1 MP-level models (needs Members API histories in the snapshot store)")
    parser.add_argument("--mp-forecasts", type=Path, help="write per-MP forecasts here as JSON lines (new file)")
    args = parser.parse_args(argv)
    if args.ledger.exists():
        parser.error(f"{args.ledger} exists; a backtest writes a fresh ledger (records are immutable)")
    if args.mp_forecasts and args.mp_forecasts.exists():
        parser.error(f"{args.mp_forecasts} exists; forecasts are never overwritten")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)

    store = SnapshotStore(args.snapshots)
    divisions = divisions_from_snapshots(store)
    old = [d for d in divisions if d.occurred_at < PARLIAMENT_2024_START]
    new = [d for d in divisions if d.occurred_at >= PARLIAMENT_2024_START]
    details = details_from_snapshots(store)
    tallies = {k: party_tallies(v) for k, v in details.items()}

    old_history = [Past(d.division_id, d.occurred_at, categorise(d.title), decided_outcome(d)[0] == "ayes",
                        d.aye_count, d.no_count)
                   for d in old if decided_outcome(d)[0] is not None]
    tuning = tune_hierarchical(old_history)
    print(f"{len(old)} + {len(new)} divisions; tuned hierarchical prior strengths {tuning}")

    clock = SimClock()
    experiment = Experiment(tuning[0], tuning[1], tallies, clock=clock)
    roster = None
    if args.mp_level:
        roster = Roster(members_from_snapshots(store))
        if not roster.members:
            parser.error("--mp-level needs Members API histories in the snapshot store")
        experiment.mp_runs = {
            "mp-history": MPRun(MPHistoryModel(roster, details, individual=True)),
            "mp-party-average": MPRun(MPHistoryModel(roster, details, individual=False)),
        }
    notes = []
    for d in (d for d in new if d.aye_count == d.no_count):
        outcome, source = decided_outcome(d)
        if outcome:
            notes.append(f"Tie: division {d.division_id} ({d.title}) was {d.aye_count} to {d.no_count}. It resolves "
                         f"'{outcome}' on the Speaker's casting vote ({source.split(' ')[0]}). Ties are never annulled.")
        else:
            notes.append(f"Tie: division {d.division_id} ({d.title}) was {d.aye_count} to {d.no_count}. No casting "
                         "vote is recorded yet, so it stays unresolved and unscored. Ties are never annulled.")
    with Ledger(args.ledger, mode="backtest", clock=clock) as ledger:
        replay(divisions, ledger, clock, experiment)
        individual = None
        if roster is not None:
            days = {d.division_id: d.occurred_at.date() for d in new}
            individual = {name: individual_metrics(run.log, roster, details, days)
                          for name, run in experiment.mp_runs.items()}
            notes.append(
                "MP-level models: party membership on each day comes from the Members API's membership and party "
                f"histories ({len(roster.members)} MPs who voted at least once; MPs who never vote, such as Sinn "
                "Féin members and the Speaker, are not in the roster). Per-MP forecasts are not written to the "
                "ledger, which records one forecast per division; they go to a separate append-only file.")
        title = ("Phase 0.1 rerun with provenance and tie fixes, plus the S1 MP-level baseline"
                 if roster is not None else "Phase 0.1 backtest: beyond category prediction")
        report = render_report(ledger, tuning=tuning, tuning_n=len(old_history),
                               counts={"old": len(old), "new": len(new)},
                               detail_coverage=(sum(1 for d in new if d.division_id in tallies), len(new)),
                               title=title, notes=notes, individual=individual)
    if args.mp_forecasts and experiment.mp_runs:
        args.mp_forecasts.parent.mkdir(parents=True, exist_ok=True)
        with args.mp_forecasts.open("x", encoding="utf-8") as out:
            for name, run in experiment.mp_runs.items():
                for division_id, issued_at, per_mp in run.log:
                    out.write(json.dumps({
                        "model": name, "division_id": division_id, "issued_at": issued_at.isoformat(),
                        "mps": {str(mid): [f.party, round(f.p_aye, 4), round(f.p_no, 4), round(f.p_rebel, 4)]
                                for mid, f in per_mp.items()},
                    }) + "\n")
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
