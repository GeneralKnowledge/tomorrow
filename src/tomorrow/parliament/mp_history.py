"""S1 at MP level: each MP's vote from their party's line and their own record.

This is the voting-history baseline from docs/DIGITAL_TWIN.md that individual
MP twins (S2) and the full simulation (S3) have to beat. It is a
``baseline`` method: no news, speeches or other current evidence.

For a division of a given category, at forecast time:

1. **Party line.** Each party's state (aye, no or not voting as a party) comes
   from the party-bloc state model: the largest party's state for this kind of
   business, and every other party's state given the largest party's. The
   whip is never read from the division being forecast.
2. **Who is an MP, and in which party.** The roster at the forecast time comes
   from the Members API's membership and party histories, so by-elections,
   suspended whips and defections are reflected from the day they happened.
3. **Each MP's record.** From resolved divisions only: how often the MP votes
   when their party has a line, how often they vote against it (overall and for
   this family of business), and when their party has no line, how often they
   vote and whether they side with the largest party. Every rate is shrunk
   towards the party's pooled rate, so a new MP starts as a typical member.

Summing over MPs gives the division forecast and projected counts.
``individual=False`` gives every MP their party's pooled rates instead: the
party-average benchmark that individual records have to beat.

Limits: an MP not voting may be absent, paired, abstaining or a teller-less
non-participant. The records can't tell these apart, so "not voting" is one
outcome. Votes within a party are treated as independent once the party's
state is drawn, which understates the spread on free votes.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Iterable, Mapping

from .commons_votes import MemberVote
from .snapshots import SnapshotStore

STATES = ("aye", "no", "out")
NO_LINE = "Independent"  # independents have no whip, so never a party line
LINE_THRESHOLD = 0.25  # a party is "out" if fewer than this share of its sitting MPs voted


@dataclass(frozen=True)
class Spell:
    start: date
    end: date | None
    value: str

    def covers(self, day: date) -> bool:
        return self.start <= day and (self.end is None or day <= self.end)


@dataclass(frozen=True)
class Membership:
    member_id: int
    commons: tuple[Spell, ...]  # value: constituency
    parties: tuple[Spell, ...]  # value: party name

    def sitting(self, day: date) -> bool:
        return any(s.covers(day) for s in self.commons)

    def party(self, day: date) -> str | None:
        # The latest-starting spell wins where spells overlap on a changeover day.
        current = [s for s in self.parties if s.covers(day)]
        return normalise_party(max(current, key=lambda s: s.start).value) if current else None


PARTY_ALIASES = {"Labour (Co-op)": "Labour", "Labour/Co-operative": "Labour"}


def normalise_party(name: str) -> str:
    return PARTY_ALIASES.get(name, name)


def _day(value: str | None) -> date | None:
    return datetime.fromisoformat(value).date() if value else None


def parse_member_history(value: Mapping) -> Membership:
    commons = tuple(
        Spell(_day(h["membershipStartDate"]), _day(h.get("membershipEndDate")), str(h.get("membershipFrom") or ""))
        for h in value.get("houseMembershipHistory") or []
        if h.get("house") == 1 and h.get("membershipStartDate")
    )
    parties = tuple(
        Spell(_day(p["startDate"]), _day(p.get("endDate")), str(p["party"]["name"]))
        for p in value.get("partyHistory") or []
        if p.get("startDate") and p.get("party")
    )
    return Membership(int(value["id"]), commons, parties)


def members_from_snapshots(store: SnapshotStore) -> dict[int, Membership]:
    """Membership and party histories from stored Members API ``Members/History`` responses."""
    out: dict[int, Membership] = {}
    for snap in store.entries():
        if "Members/History" not in snap.url:
            continue
        for item in snap.json():
            m = parse_member_history(item["value"])
            out[m.member_id] = m
    return out


class Roster:
    def __init__(self, members: Mapping[int, Membership]) -> None:
        self.members = members
        self._cache: dict[date, dict[int, str]] = {}

    def on(self, day: date) -> dict[int, str]:
        """Sitting MPs and their party on ``day``."""
        if day not in self._cache:
            out = {}
            for mid, m in self.members.items():
                if m.sitting(day):
                    out[mid] = m.party(day) or NO_LINE
            self._cache[day] = out
        return self._cache[day]


def actual_party_states(roster: Mapping[int, str], votes: Iterable[MemberVote]) -> dict[str, str]:
    """Each party's state in a division, judged against its sitting MPs."""
    size: dict[str, int] = defaultdict(int)
    for party in roster.values():
        size[party] += 1
    lobby: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for v in votes:
        party = roster.get(v.member_id)
        if party is not None:
            lobby[party][0 if v.vote == "aye" else 1] += 1
    out = {}
    for party, n in size.items():
        a, no = lobby[party]
        if party == NO_LINE or a + no < max(1.0, LINE_THRESHOLD * n):
            out[party] = "out"
        else:
            out[party] = "aye" if a >= no else "no"
    return out


@dataclass
class Rates:
    """Counters for one MP or one party."""

    line_n: int = 0  # divisions where their party had a line
    line_voted: int = 0
    line_rebel: int = 0  # voted against the line
    family_voted: dict = field(default_factory=lambda: defaultdict(int))
    family_rebel: dict = field(default_factory=lambda: defaultdict(int))
    free_n: int = 0  # divisions where their party had no line
    free_voted: int = 0
    free_lead_n: int = 0  # free votes cast while the largest party had a line
    free_with_lead: int = 0


def _shrink(hits: float, n: float, prior: float, strength: float) -> float:
    return (hits + strength * prior) / (n + strength)


@dataclass
class MPForecast:
    """One MP's forecast for one division."""

    party: str
    p_aye: float
    p_no: float
    p_rebel: float  # P(votes against their party's line | votes and the party has a line)

    @property
    def p_out(self) -> float:
        return max(0.0, 1.0 - self.p_aye - self.p_no)


@dataclass
class MPHistoryModel:
    roster: Roster
    votes: Mapping[int, list[MemberVote]]  # by division id; only resolved ones are ever read
    individual: bool = True
    k_attendance: float = 10.0
    k_rebellion: float = 20.0
    k_family: float = 10.0
    simulations: int = 300
    seed: int = 20241217
    _seen: set = field(default_factory=set)
    _mp: dict = field(default_factory=lambda: defaultdict(Rates))
    _party: dict = field(default_factory=lambda: defaultdict(Rates))
    _all: Rates = field(default_factory=Rates)

    # ------------------------------------------------------------- learning

    def learn(self, division_id: int, day: date, family: str) -> None:
        """Add one resolved division's votes to the counters. Order does not matter."""
        if division_id in self._seen or division_id not in self.votes:
            return
        self._seen.add(division_id)
        sitting = self.roster.on(day)
        cast = {v.member_id: v.vote for v in self.votes[division_id]}
        states = actual_party_states(sitting, self.votes[division_id])
        lead = _largest(sitting)
        lead_state = states.get(lead, "out")
        for mid, party in sitting.items():
            vote = cast.get(mid)
            line = states.get(party, "out")
            for r in (self._mp[mid], self._party[party], self._all):
                if line != "out":
                    r.line_n += 1
                    if vote is not None:
                        r.line_voted += 1
                        r.family_voted[family] += 1
                        if vote != line:
                            r.line_rebel += 1
                            r.family_rebel[family] += 1
                else:
                    r.free_n += 1
                    if vote is not None:
                        r.free_voted += 1
                        if lead_state != "out":
                            r.free_lead_n += 1
                            r.free_with_lead += vote == lead_state

    def _rates(self, mid: int, party: str, family: str) -> tuple[float, float, float, float]:
        """(attend with a line, rebel, attend without a line, side with the largest party)."""
        a, p = self._all, self._party[party]
        att = _shrink(p.line_voted, p.line_n, _shrink(a.line_voted, a.line_n, 0.7, 2), self.k_attendance)
        reb = _shrink(p.line_rebel, p.line_voted, _shrink(a.line_rebel, a.line_voted, 0.02, 2), self.k_rebellion)
        free_att = _shrink(p.free_voted, p.free_n, _shrink(a.free_voted, a.free_n, 0.3, 2), self.k_attendance)
        with_lead = _shrink(p.free_with_lead, p.free_lead_n, 0.5, self.k_attendance)
        if self.individual:
            m = self._mp[mid]
            att = _shrink(m.line_voted, m.line_n, att, self.k_attendance)
            reb = _shrink(m.line_rebel, m.line_voted, reb, self.k_rebellion)
            reb = _shrink(m.family_rebel[family], m.family_voted[family], reb, self.k_family)
            free_att = _shrink(m.free_voted, m.free_n, free_att, self.k_attendance)
            with_lead = _shrink(m.free_with_lead, m.free_lead_n, with_lead, self.k_attendance)
        return att, reb, free_att, with_lead

    # ----------------------------------------------------------- forecasting

    def predict(self, day: date, family: str, party_states, *, salt: int = 0):
        """Division forecast and per-MP forecasts.

        ``party_states`` is a ``PartyStates`` from the party-bloc model (or
        None before any history), giving the largest party's state and every
        other party's state conditional on it.
        Returns (p_ayes, expected ayes, expected noes, {member_id: MPForecast}).
        """
        sitting = self.roster.on(day)
        lead = party_states.lead if party_states else _largest(sitting)
        p_lead = party_states.p_lead if party_states else {s: 1 / 3 for s in STATES}
        by_party: dict[str, list[int]] = defaultdict(list)
        for mid, party in sitting.items():
            by_party[party].append(mid)

        def party_dist(party: str, ls: str) -> dict[str, float]:
            if party == NO_LINE:
                return {"aye": 0.0, "no": 0.0, "out": 1.0}
            if party == lead:
                return {s: 1.0 if s == ls else 0.0 for s in STATES}
            if party_states and (party, ls) in party_states.conditional:
                return party_states.conditional[party, ls]
            return {s: 1 / 3 for s in STATES}

        rates = {mid: self._rates(mid, party, family) for mid, party in sitting.items()}
        per_mp: dict[int, list[float]] = {mid: [0.0, 0.0] for mid in sitting}
        # Per (lead state, party, party state): mean ayes, mean noes, variance of ayes - noes.
        agg: dict[tuple[str, str, str], tuple[float, float, float]] = {}
        for ls in STATES:
            for party, mids in by_party.items():
                dist = party_dist(party, ls)
                for s in STATES:
                    ma = mn = var = 0.0
                    for mid in mids:
                        att, reb, free_att, with_lead = rates[mid]
                        if s != "out":
                            same = att * (1 - reb)
                            pa, pn = (same, att - same) if s == "aye" else (att - same, same)
                        elif ls != "out":
                            pa = free_att * with_lead if ls == "aye" else free_att * (1 - with_lead)
                            pn = free_att - pa
                        else:
                            pa = pn = free_att / 2
                        ma += pa
                        mn += pn
                        var += pa + pn - (pa - pn) ** 2
                        w = p_lead[ls] * dist[s]
                        per_mp[mid][0] += w * pa
                        per_mp[mid][1] += w * pn
                    agg[ls, party, s] = (ma, mn, var)

        rng = random.Random(self.seed + salt)
        p_win = exp_a = exp_n = 0.0
        for ls in STATES:
            if p_lead[ls] == 0:
                continue
            wins = 0.0
            for _ in range(self.simulations):
                mean = var = 0.0
                for party in by_party:
                    s = _draw(rng, party_dist(party, ls))
                    ma, mn, v = agg[ls, party, s]
                    mean += ma - mn
                    var += v
                wins += _phi(mean / math.sqrt(var)) if var > 0 else (1.0 if mean > 0 else 0.5 if mean == 0 else 0.0)
            p_win += p_lead[ls] * wins / self.simulations
            for party in by_party:
                dist = party_dist(party, ls)
                for s in STATES:
                    ma, mn, _ = agg[ls, party, s]
                    exp_a += p_lead[ls] * dist[s] * ma
                    exp_n += p_lead[ls] * dist[s] * mn
        forecasts = {
            mid: MPForecast(sitting[mid], pa, pn, rates[mid][1]) for mid, (pa, pn) in per_mp.items()
        }
        return p_win, exp_a, exp_n, forecasts


def _largest(sitting: Mapping[int, str]) -> str:
    size: dict[str, int] = defaultdict(int)
    for party in sitting.values():
        if party != NO_LINE:
            size[party] += 1
    return max(size, key=lambda k: (size[k], k)) if size else NO_LINE


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _draw(rng: random.Random, probs: Mapping[str, float]) -> str:
    x = rng.random()
    for s in ("aye", "no"):
        x -= probs[s]
        if x < 0:
            return s
    return "out"


# -------------------------------------------------------------- evaluation


def auc(scores: list[float], labels: list[bool]) -> float | None:
    """Area under the ROC curve (ties count half). None if only one class is present."""
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if labels[order[k]])
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def average_precision(scores: list[float], labels: list[bool]) -> float | None:
    pos = sum(labels)
    if not pos:
        return None
    hits = 0
    total = 0.0
    for rank, i in enumerate(sorted(range(len(scores)), key=lambda i: -scores[i]), start=1):
        if labels[i]:
            hits += 1
            total += hits / rank
    return total / pos
