"""Connector for the UK Parliament Commons Votes API.

API: https://commonsvotes-api.parliament.uk/swagger/ui/index
Division times in the API are UK local time; they are converted to UTC here.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Callable, Iterator
from zoneinfo import ZoneInfo

from ..models import Evidence
from .snapshots import Snapshot, SnapshotStore

BASE_URL = "https://commonsvotes-api.parliament.uk/data"
USER_AGENT = "tomorrow-forecaster/0.0.1 (research)"
PAGE_SIZE = 25  # the API's maximum
UK = ZoneInfo("Europe/London")


@dataclass(frozen=True)
class Division:
    division_id: int
    number: int
    title: str
    occurred_at: datetime  # UTC
    aye_count: int
    no_count: int
    is_deferred: bool
    snapshot_sha256: str | None = None
    publication_updated: datetime | None = None
    retrieved_at: datetime | None = None  # when Tomorrow fetched the record this came from

    @property
    def ayes_won(self) -> bool | None:
        """None for a tie (decided by the Speaker's casting vote, not recorded here)."""
        if self.aye_count == self.no_count:
            return None
        return self.aye_count > self.no_count


def _parse_uk_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UK)
    return parsed.astimezone(timezone.utc)


def parse_division(item: dict, snapshot_sha256: str | None = None, retrieved_at: datetime | None = None) -> Division:
    """Parse one division object as returned by the search or detail endpoints."""
    updated = item.get("PublicationUpdated")
    return Division(
        division_id=int(item["DivisionId"]),
        number=int(item.get("Number") or 0),
        title=str(item.get("Title") or "").strip(),
        occurred_at=_parse_uk_time(item["Date"]),
        aye_count=int(item["AyeCount"]),
        no_count=int(item["NoCount"]),
        is_deferred=bool(item.get("IsDeferred", False)),
        snapshot_sha256=snapshot_sha256,
        publication_updated=_parse_uk_time(updated) if updated else None,
        retrieved_at=retrieved_at,
    )


# Ties are decided by the Speaker's casting vote, which the Commons Votes API does not record.
# Each entry is the declared decision and where it is documented. A tie not listed here stays
# unresolved: it is never annulled and never guessed.
CASTING_VOTES: dict[int, tuple[str, str]] = {
    # Division 386, 9 December 2025, UK-EU customs union (duty to negotiate): Ten Minute Rule Motion,
    # 100 to 100. The Speaker voted with the Ayes and the motion was agreed.
    2215: ("ayes", "https://www.theyworkforyou.com/divisions/pw-2025-12-09-386-commons"),
}

RESOLUTION_CRITERIA = (
    "Resolves 'ayes' if the recorded Aye count exceeds the No count in Commons division {id}, 'noes' if "
    "lower. On a tie it resolves by the Speaker's casting vote as declared in the House; until that "
    "decision is recorded from a documented source the question stays unresolved."
)


def decided_outcome(d: Division) -> tuple[str | None, str]:
    """The decision of the House and its source, or (None, reason) if it is not known."""
    if d.aye_count != d.no_count:
        return ("ayes" if d.aye_count > d.no_count else "noes"), f"{BASE_URL}/division/{d.division_id}.json"
    if d.division_id in CASTING_VOTES:
        outcome, source = CASTING_VOTES[d.division_id]
        return outcome, f"{source} (Speaker's casting vote; counts from {BASE_URL}/division/{d.division_id}.json)"
    return None, "tie; Speaker's casting vote not yet recorded"


def title_evidence(d: Division) -> Evidence:
    """The question's title as evidence, with its real provenance.

    We hold the title only from the Commons Votes record, published after the
    division and retrieved by us later. That it was on the order paper before
    the vote is assumed, not established, so the evidence is retrospective.
    """
    published = d.publication_updated or d.occurred_at
    return Evidence(
        source="Commons Votes API division record (title of the question put)",
        summary=d.title,
        url=f"{BASE_URL}/division/{d.division_id}.json",
        published_at=published,
        retrieved_at=max(d.retrieved_at or published, published),
        retrospective=True,
    )


Fetcher = Callable[[str], bytes]


def http_fetch(url: str, *, retries: int = 3) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


class CommonsVotesClient:
    def __init__(
        self,
        snapshots: SnapshotStore,
        *,
        fetch: Fetcher = http_fetch,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.snapshots = snapshots
        self.fetch = fetch
        self.clock = clock

    def _get(self, path: str, params: dict) -> tuple[object, Snapshot]:
        query = urllib.parse.urlencode(params)
        url = f"{BASE_URL}/{path}" + (f"?{query}" if query else "")
        body = self.fetch(url)
        snapshot = self.snapshots.put(url, body, self.clock())
        return json.loads(body), snapshot

    def divisions(self, start: date, end: date) -> Iterator[Division]:
        """All Commons divisions between ``start`` and ``end`` inclusive, paging through the search."""
        skip = 0
        while True:
            page, snapshot = self._get(
                "divisions.json/search",
                {
                    "queryParameters.startDate": start.isoformat(),
                    "queryParameters.endDate": end.isoformat(),
                    "queryParameters.skip": skip,
                    "queryParameters.take": PAGE_SIZE,
                },
            )
            if not isinstance(page, list):
                raise ValueError(f"unexpected response shape from divisions search: {type(page).__name__}")
            for item in page:
                yield parse_division(item, snapshot.sha256, snapshot.retrieved_at)
            if len(page) < PAGE_SIZE:
                return
            skip += PAGE_SIZE

    def division_detail(self, division_id: int) -> tuple[dict, Snapshot]:
        """One division with every member's recorded vote (the search omits them)."""
        item, snapshot = self._get(f"division/{int(division_id)}.json", {})
        if not isinstance(item, dict) or "DivisionId" not in item:
            raise ValueError(f"unexpected response shape for division {division_id}")
        return item, snapshot


@dataclass(frozen=True)
class MemberVote:
    member_id: int
    party: str
    vote: str  # "aye" or "no"; tellers are counted with their lobby


def parse_member_votes(item: dict) -> list[MemberVote]:
    """Recorded votes in a division detail response, tellers included."""
    out = []
    for key, vote in (("Ayes", "aye"), ("AyeTellers", "aye"), ("Noes", "no"), ("NoTellers", "no")):
        for member in item.get(key) or []:
            party = str(member.get("Party") or "Independent").strip() or "Independent"
            out.append(MemberVote(int(member["MemberId"]), party, vote))
    return out


def divisions_from_snapshots(store: SnapshotStore) -> list[Division]:
    """Rebuild the division list offline from previously stored search responses."""
    seen: dict[int, Division] = {}
    for snap in store.entries():
        if "divisions.json/search" not in snap.url:
            continue
        for item in snap.json():
            division = parse_division(item, snap.sha256, snap.retrieved_at)
            seen[division.division_id] = division
    return sorted(seen.values(), key=lambda d: (d.occurred_at, d.division_id))


def details_from_snapshots(store: SnapshotStore) -> dict[int, list[MemberVote]]:
    """Member votes by division id, rebuilt offline from stored detail responses."""
    out: dict[int, list[MemberVote]] = {}
    for snap in store.entries():
        if "/division/" not in snap.url:
            continue
        item = snap.json()
        out[int(item["DivisionId"])] = parse_member_votes(item)
    return out
