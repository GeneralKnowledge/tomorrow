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


def parse_division(item: dict, snapshot_sha256: str | None = None) -> Division:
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
                yield parse_division(item, snapshot.sha256)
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
            division = parse_division(item, snap.sha256)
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
