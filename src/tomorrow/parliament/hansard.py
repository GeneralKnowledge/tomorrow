"""Read Commons debates from a Hansard text mirror and attribute speeches to MPs.

The official Hansard API is not reachable from the environment this was built
in, so the reader takes the Open Parliament Licence text mirror published on
Hugging Face as ``JayJayThrowThrow/uk-parliament-hansard-modern`` (one row per
debate, ``text`` column, built from the Parliament APIs; it ends on
18 December 2025). Any source that yields the same debate text can be swapped in.

Each debate starts ``[Commons] [YYYY-MM-DD] Title``. Speeches are paragraphs
that open ``Speaker label: ``. A division appears as a line
``number|HH:MM|ayes|noes| The House divided: ...``. The reader keeps only the
division number and time from that line: the counts are the result, so they
are dropped on read and never reach the claim extractor.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence
from zoneinfo import ZoneInfo

from .commons_votes import Division

UK = ZoneInfo("Europe/London")
HEADER = re.compile(r"^\[(Commons|Lords)\] \[(\d{4}-\d\d-\d\d)\] ?(.*)")
MARKER = re.compile(r"^(\d+)\|(\d\d:\d\d|0)\|\d+\|\d+\|.*$")
SPEAKER = re.compile(r"^([^:\n]{2,200}?): (.*)$", re.S)
NOT_MEMBERS = re.compile(r"speaker|chair|^hon\.? members|^an hon\.? member|^several hon|^members", re.I)
TITLES = re.compile(r"^(?:the\s+)?(?:rt\.?\s+hon\.?\s+)?(?:mr|mrs|ms|miss|mx|dr|sir|dame|lord|lady|professor|prof)\.?\s+", re.I)


@dataclass(frozen=True)
class Speech:
    label: str
    text: str


@dataclass(frozen=True)
class DivisionMark:
    number: int
    time: str  # "HH:MM" UK time, or "0" for a deferred division


@dataclass(frozen=True)
class Debate:
    sitting: date
    title: str
    items: tuple[Speech | DivisionMark, ...]

    def marks(self) -> list[DivisionMark]:
        return [i for i in self.items if isinstance(i, DivisionMark)]


def parse_debate(text: str) -> Debate | None:
    """Parse one Commons debate; None for Lords debates or debates without a division."""
    lines = text.split("\n")
    head = HEADER.match(lines[0]) if lines else None
    if head is None or head.group(1) != "Commons":
        return None
    items: list[Speech | DivisionMark] = []
    current: list[str] = []
    label: str | None = None

    def flush() -> None:
        nonlocal current
        if label is not None and current:
            items.append(Speech(label, " ".join(current)))
        current = []

    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        mark = MARKER.match(line)
        if mark:
            flush()
            label = None  # procedure follows a division; a new speech needs a new label
            items.append(DivisionMark(int(mark.group(1)), mark.group(2)))
            continue
        speaker = SPEAKER.match(line)
        if speaker and _looks_like_label(speaker.group(1)):
            flush()
            label = speaker.group(1).strip()
            current = [speaker.group(2)]
        elif label is not None:
            current.append(line)
    flush()
    debate = Debate(date.fromisoformat(head.group(2)), head.group(3).strip(), tuple(items))
    return debate if debate.marks() else None


def _looks_like_label(label: str) -> bool:
    if len(label.split()) > 30 or label.endswith((".", ",")):
        return False
    return label[:1].isupper() and not label.startswith(("Question", "That ", "Amendment", "Clause", "New clause",
                                                          "Motion", "Resolved", "Ordered"))


def read_debates(paths: Sequence[Path]) -> Iterator[Debate]:
    """Commons debates with at least one division, from parquet shards or a JSONL cache of ``{"text": ...}``."""
    for path in paths:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq  # optional dependency, only needed for the raw shards

            for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if text and text.startswith("[Commons]"):
                        debate = parse_debate(text)
                        if debate:
                            yield debate
        else:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    debate = parse_debate(json.loads(line)["text"])
                    if debate:
                        yield debate


# ------------------------------------------------------------- linking


def link_divisions(debate: Debate, divisions_by_number: Mapping[tuple[int, date], Division]) -> dict[int, Division]:
    """Map each division mark (by position in ``debate.items``) to the Commons Votes division.

    Matching uses only the division number and the sitting date (or the next
    day, for divisions after midnight), never the counts.
    """
    out = {}
    for pos, item in enumerate(debate.items):
        if not isinstance(item, DivisionMark) or item.time == "0":
            continue  # deferred divisions are not preceded by their debate
        for day in (debate.sitting, debate.sitting + timedelta(days=1)):
            d = divisions_by_number.get((item.number, day))
            if d is not None and not d.is_deferred:
                out[pos] = d
                break
    return out


def index_divisions(divisions: Iterable[Division]) -> dict[tuple[int, date], Division]:
    return {(d.number, d.occurred_at.astimezone(UK).date()): d for d in divisions}


# ------------------------------------------------------------- speakers


def normalise_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = TITLES.sub("", name.strip())
    name = TITLES.sub("", name)
    return re.sub(r"[^a-z ]", "", name.lower().replace("-", " ")).strip()


@dataclass(frozen=True)
class Member:
    member_id: int
    name: str
    party: str


class MemberIndex:
    """Names to MPs, built from division records (every sitting MP appears in each one)."""

    def __init__(self) -> None:
        self._by_name: dict[str, dict[int, tuple[datetime, str, str]]] = {}

    def add_division(self, item: dict, when: datetime) -> None:
        for key in ("Ayes", "Noes", "AyeTellers", "NoTellers", "NoVoteRecorded"):
            for m in item.get(key) or []:
                name = normalise_name(str(m.get("Name") or ""))
                if not name:
                    continue
                seen = self._by_name.setdefault(name, {})
                party = str(m.get("Party") or "Independent")
                prev = seen.get(int(m["MemberId"]))
                if prev is None or abs((when - prev[0]).days) > 0:
                    seen[int(m["MemberId"])] = (when, party, str(m.get("Name")))

    def resolve(self, label: str, when: datetime) -> Member | None:
        """The MP a speaker label refers to at ``when``, or None if it is not one MP."""
        if NOT_MEMBERS.search(label.split("(")[0]):
            return None
        candidates = []
        parens = re.findall(r"\(([^()]*)\)", label)
        if label.startswith("The ") and parens:
            candidates.append(parens[-1])
        candidates.append(label.split("(")[0])
        for raw in candidates:
            found = self._by_name.get(normalise_name(raw))
            if found:
                member_id, (seen, party, name) = min(found.items(), key=lambda kv: abs((when - kv[1][0]).total_seconds()))
                if abs((when - seen).days) <= 400:
                    return Member(member_id, name, party)
        return None


def is_office_label(label: str) -> bool:
    """Ministers speak as 'The <office> (<Name>)'. Speakers' and chairs' labels are excluded."""
    return label.startswith("The ") and "(" in label and not NOT_MEMBERS.search(label.split("(")[0])
