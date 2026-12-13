"""The forecast ledger: an append-only SQLite store of questions, forecasts and outcomes.

Principles enforced here:

* Every record is timestamped by the ledger's clock, not by the caller, so a
  forecast cannot be backdated.
* Records are immutable. SQLite triggers reject any UPDATE or DELETE; a revised
  forecast is appended as a new version that supersedes the previous one.
* A forecast records its knowledge cutoff, and every piece of evidence must have
  been published before that cutoff and retrieved before the forecast was issued.
* Questions carry explicit resolution criteria and a fixed set of outcomes.
* Forecasts from different models are stored side by side, never averaged away.
* Every forecast records its method (baseline, evidence-informed or reasoned).
* ``as_of(t)`` shows the ledger exactly as it stood at time ``t``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping

from .errors import ConflictError, LeakageError, NotFoundError, ValidationError
from .horizons import Horizon
from .models import (
    Evidence,
    Forecast,
    Method,
    Question,
    Resolution,
    lead_time_and_horizon,
    require_aware,
    validate_probabilities,
)

Clock = Callable[[], datetime]

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS questions (
    id                  TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    resolution_criteria TEXT NOT NULL,
    outcomes            TEXT NOT NULL,  -- JSON list
    domain              TEXT NOT NULL,
    tags                TEXT NOT NULL,  -- JSON list
    resolves_at         TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forecasts (
    seq              INTEGER PRIMARY KEY AUTOINCREMENT,
    id               TEXT NOT NULL UNIQUE,
    question_id      TEXT NOT NULL REFERENCES questions(id),
    model            TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    method           TEXT NOT NULL CHECK (method IN ('baseline', 'evidence_informed', 'reasoned')),
    version          INTEGER NOT NULL,
    issued_at        TEXT NOT NULL,
    knowledge_cutoff TEXT NOT NULL,
    probabilities    TEXT NOT NULL,  -- JSON object
    quantities       TEXT NOT NULL,  -- JSON object
    evidence         TEXT NOT NULL,  -- JSON list
    rationale        TEXT NOT NULL,
    supersedes       TEXT REFERENCES forecasts(id),
    UNIQUE (question_id, model, version)
);

CREATE INDEX IF NOT EXISTS forecasts_by_question ON forecasts (question_id, model, version);
CREATE INDEX IF NOT EXISTS forecasts_by_issued ON forecasts (issued_at);

CREATE TABLE IF NOT EXISTS resolutions (
    question_id TEXT PRIMARY KEY REFERENCES questions(id),
    outcome     TEXT,  -- NULL means annulled
    resolved_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    source      TEXT NOT NULL,
    notes       TEXT NOT NULL
);
"""

_IMMUTABLE_TABLES = ("questions", "forecasts", "resolutions")


def _immutability_triggers() -> str:
    statements = []
    for table in _IMMUTABLE_TABLES:
        for action in ("UPDATE", "DELETE"):
            statements.append(
                f"""
CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()}
BEFORE {action} ON {table}
BEGIN
    SELECT RAISE(ABORT, '{table} are immutable: {action} is not allowed');
END;"""
            )
    return "\n".join(statements)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_db(value: datetime) -> str:
    # Normalise to UTC with fixed precision so string comparison in SQL is chronological.
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _from_db(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


def _evidence_to_json(evidence: Iterable[Evidence]) -> str:
    return json.dumps(
        [
            {
                "source": e.source,
                "summary": e.summary,
                "url": e.url,
                "published_at": _to_db(e.published_at),
                "retrieved_at": _to_db(e.retrieved_at),
                "retrospective": e.retrospective,
            }
            for e in evidence
        ]
    )


def _evidence_from_json(raw: str) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(
            source=item["source"],
            summary=item["summary"],
            url=item["url"],
            published_at=_from_db(item["published_at"]),
            retrieved_at=_from_db(item["retrieved_at"]),
            retrospective=bool(item.get("retrospective", False)),
        )
        for item in json.loads(raw)
    )


class Ledger:
    """Append-only store of questions, forecast versions and resolutions.

    ``clock`` supplies every timestamp the ledger writes. Live use should keep
    the default (current UTC time). Backtests replaying history pass a simulated
    clock, and must open the ledger with ``mode="backtest"`` so that their
    forecasts can never be mistaken for live ones.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        mode: str = "live",
        clock: Clock = utc_now,
    ) -> None:
        if mode not in ("live", "backtest"):
            raise ValidationError("mode must be 'live' or 'backtest'")
        self._clock = clock
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._conn:
            self._conn.executescript(_SCHEMA + _immutability_triggers())
            stored = dict(self._conn.execute("SELECT key, value FROM meta").fetchall())
            if not stored:
                self._conn.executemany(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    [("schema_version", str(SCHEMA_VERSION)), ("mode", mode)],
                )
            elif stored.get("mode") != mode:
                raise ConflictError(
                    f"ledger at {path} was created in {stored.get('mode')!r} mode, opened as {mode!r}"
                )
        self.mode = mode

    # ------------------------------------------------------------------ basics

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def now(self) -> datetime:
        return require_aware("clock()", self._clock())

    # --------------------------------------------------------------- questions

    def add_question(
        self,
        *,
        id: str,
        title: str,
        resolution_criteria: str,
        outcomes: Iterable[str],
        domain: str,
        resolves_at: datetime,
        tags: Iterable[str] = (),
    ) -> Question:
        """Register a question. Its wording and outcomes can never change afterwards."""
        question = Question(
            id=id,
            title=title,
            resolution_criteria=resolution_criteria,
            outcomes=tuple(outcomes),
            domain=domain,
            resolves_at=resolves_at,
            created_at=self.now(),
            tags=tuple(tags),
        )
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        question.id,
                        question.title,
                        question.resolution_criteria,
                        json.dumps(list(question.outcomes)),
                        question.domain,
                        json.dumps(list(question.tags)),
                        _to_db(question.resolves_at),
                        _to_db(question.created_at),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"question {id!r} already exists") from exc
        return question

    def question(self, question_id: str) -> Question:
        row = self._conn.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"no question {question_id!r}")
        return self._question_from_row(row)

    def questions(self, *, domain: str | None = None) -> list[Question]:
        sql, args = "SELECT * FROM questions", ()
        if domain is not None:
            sql, args = sql + " WHERE domain = ?", (domain,)
        rows = self._conn.execute(sql + " ORDER BY created_at, id", args).fetchall()
        return [self._question_from_row(r) for r in rows]

    # --------------------------------------------------------------- forecasts

    def issue_forecast(
        self,
        *,
        question_id: str,
        model: str,
        model_version: str,
        method: Method | str,
        probabilities: Mapping[str, float],
        knowledge_cutoff: datetime | None = None,
        evidence: Iterable[Evidence] = (),
        rationale: str = "",
        quantities: Mapping[str, float] | None = None,
    ) -> Forecast:
        """Append a new forecast version for ``(question_id, model)``.

        The forecast is stamped with the ledger clock. ``knowledge_cutoff``
        defaults to the issue time; it may be earlier (for example a model run
        on yesterday's data) but never later.
        """
        if not model.strip():
            raise ValidationError("model must be non-empty")
        try:
            method = Method(method)
        except ValueError as exc:
            raise ValidationError(f"method must be one of {[m.value for m in Method]}") from exc
        question = self.question(question_id)
        issued_at = self.now()
        cutoff = issued_at if knowledge_cutoff is None else require_aware("knowledge_cutoff", knowledge_cutoff)
        evidence = tuple(evidence)
        probs = validate_probabilities(question, probabilities)
        quantities = {str(k): float(v) for k, v in (quantities or {}).items()}

        if cutoff > issued_at:
            raise LeakageError("knowledge_cutoff cannot be later than the time the forecast is issued")
        if issued_at < question.created_at:
            raise ValidationError("clock went backwards: forecast predates its question")
        for item in evidence:
            if item.retrospective:
                if self.mode != "backtest":
                    raise LeakageError(
                        f"evidence from {item.source!r} is retrospective; only a backtest ledger accepts it"
                    )
                continue  # real (later) timestamps kept; the forecast is labelled retrospective
            if item.published_at > cutoff:
                raise LeakageError(
                    f"evidence from {item.source!r} was published at {item.published_at.isoformat()}, "
                    f"after the knowledge cutoff {cutoff.isoformat()}"
                )
            if item.retrieved_at > issued_at:
                raise LeakageError(
                    f"evidence from {item.source!r} was retrieved after the forecast was issued"
                )

        resolution = self.resolution(question_id)
        if resolution is not None and issued_at >= resolution.resolved_at:
            raise LeakageError(f"question {question_id!r} has already resolved")

        with self._conn:
            previous = self._conn.execute(
                "SELECT id, version, issued_at FROM forecasts WHERE question_id = ? AND model = ? "
                "ORDER BY version DESC LIMIT 1",
                (question_id, model),
            ).fetchone()
            if previous is not None and issued_at < _from_db(previous["issued_at"]):
                raise ValidationError("clock went backwards: forecast predates its previous version")
            version = 1 if previous is None else previous["version"] + 1
            supersedes = None if previous is None else previous["id"]
            lead, horizon = lead_time_and_horizon(question, issued_at)
            forecast = Forecast(
                id=uuid.uuid4().hex,
                question_id=question_id,
                model=model,
                model_version=model_version,
                method=method,
                version=version,
                issued_at=issued_at,
                knowledge_cutoff=cutoff,
                probabilities=probs,
                lead_time=lead,
                horizon=horizon,
                evidence=evidence,
                rationale=rationale,
                quantities=quantities,
                supersedes=supersedes,
            )
            self._conn.execute(
                "INSERT INTO forecasts (id, question_id, model, model_version, method, version, issued_at, "
                "knowledge_cutoff, probabilities, quantities, evidence, rationale, supersedes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    forecast.id,
                    forecast.question_id,
                    forecast.model,
                    forecast.model_version,
                    forecast.method.value,
                    forecast.version,
                    _to_db(forecast.issued_at),
                    _to_db(forecast.knowledge_cutoff),
                    json.dumps(probs),
                    json.dumps(quantities),
                    _evidence_to_json(evidence),
                    forecast.rationale,
                    forecast.supersedes,
                ),
            )
        return forecast

    def forecast(self, forecast_id: str) -> Forecast:
        row = self._conn.execute("SELECT * FROM forecasts WHERE id = ?", (forecast_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"no forecast {forecast_id!r}")
        return self._forecast_from_row(row)

    def forecasts(
        self,
        *,
        question_id: str | None = None,
        model: str | None = None,
        issued_before: datetime | None = None,
    ) -> list[Forecast]:
        """Every forecast version matching the filters, oldest first.

        ``issued_before`` is inclusive: forecasts issued at exactly that time are returned.
        """
        clauses, args = [], []
        if question_id is not None:
            clauses.append("question_id = ?")
            args.append(question_id)
        if model is not None:
            clauses.append("model = ?")
            args.append(model)
        if issued_before is not None:
            clauses.append("issued_at <= ?")
            args.append(_to_db(require_aware("issued_before", issued_before)))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(f"SELECT * FROM forecasts{where} ORDER BY issued_at, seq", args).fetchall()
        return [self._forecast_from_row(r) for r in rows]

    def latest_forecasts(
        self, *, as_of: datetime | None = None, question_id: str | None = None
    ) -> list[Forecast]:
        """The newest version per (question, model), as it stood at ``as_of``."""
        latest: dict[tuple[str, str], Forecast] = {}
        for f in self.forecasts(question_id=question_id, issued_before=as_of):
            latest[(f.question_id, f.model)] = f
        return sorted(latest.values(), key=lambda f: (f.question_id, f.model))

    # ------------------------------------------------------------- resolutions

    def resolve(
        self,
        question_id: str,
        *,
        outcome: str | None,
        resolved_at: datetime,
        source: str,
        notes: str = "",
    ) -> Resolution:
        """Record what happened. Pass ``outcome=None`` to annul the question.

        A question resolves exactly once. ``resolved_at`` is when the event
        happened, which may be earlier than now; forecasts issued at or after it
        are excluded from scoring.
        """
        question = self.question(question_id)
        if outcome is not None and outcome not in question.outcomes:
            raise ValidationError(f"{outcome!r} is not an outcome of {question_id!r}")
        if not source.strip():
            raise ValidationError("a resolution must cite its source")
        recorded_at = self.now()
        resolved_at = require_aware("resolved_at", resolved_at)
        if resolved_at > recorded_at:
            raise ValidationError("cannot record a resolution for an event in the future")
        resolution = Resolution(
            question_id=question_id,
            outcome=outcome,
            resolved_at=resolved_at,
            recorded_at=recorded_at,
            source=source,
            notes=notes,
        )
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO resolutions VALUES (?, ?, ?, ?, ?, ?)",
                    (question_id, outcome, _to_db(resolved_at), _to_db(recorded_at), source, notes),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"question {question_id!r} is already resolved") from exc
        return resolution

    def resolution(self, question_id: str, *, as_of: datetime | None = None) -> Resolution | None:
        """The question's resolution, if one had been recorded by ``as_of``."""
        row = self._conn.execute("SELECT * FROM resolutions WHERE question_id = ?", (question_id,)).fetchone()
        if row is None:
            return None
        resolution = self._resolution_from_row(row)
        if as_of is not None and resolution.recorded_at > as_of:
            return None
        return resolution

    def resolutions(self, *, as_of: datetime | None = None) -> list[Resolution]:
        rows = self._conn.execute("SELECT * FROM resolutions ORDER BY recorded_at, question_id").fetchall()
        out = [self._resolution_from_row(r) for r in rows]
        if as_of is not None:
            out = [r for r in out if r.recorded_at <= as_of]
        return out

    # ------------------------------------------------------------ time travel

    def as_of(self, when: datetime) -> "LedgerSnapshot":
        """A read-only view of the ledger exactly as it stood at ``when``.

        Nothing written after ``when`` is visible: not later questions, not
        later forecast versions, and not results recorded later.
        """
        return LedgerSnapshot(self, require_aware("when", when))

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _question_from_row(row: sqlite3.Row) -> Question:
        return Question(
            id=row["id"],
            title=row["title"],
            resolution_criteria=row["resolution_criteria"],
            outcomes=tuple(json.loads(row["outcomes"])),
            domain=row["domain"],
            resolves_at=_from_db(row["resolves_at"]),
            created_at=_from_db(row["created_at"]),
            tags=tuple(json.loads(row["tags"])),
        )

    def _forecast_from_row(self, row: sqlite3.Row) -> Forecast:
        question = self.question(row["question_id"])
        issued_at = _from_db(row["issued_at"])
        lead, horizon = lead_time_and_horizon(question, issued_at)
        return Forecast(
            id=row["id"],
            question_id=row["question_id"],
            model=row["model"],
            model_version=row["model_version"],
            method=Method(row["method"]),
            version=row["version"],
            issued_at=issued_at,
            knowledge_cutoff=_from_db(row["knowledge_cutoff"]),
            probabilities=json.loads(row["probabilities"]),
            lead_time=lead,
            horizon=Horizon(horizon),
            evidence=_evidence_from_json(row["evidence"]),
            rationale=row["rationale"],
            quantities=json.loads(row["quantities"]),
            supersedes=row["supersedes"],
        )

    @staticmethod
    def _resolution_from_row(row: sqlite3.Row) -> Resolution:
        return Resolution(
            question_id=row["question_id"],
            outcome=row["outcome"],
            resolved_at=_from_db(row["resolved_at"]),
            recorded_at=_from_db(row["recorded_at"]),
            source=row["source"],
            notes=row["notes"],
        )


@dataclass(frozen=True)
class LedgerSnapshot:
    """The ledger as it stood at a past moment ("turn back the clock")."""

    ledger: Ledger
    when: datetime

    def questions(self, *, domain: str | None = None) -> list[Question]:
        return [q for q in self.ledger.questions(domain=domain) if q.created_at <= self.when]

    def forecasts(self, *, question_id: str | None = None, model: str | None = None) -> list[Forecast]:
        return self.ledger.forecasts(question_id=question_id, model=model, issued_before=self.when)

    def latest_forecasts(self, *, question_id: str | None = None) -> list[Forecast]:
        return self.ledger.latest_forecasts(as_of=self.when, question_id=question_id)

    def resolution(self, question_id: str) -> Resolution | None:
        return self.ledger.resolution(question_id, as_of=self.when)

    def resolutions(self) -> list[Resolution]:
        return self.ledger.resolutions(as_of=self.when)
