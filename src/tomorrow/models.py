"""Record types stored in the forecast ledger.

All records are frozen: once written to the ledger they never change. A revised
forecast is a new record with a higher version that points at the one it
supersedes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Mapping

from .errors import ValidationError
from .horizons import Horizon, horizon_for
from enum import Enum


class Method(str, Enum):
    """How a forecast was produced. Recorded so the approaches can be compared.

    BASELINE: statistical models of historical patterns.
    EVIDENCE_INFORMED: models that also use current news and real-world developments.
    REASONED: LLM forecasts that reason about more complex causal relationships.
    """

    BASELINE = "baseline"
    EVIDENCE_INFORMED = "evidence_informed"
    REASONED = "reasoned"

PROBABILITY_TOLERANCE = 1e-6


def require_aware(name: str, value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise ValidationError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError(f"{name} must be timezone-aware")
    return value


def _frozen_mapping(value: Mapping) -> Mapping:
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class Question:
    """A forecastable question with explicit, fixed resolution criteria.

    ``outcomes`` is the exhaustive, mutually exclusive set of answers, e.g.
    ``("passes", "fails")``. ``resolves_at`` is when the answer is expected to
    be known; it sets each forecast's lead time and horizon.
    """

    id: str
    title: str
    resolution_criteria: str
    outcomes: tuple[str, ...]
    domain: str
    resolves_at: datetime
    created_at: datetime
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValidationError("question id must be non-empty")
        if not self.title.strip():
            raise ValidationError("question title must be non-empty")
        if not self.resolution_criteria.strip():
            raise ValidationError("resolution_criteria must be non-empty")
        if not self.domain.strip():
            raise ValidationError("domain must be non-empty")
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        object.__setattr__(self, "tags", tuple(self.tags))
        if len(self.outcomes) < 2:
            raise ValidationError("a question needs at least two outcomes")
        if len(set(self.outcomes)) != len(self.outcomes):
            raise ValidationError("outcomes must be unique")
        if any(not o.strip() for o in self.outcomes):
            raise ValidationError("outcomes must be non-empty strings")
        require_aware("resolves_at", self.resolves_at)
        require_aware("created_at", self.created_at)


@dataclass(frozen=True)
class Evidence:
    """A piece of information a forecast relied on.

    ``published_at`` is when the information became public; ``retrieved_at``
    is when Tomorrow obtained it. Both must precede the forecast, which is how
    the ledger guards against hindsight leaking into a prediction.

    ``retrospective`` marks information whose availability *before* the
    forecast is assumed but not established: typically a historical record
    retrieved today for a backtest. Its timestamps are the real ones (when the
    record we hold was published and when we retrieved it), so they may be
    later than the forecast. Only a backtest ledger accepts it, and any
    forecast that uses it is itself retrospective.
    """

    source: str
    summary: str
    published_at: datetime
    retrieved_at: datetime
    url: str | None = None
    retrospective: bool = False

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValidationError("evidence source must be non-empty")
        require_aware("published_at", self.published_at)
        require_aware("retrieved_at", self.retrieved_at)
        if self.retrieved_at < self.published_at:
            raise ValidationError(
                f"evidence from {self.source!r} was retrieved before it was published"
            )


@dataclass(frozen=True)
class Forecast:
    """One immutable version of one model's forecast for one question.

    ``knowledge_cutoff`` is the latest moment of information the forecast was
    allowed to see. ``quantities`` holds optional point estimates that go with
    the probabilities, such as predicted ayes and noes for a division.
    """

    id: str
    question_id: str
    model: str
    model_version: str
    method: Method
    version: int
    issued_at: datetime
    knowledge_cutoff: datetime
    probabilities: Mapping[str, float]
    lead_time: timedelta
    horizon: Horizon
    evidence: tuple[Evidence, ...] = ()
    rationale: str = ""
    quantities: Mapping[str, float] = field(default_factory=dict)
    supersedes: str | None = None

    @property
    def retrospective(self) -> bool:
        """True if any evidence's pre-forecast availability is assumed rather than established."""
        return any(e.retrospective for e in self.evidence)

    def __post_init__(self) -> None:
        object.__setattr__(self, "probabilities", _frozen_mapping(self.probabilities))
        object.__setattr__(self, "quantities", _frozen_mapping(self.quantities))
        object.__setattr__(self, "evidence", tuple(self.evidence))


@dataclass(frozen=True)
class Resolution:
    """What actually happened.

    ``outcome`` is ``None`` when the question was annulled (for example a vote
    that was pulled); annulled questions are excluded from scoring.
    ``resolved_at`` is when the event happened; forecasts issued at or after it
    are never scored. ``recorded_at`` is when the ledger learned the result.
    """

    question_id: str
    outcome: str | None
    resolved_at: datetime
    recorded_at: datetime
    source: str
    notes: str = ""

    @property
    def annulled(self) -> bool:
        return self.outcome is None


def validate_probabilities(question: Question, probabilities: Mapping[str, float]) -> dict[str, float]:
    """Check a probability distribution against a question's outcomes."""
    probs = {str(k): float(v) for k, v in probabilities.items()}
    missing = set(question.outcomes) - set(probs)
    extra = set(probs) - set(question.outcomes)
    if missing or extra:
        raise ValidationError(
            f"probabilities must cover exactly the outcomes {list(question.outcomes)}; "
            f"missing={sorted(missing)} unknown={sorted(extra)}"
        )
    for outcome, p in probs.items():
        if math.isnan(p) or p < 0.0 or p > 1.0:
            raise ValidationError(f"probability for {outcome!r} must be in [0, 1], got {p}")
    total = sum(probs.values())
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValidationError(f"probabilities must sum to 1, got {total}")
    # Preserve the question's outcome order.
    return {o: probs[o] for o in question.outcomes}


def lead_time_and_horizon(question: Question, issued_at: datetime) -> tuple[timedelta, Horizon]:
    lead = question.resolves_at - issued_at
    return lead, horizon_for(lead)
