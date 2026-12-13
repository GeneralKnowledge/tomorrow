"""Scoring resolved forecasts: Brier score, log score and calibration.

Brier score here is the multi-outcome Brier score halved,

    0.5 * sum_i (p_i - o_i) ** 2

so it runs from 0 (perfect) to 1 (certain and wrong) and, for a yes/no
question, equals the familiar binary Brier score (p - o) ** 2. A forecaster
that always spreads probability evenly over k outcomes scores 0.5 * (1 - 1/k)
(0.25 for a binary question), which is the reference used for skill.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Iterable, Mapping, Sequence

from .errors import ValidationError
from .horizons import Horizon
from .ledger import Ledger
from .models import Forecast, Question, Resolution

LOG_SCORE_FLOOR = 1e-12


def brier_score(probabilities: Mapping[str, float], outcome: str) -> float:
    if outcome not in probabilities:
        raise ValidationError(f"outcome {outcome!r} not among forecast outcomes")
    return 0.5 * sum((p - (1.0 if o == outcome else 0.0)) ** 2 for o, p in probabilities.items())


def log_loss(probabilities: Mapping[str, float], outcome: str) -> float:
    """Negative natural log of the probability given to what happened (lower is better)."""
    if outcome not in probabilities:
        raise ValidationError(f"outcome {outcome!r} not among forecast outcomes")
    return -math.log(max(probabilities[outcome], LOG_SCORE_FLOOR))


def uniform_brier(n_outcomes: int) -> float:
    return 0.5 * (1.0 - 1.0 / n_outcomes)


@dataclass(frozen=True)
class ScoredForecast:
    forecast: Forecast
    question: Question
    resolution: Resolution
    brier: float
    log_loss: float
    reference_brier: float  # what an even split over the outcomes would have scored

    @property
    def model(self) -> str:
        return self.forecast.model

    @property
    def domain(self) -> str:
        return self.question.domain

    @property
    def horizon(self) -> Horizon:
        return self.forecast.horizon

    @property
    def lead_time_to_event(self) -> timedelta:
        """How far ahead of the actual event the forecast was issued."""
        return self.resolution.resolved_at - self.forecast.issued_at


def score_ledger(
    ledger: Ledger,
    *,
    final_only: bool = True,
    as_of: datetime | None = None,
    model: str | None = None,
    domain: str | None = None,
) -> list[ScoredForecast]:
    """Score every forecast on resolved, non-annulled questions.

    Only forecasts issued strictly before the event (``resolved_at``) count.
    With ``final_only`` (the default) each model is judged on its last version
    before the event; otherwise every version is scored, which shows whether
    forecasts sharpen as the event approaches. ``as_of`` scores the track
    record as it was known at that time.
    """
    scored: list[ScoredForecast] = []
    for resolution in ledger.resolutions(as_of=as_of):
        if resolution.annulled:
            continue
        question = ledger.question(resolution.question_id)
        if domain is not None and question.domain != domain:
            continue
        eligible = [
            f
            for f in ledger.forecasts(question_id=question.id, model=model)
            if f.issued_at < resolution.resolved_at
        ]
        if final_only:
            last: dict[str, Forecast] = {}
            for f in eligible:
                last[f.model] = f
            eligible = list(last.values())
        for f in eligible:
            scored.append(
                ScoredForecast(
                    forecast=f,
                    question=question,
                    resolution=resolution,
                    brier=brier_score(f.probabilities, resolution.outcome),
                    log_loss=log_loss(f.probabilities, resolution.outcome),
                    reference_brier=uniform_brier(len(question.outcomes)),
                )
            )
    return scored


@dataclass(frozen=True)
class ScoreSummary:
    group: tuple
    count: int
    mean_brier: float
    mean_log_loss: float
    brier_skill: float  # 1 - brier / even-split brier; > 0 beats an even split


_GROUPINGS: dict[str, Callable[[ScoredForecast], object]] = {
    "model": lambda s: s.model,
    "domain": lambda s: s.domain,
    "horizon": lambda s: s.horizon.value,
    "model_version": lambda s: s.forecast.model_version,
    "method": lambda s: s.forecast.method.value,
}


def summarise(scored: Iterable[ScoredForecast], by: Sequence[str] = ("model",)) -> list[ScoreSummary]:
    """Mean scores grouped by any of: model, model_version, method, domain, horizon."""
    unknown = [k for k in by if k not in _GROUPINGS]
    if unknown:
        raise ValidationError(f"cannot group by {unknown}; choose from {sorted(_GROUPINGS)}")
    groups: dict[tuple, list[ScoredForecast]] = defaultdict(list)
    for s in scored:
        groups[tuple(_GROUPINGS[k](s) for k in by)].append(s)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        items = groups[key]
        n = len(items)
        mean_brier = sum(s.brier for s in items) / n
        mean_ref = sum(s.reference_brier for s in items) / n
        out.append(
            ScoreSummary(
                group=key,
                count=n,
                mean_brier=mean_brier,
                mean_log_loss=sum(s.log_loss for s in items) / n,
                brier_skill=1.0 - mean_brier / mean_ref,
            )
        )
    return out


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float | None
    observed_rate: float | None


def calibration(scored: Iterable[ScoredForecast], bins: int = 10) -> list[CalibrationBin]:
    """Reliability table: of the things given ~70%, did ~70% happen?

    Every (outcome, probability) pair in every scored forecast is one
    observation, so a binary 76% "passes" forecast also contributes a 24%
    "fails" observation. Empty bins are returned with ``None`` rates.
    """
    if bins < 1:
        raise ValidationError("bins must be at least 1")
    totals = [[0, 0.0, 0] for _ in range(bins)]  # count, sum predicted, hits
    for s in scored:
        for outcome, p in s.forecast.probabilities.items():
            index = min(int(p * bins), bins - 1)
            totals[index][0] += 1
            totals[index][1] += p
            totals[index][2] += 1 if outcome == s.resolution.outcome else 0
    out = []
    for i, (count, sum_p, hits) in enumerate(totals):
        out.append(
            CalibrationBin(
                lower=i / bins,
                upper=(i + 1) / bins,
                count=count,
                mean_predicted=sum_p / count if count else None,
                observed_rate=hits / count if count else None,
            )
        )
    return out


def outcome_calibration(scored: Iterable[ScoredForecast], outcome: str, bins: int = 10) -> list[CalibrationBin]:
    """Reliability table for one named outcome only, e.g. "ayes".

    Unlike ``calibration``, each forecast contributes exactly one observation
    (the probability it gave ``outcome``), so bin counts add up to the number
    of forecasts. Forecasts whose question has no such outcome are skipped.
    """
    if bins < 1:
        raise ValidationError("bins must be at least 1")
    totals = [[0, 0.0, 0] for _ in range(bins)]
    for s in scored:
        if outcome not in s.forecast.probabilities:
            continue
        p = s.forecast.probabilities[outcome]
        index = min(int(p * bins), bins - 1)
        totals[index][0] += 1
        totals[index][1] += p
        totals[index][2] += 1 if s.resolution.outcome == outcome else 0
    return [
        CalibrationBin(
            lower=i / bins,
            upper=(i + 1) / bins,
            count=count,
            mean_predicted=sum_p / count if count else None,
            observed_rate=hits / count if count else None,
        )
        for i, (count, sum_p, hits) in enumerate(totals)
    ]
