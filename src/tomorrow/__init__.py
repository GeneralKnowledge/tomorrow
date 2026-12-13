"""Tomorrow: a continuous forecasting system.

This package currently holds the foundation every other part builds on: the
forecast ledger (immutable, versioned, leakage-guarded forecasts) and the
scoring that turns resolved forecasts into a track record.
"""

from .errors import ConflictError, LeakageError, LedgerError, NotFoundError, ValidationError
from .horizons import Horizon, horizon_for
from .ledger import Ledger, LedgerSnapshot
from .models import Evidence, Forecast, Method, Question, Resolution
from .scoring import (
    CalibrationBin,
    ScoredForecast,
    ScoreSummary,
    brier_score,
    calibration,
    log_loss,
    score_ledger,
    summarise,
)

__all__ = [
    "CalibrationBin",
    "ConflictError",
    "Evidence",
    "Forecast",
    "Horizon",
    "LeakageError",
    "Ledger",
    "Method",
    "LedgerError",
    "LedgerSnapshot",
    "NotFoundError",
    "Question",
    "Resolution",
    "ScoreSummary",
    "ScoredForecast",
    "ValidationError",
    "brier_score",
    "calibration",
    "horizon_for",
    "log_loss",
    "score_ledger",
    "summarise",
]
