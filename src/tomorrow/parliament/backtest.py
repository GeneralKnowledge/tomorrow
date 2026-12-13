"""Phase 0 backtest: replay Commons divisions through the ledger in time order.

Each division becomes two timed events, replayed in time order:
  1. one hour before it: register the question ("Do the Ayes win?") and have
     each model read the ledger *as of that moment* and issue a forecast;
  2. fifteen minutes after it: record the result.

Run it:

    python -m tomorrow.parliament.backtest --start 2024-07-17 --end 2026-12-12 \\
        --ledger runs/phase0.sqlite3 --snapshots runs/snapshots --report runs/phase0-report.md

Add ``--offline`` to rebuild from stored snapshots without touching the network.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

from ..ledger import Ledger
from ..models import Method
from ..scoring import calibration, score_ledger, summarise
from .categories import categorise
from .commons_votes import (
    RESOLUTION_CRITERIA,
    CommonsVotesClient,
    Division,
    decided_outcome,
    divisions_from_snapshots,
    title_evidence,
)
from .models import CATEGORY_TAG_PREFIX, History, base_rate, category_rate
from .snapshots import SnapshotStore

DOMAIN = "uk-parliament"
LEAD = timedelta(hours=1)
MODELS = ("base-rate", "category-rate")
MODEL_VERSION = "0.1"


class SimClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def set(self, when: datetime) -> None:
        # The ledger itself rejects time going backwards for a model's versions;
        # this keeps the whole replay monotonic.
        self.now = max(self.now, when)


@dataclass
class BacktestResult:
    ledger: Ledger
    divisions: int
    forecasted: int
    unresolved: int  # ties whose casting-vote decision is not yet recorded


def question_id(d: Division) -> str:
    return f"commons-division-{d.division_id}"


RESULT_DELAY = timedelta(minutes=15)


def run_backtest(divisions: Iterable[Division], ledger: Ledger, clock: SimClock) -> BacktestResult:
    """Replay divisions as a stream of timed events.

    Each division produces a forecast event (one hour before) and a result
    event (15 minutes after). Events run in time order, so when divisions are
    close together a forecast only sees results recorded before it was issued.
    """
    ordered = sorted(divisions, key=lambda d: (d.occurred_at, d.division_id))
    events = []
    for d in ordered:
        events.append((d.occurred_at - LEAD, 0, d))  # 0: forecast before result at the same instant
        events.append((d.occurred_at + RESULT_DELAY, 1, d))
    events.sort(key=lambda e: (e[0], e[1], e[2].occurred_at, e[2].division_id))

    forecasted = unresolved = 0
    for when, kind, d in events:
        clock.set(when)
        if kind == 0:
            _forecast(d, ledger, clock)
            forecasted += 1
        else:
            outcome, source = decided_outcome(d)
            if outcome is None:
                unresolved += 1  # left open: a tie is not an annulment
                continue
            ledger.resolve(
                question_id(d),
                outcome=outcome,
                resolved_at=d.occurred_at,
                source=source + (f" (snapshot {d.snapshot_sha256[:12]})" if d.snapshot_sha256 else ""),
                notes=f"ayes={d.aye_count} noes={d.no_count}",
            )
    return BacktestResult(ledger, len(ordered), forecasted, unresolved)


def _forecast(d: Division, ledger: Ledger, clock: SimClock) -> None:
    issue_at = clock()
    category = categorise(d.title)
    q = ledger.add_question(
        id=question_id(d),
        title=f"Division {d.number}: {d.title}",
        resolution_criteria=RESOLUTION_CRITERIA.format(id=d.division_id),
        outcomes=("ayes", "noes"),
        domain=DOMAIN,
        resolves_at=d.occurred_at,
        tags=(f"{CATEGORY_TAG_PREFIX}{category}", "division", "backtest"),
    )
    history = History.from_snapshot(ledger.as_of(issue_at), DOMAIN)
    evidence = title_evidence(d)
    for model, prediction in (
        ("base-rate", base_rate(history)),
        ("category-rate", category_rate(history, category)),
    ):
        ledger.issue_forecast(
            question_id=q.id,
            model=model,
            model_version=MODEL_VERSION,
            method=Method.BASELINE,
            probabilities={"ayes": prediction.p_ayes, "noes": 1.0 - prediction.p_ayes},
            evidence=[evidence] if model == "category-rate" else [],
            rationale=prediction.rationale,
            quantities=prediction.quantities,
        )


def render_report(result: BacktestResult, *, start: date, end: date, warmup: int = 50) -> str:
    """Markdown report. The first ``warmup`` divisions are excluded so models have some history."""
    all_scored = score_ledger(result.ledger)
    resolved_order = {
        r.question_id: i for i, r in enumerate(sorted(result.ledger.resolutions(), key=lambda r: r.resolved_at))
    }
    scored = [s for s in all_scored if resolved_order[s.question.id] >= warmup]
    lines = [
        "# Phase 0 backtest: Commons divisions",
        "",
        f"Divisions {start.isoformat()} to {end.isoformat()}: {result.divisions} in total, "
        f"{result.unresolved} unresolved (ties without a recorded casting vote). "
        f"Scored after a warm-up of the first {warmup} divisions.",
        "",
        "This is a **backtest** (simulated clock, separate ledger), not live track record. It is "
        "**retrospective**: the category model reads each division's title from the Commons Votes record "
        "retrieved after the event. That the title was on the order paper before the vote is assumed, "
        "not established.",
        "",
        "## Scores by model",
        "",
        "| Model | Forecasts | Mean Brier | Mean log loss | Brier skill vs 50/50 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summarise(scored, by=("model",)):
        lines.append(
            f"| {row.group[0]} | {row.count} | {row.mean_brier:.4f} | {row.mean_log_loss:.4f} | {row.brier_skill:+.3f} |"
        )
    lines += ["", "## Category-rate model by category", "", "| Category | Forecasts | Mean Brier | Ayes won |",
              "| --- | ---: | ---: | ---: |"]
    by_cat: dict[str, list] = {}
    for s in scored:
        if s.model == "category-rate":
            cat = next(t for t in s.question.tags if t.startswith(CATEGORY_TAG_PREFIX))[len(CATEGORY_TAG_PREFIX):]
            by_cat.setdefault(cat, []).append(s)
    for cat, items in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        won = sum(1 for s in items if s.resolution.outcome == "ayes")
        lines.append(f"| {cat} | {len(items)} | {sum(s.brier for s in items) / len(items):.4f} | {won}/{len(items)} |")
    lines += ["", "## Calibration (category-rate)", "", "| Predicted | Count | Mean predicted | Observed |",
              "| --- | ---: | ---: | ---: |"]
    for b in calibration([s for s in scored if s.model == "category-rate"], bins=10):
        if b.count:
            lines.append(f"| {b.lower:.1f}–{b.upper:.1f} | {b.count} | {b.mean_predicted:.3f} | {b.observed_rate:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--ledger", type=Path, required=True, help="new backtest ledger file (must not exist)")
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--offline", action="store_true", help="use stored snapshots only")
    args = parser.parse_args(argv)

    if args.ledger.exists():
        parser.error(f"{args.ledger} exists; a backtest writes a fresh ledger (records are immutable)")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    store = SnapshotStore(args.snapshots)
    if args.offline:
        divisions = [d for d in divisions_from_snapshots(store) if args.start <= d.occurred_at.date() <= args.end]
    else:
        divisions = list(CommonsVotesClient(store).divisions(args.start, args.end))
    print(f"{len(divisions)} divisions")

    clock = SimClock(datetime(1900, 1, 1, tzinfo=timezone.utc))
    with Ledger(args.ledger, mode="backtest", clock=clock) as ledger:
        result = run_backtest(divisions, ledger, clock)
        report = render_report(result, start=args.start, end=args.end, warmup=args.warmup)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
