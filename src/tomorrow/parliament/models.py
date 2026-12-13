"""Phase 0 forecasters for "do the Ayes win?".

Both are deliberately simple and fully transparent. They learn only from the
ledger as it stood at the forecast time (``LedgerSnapshot``), so they cannot
see any result that had not been recorded yet.

* ``base-rate``: overall share of past divisions the Ayes won (Laplace-smoothed).
  This is the bar any real model must clear.
* ``category-rate``: share of past divisions *of the same category* the Ayes
  won, shrunk towards the base rate when the category has little history.
  Projected ayes and noes are the category's average counts.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ledger import LedgerSnapshot

CATEGORY_TAG_PREFIX = "category:"


@dataclass(frozen=True)
class History:
    """Resolved divisions known at forecast time: (category, ayes_won, aye_count, no_count)."""

    rows: list[tuple[str, bool, float | None, float | None]]

    @classmethod
    def from_snapshot(cls, view: LedgerSnapshot, domain: str) -> "History":
        resolved = {r.question_id: r for r in view.resolutions() if not r.annulled}
        rows = []
        for q in view.questions(domain=domain):
            r = resolved.get(q.id)
            if r is None:
                continue
            category = next((t[len(CATEGORY_TAG_PREFIX):] for t in q.tags if t.startswith(CATEGORY_TAG_PREFIX)), "other")
            counts = _counts_from_notes(r.notes)
            rows.append((category, r.outcome == "ayes", *counts))
        return cls(rows)


def _counts_from_notes(notes: str) -> tuple[float | None, float | None]:
    # Resolutions record "ayes=NNN noes=NNN" in their notes.
    parts = dict(p.split("=", 1) for p in notes.split() if "=" in p)
    try:
        return float(parts["ayes"]), float(parts["noes"])
    except (KeyError, ValueError):
        return None, None


@dataclass(frozen=True)
class Prediction:
    p_ayes: float
    quantities: dict[str, float]
    rationale: str


def base_rate(history: History) -> Prediction:
    wins = sum(1 for _, won, _, _ in history.rows if won)
    n = len(history.rows)
    p = (wins + 1) / (n + 2)
    return Prediction(p, {}, f"Ayes won {wins} of {n} earlier divisions (Laplace-smoothed: {p:.2f}).")


def category_rate(history: History, category: str, *, prior_strength: float = 4.0) -> Prediction:
    prior = base_rate(history).p_ayes
    same = [row for row in history.rows if row[0] == category]
    wins = sum(1 for _, won, _, _ in same if won)
    n = len(same)
    p = (wins + prior_strength * prior) / (n + prior_strength)
    # Keep away from 0 and 1: a single surprise should not cost infinite log loss.
    p = min(max(p, 0.01), 0.99)
    quantities: dict[str, float] = {}
    counted = [(a, b) for _, _, a, b in same if a is not None and b is not None]
    if counted:
        quantities = {
            "ayes": round(sum(a for a, _ in counted) / len(counted)),
            "noes": round(sum(b for _, b in counted) / len(counted)),
        }
    return Prediction(
        p,
        quantities,
        f"Category '{category}': Ayes won {wins} of {n} earlier divisions; "
        f"shrunk towards the overall rate {prior:.2f} gives {p:.2f}.",
    )
