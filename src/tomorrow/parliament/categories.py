"""Classify a division by its title.

The title is printed on the order paper before the House divides, so using it
is not leakage. The category is a strong prior: government business usually
passes, opposition day motions and backbench amendments usually fail.
"""

from __future__ import annotations

import re

# First match wins, so more specific patterns come first.
CATEGORIES: tuple[tuple[str, re.Pattern], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        ("opposition_day", r"opposition day"),
        ("reasoned_amendment", r"reasoned amendment"),
        ("lords_amendment", r"lords? amendments?|lords reasons?|motion to disagree"),
        ("ten_minute_rule", r"ten minute rule"),
        ("programme_motion", r"programme (motion|\(no\.?\s*\d+\))|programme motion"),
        ("new_clause", r"new clause|\bnc\s?\d+"),
        ("new_schedule", r"new schedule"),
        ("delegated_legislation", r"\bregulations\b|statutory instrument|\border\s+\d{4}"),
        ("amendment", r"\bamendment"),
        ("second_reading", r"second reading"),
        ("third_reading", r"third reading"),
        ("estimates", r"estimates?"),
        ("money_or_ways_and_means", r"money resolution|ways and means|financial assistance"),
    )
)

OTHER = "other"


def categorise(title: str) -> str:
    for name, pattern in CATEGORIES:
        if pattern.search(title):
            return name
    return OTHER
