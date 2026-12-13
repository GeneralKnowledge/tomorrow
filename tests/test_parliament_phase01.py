"""Phase 0.1 tests. All division data here is synthetic test input, not real votes."""

from datetime import datetime, timedelta, timezone

from tomorrow import Ledger, score_ledger
from tomorrow.parliament.commons_votes import Division, parse_member_votes
from tomorrow.parliament.phase01 import (
    PARLIAMENT_2024_START,
    Experiment,
    PartyBloc,
    Past,
    SimClock,
    hierarchical_category,
    history_from_view,
    party_tallies,
    question_id,
    render_report,
    replay,
    tune_hierarchical,
)
from tomorrow.scoring import calibration, outcome_calibration

T0 = datetime(2025, 1, 6, 18, tzinfo=timezone.utc)


def past(i: int, category: str, won: bool, start: datetime = T0) -> Past:
    return Past(i, start + timedelta(days=i), category, won, 340 if won else 170, 170 if won else 340)


def test_hierarchical_borrows_from_family_for_rare_categories():
    history = [past(i, "second_reading", True) for i in range(20)] + [past(20 + i, "opposition_day", False) for i in range(20)]
    # One third reading seen: borrows from government business (all passed), not the 50% overall rate.
    history.append(past(40, "third_reading", True))
    rare = hierarchical_category(history, "third_reading", k_family=2, k_category=4)
    assert rare.p_ayes > 0.85
    unseen = hierarchical_category(history, "programme_motion", k_family=2, k_category=4)
    assert unseen.p_ayes > 0.85  # never seen, but it is government business
    assert hierarchical_category(history, "ten_minute_rule", k_family=2, k_category=4).p_ayes < 0.7


def test_tune_hierarchical_uses_one_step_ahead_forecasts():
    history = [past(i, "second_reading" if i % 2 else "opposition_day", bool(i % 2)) for i in range(30)]
    kf, kc, brier = tune_hierarchical(history, grid=(1, 8))
    assert kc == 1  # categories here are perfectly informative, so weak shrinkage wins
    assert 0 < brier < 0.25


def test_parse_member_votes_counts_tellers():
    item = {"Ayes": [{"MemberId": 1, "Party": "Labour (Co-op)"}], "AyeTellers": [{"MemberId": 2, "Party": "Labour"}],
            "Noes": [{"MemberId": 3, "Party": "Conservative"}], "NoTellers": None}
    votes = parse_member_votes(item)
    assert [v.vote for v in votes] == ["aye", "aye", "no"]
    assert party_tallies(votes) == {"Labour": (2, 0), "Conservative": (0, 1)}


def synthetic_tallies(history: list[Past]) -> dict[int, dict[str, tuple[int, int]]]:
    """Government (Big) backs its business and opposes opposition days; Small does the opposite."""
    out = {}
    for p in history:
        gov_aye = p.ayes_won
        out[p.division_id] = {"Big": (390, 4) if gov_aye else (3, 380), "Small": (2, 110) if gov_aye else (115, 1)}
    return out


def test_party_bloc_learns_party_positions_and_counts():
    history = [past(i, "second_reading" if i % 3 else "opposition_day", bool(i % 3)) for i in range(60)]
    tallies = synthetic_tallies(history)
    bloc = PartyBloc(simulations=200)
    gov = bloc.predict(history, tallies, "second_reading")
    opp = bloc.predict(history, tallies, "opposition_day")
    assert gov.p_ayes > 0.9 and opp.p_ayes < 0.1
    assert abs(gov.quantities["ayes"] - 392) < 20 and abs(gov.quantities["noes"] - 112) < 20


def test_party_bloc_ignores_details_of_unresolved_divisions():
    history = [past(i, "second_reading" if i % 3 else "opposition_day", bool(i % 3)) for i in range(60)]
    tallies = synthetic_tallies(history)
    poisoned = dict(tallies)
    for i in range(60, 120):  # "future" divisions with the opposite pattern
        poisoned[i] = {"Big": (0, 400), "Small": (110, 0)}
    bloc = PartyBloc(simulations=200)
    assert bloc.predict(history, tallies, "second_reading") == bloc.predict(history, poisoned, "second_reading")


def test_outcome_calibration_counts_each_forecast_once():
    divisions = synthetic_divisions()
    clock = SimClock()
    with Ledger(mode="backtest", clock=clock) as ledger:
        replay(divisions, ledger, clock, Experiment(2, 4, {}))
        scored = [s for s in score_ledger(ledger) if s.model == "category-rate"]
        assert sum(b.count for b in outcome_calibration(scored, "ayes")) == len(scored)
        assert sum(b.count for b in calibration(scored)) == 2 * len(scored)


def synthetic_divisions() -> list[Division]:
    out = []
    start = datetime(2024, 3, 4, 18, tzinfo=timezone.utc)  # spans the 2024 general election
    for i in range(80):
        when = start + timedelta(days=7 * i)
        opposition = i % 4 == 0
        out.append(Division(
            division_id=5000 + i, number=i,
            title="Opposition Day: Example" if opposition else "Example Bill: Second Reading",
            occurred_at=when, aye_count=190 if opposition else 340, no_count=330 if opposition else 170,
            is_deferred=False,
        ))
    return out


def test_replay_forecasts_only_current_parliament_without_leakage():
    divisions = synthetic_divisions()
    clock = SimClock()
    with Ledger(mode="backtest", clock=clock) as ledger:
        replay(divisions, ledger, clock, Experiment(2, 4, {}))
        current = [d for d in divisions if d.occurred_at >= PARLIAMENT_2024_START]
        old = [d for d in divisions if d.occurred_at < PARLIAMENT_2024_START]
        assert old and current
        for d in old:
            assert ledger.forecasts(question_id=question_id(d)) == []
        for d in current:
            forecasts = ledger.forecasts(question_id=question_id(d))
            assert len(forecasts) == 5
            for f in forecasts:
                assert f.issued_at == d.occurred_at - timedelta(hours=1)
                assert all(p.when < f.issued_at for p in history_from_view(ledger.as_of(f.issued_at)))
        # The all-history model knows the pattern from the first post-election division; the
        # current-Parliament model starts from scratch.
        first = question_id(current[0])
        by_model = {f.model: f for f in ledger.forecasts(question_id=first)}
        assert by_model["category-rate-all-history"].probabilities["ayes"] > by_model["category-rate"].probabilities["ayes"]
        report = render_report(ledger, tuning=(2, 4, 0.1), tuning_n=10, counts={"old": len(old), "new": len(current)},
                               detail_coverage=(0, len(current)))
        assert "## Mean Brier by holdout period" in report
        assert "| hierarchical-category |" in report
