import sqlite3
from datetime import timedelta

import pytest

from tomorrow import (
    ConflictError,
    Evidence,
    Horizon,
    LeakageError,
    Ledger,
    NotFoundError,
    ValidationError,
)

from .conftest import START


def test_question_round_trip(ledger, bill):
    stored = ledger.question(bill.id)
    assert stored == bill
    assert stored.created_at == START
    assert ledger.questions(domain="uk-parliament") == [bill]
    assert ledger.questions(domain="economics") == []


def test_duplicate_question_rejected(ledger, bill):
    with pytest.raises(ConflictError):
        ledger.add_question(
            id=bill.id,
            title="x",
            resolution_criteria="x",
            outcomes=("a", "b"),
            domain="d",
            resolves_at=bill.resolves_at,
        )


@pytest.mark.parametrize("outcomes", [("only",), ("a", "a"), ("a", " ")])
def test_bad_outcomes_rejected(ledger, outcomes):
    with pytest.raises(ValidationError):
        ledger.add_question(
            id="q", title="t", resolution_criteria="c", outcomes=outcomes, domain="d",
            resolves_at=START + timedelta(days=1),
        )


def test_naive_datetime_rejected(ledger):
    with pytest.raises(ValidationError):
        ledger.add_question(
            id="q", title="t", resolution_criteria="c", outcomes=("a", "b"), domain="d",
            resolves_at=START.replace(tzinfo=None),
        )


def test_issue_forecast_is_stamped_by_ledger_clock(ledger, clock, bill):
    clock.advance(hours=3)
    f = ledger.issue_forecast(
        question_id=bill.id, model="party-line", model_version="0.1", method="baseline",
        probabilities={"passes": 0.76, "fails": 0.24},
        quantities={"ayes": 328, "noes": 291},
        rationale="Government majority holds despite a possible rebellion.",
    )
    assert f.issued_at == clock.now
    assert f.knowledge_cutoff == clock.now
    assert f.version == 1 and f.supersedes is None
    assert f.horizon is Horizon.SHORT_TERM
    assert ledger.forecast(f.id) == f
    assert dict(ledger.forecast(f.id).quantities) == {"ayes": 328.0, "noes": 291.0}


@pytest.mark.parametrize(
    "probs",
    [
        {"passes": 0.7, "fails": 0.2},
        {"passes": 1.2, "fails": -0.2},
        {"passes": 1.0},
        {"passes": 0.5, "fails": 0.4, "abstain": 0.1},
        {"passes": float("nan"), "fails": 0.5},
    ],
)
def test_invalid_probabilities_rejected(ledger, bill, probs):
    with pytest.raises(ValidationError):
        ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline", probabilities=probs)


def test_unknown_question(ledger):
    with pytest.raises(NotFoundError):
        ledger.issue_forecast(question_id="nope", model="m", model_version="1", method="baseline", probabilities={})


def test_revisions_create_new_versions(ledger, clock, bill):
    v1 = ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                               probabilities={"passes": 0.6, "fails": 0.4})
    clock.advance(hours=12)
    v2 = ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                               probabilities={"passes": 0.8, "fails": 0.2})
    other = ledger.issue_forecast(question_id=bill.id, model="other", model_version="1", method="baseline",
                                  probabilities={"passes": 0.3, "fails": 0.7})
    assert (v2.version, v2.supersedes) == (2, v1.id)
    assert other.version == 1
    # The original version is untouched.
    assert ledger.forecast(v1.id).probabilities["passes"] == 0.6
    # Disagreeing models are kept side by side.
    latest = ledger.latest_forecasts(question_id=bill.id)
    assert {f.model: f.probabilities["passes"] for f in latest} == {"m": 0.8, "other": 0.3}


def test_records_cannot_be_updated_or_deleted(ledger, bill):
    ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                          probabilities={"passes": 0.6, "fails": 0.4})
    for sql in (
        "UPDATE forecasts SET probabilities = '{}'",
        "DELETE FROM forecasts",
        "UPDATE questions SET title = 'changed'",
        "DELETE FROM questions",
    ):
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            with ledger._conn:
                ledger._conn.execute(sql)


def test_evidence_published_after_cutoff_is_leakage(ledger, clock, bill):
    clock.advance(hours=6)
    late = Evidence(source="Hansard", summary="Division result",
                    published_at=clock.now - timedelta(hours=1), retrieved_at=clock.now)
    with pytest.raises(LeakageError):
        ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                              probabilities={"passes": 0.9, "fails": 0.1},
                              knowledge_cutoff=clock.now - timedelta(hours=2), evidence=[late])


def test_evidence_retrieved_in_the_future_is_leakage(ledger, clock, bill):
    future = Evidence(source="News", summary="x",
                      published_at=clock.now - timedelta(hours=1), retrieved_at=clock.now + timedelta(hours=1))
    with pytest.raises(LeakageError):
        ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                              probabilities={"passes": 0.5, "fails": 0.5}, evidence=[future])


def test_knowledge_cutoff_after_issue_is_leakage(ledger, clock, bill):
    with pytest.raises(LeakageError):
        ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                              probabilities={"passes": 0.5, "fails": 0.5},
                              knowledge_cutoff=clock.now + timedelta(minutes=1))


def test_evidence_round_trips(ledger, clock, bill):
    clock.advance(hours=1)
    ev = Evidence(source="UK Parliament Members API", summary="Government majority of 160",
                  url="https://members-api.parliament.uk/",
                  published_at=START - timedelta(days=3), retrieved_at=START)
    f = ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                              probabilities={"passes": 0.9, "fails": 0.1}, evidence=[ev])
    assert ledger.forecast(f.id).evidence == (ev,)


def test_cannot_forecast_after_resolution(ledger, clock, bill):
    clock.advance(days=2, hours=1)
    ledger.resolve(bill.id, outcome="passes", resolved_at=clock.now - timedelta(minutes=30), source="Hansard")
    with pytest.raises(LeakageError):
        ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                              probabilities={"passes": 1.0, "fails": 0.0})


def test_resolution_rules(ledger, clock, bill):
    with pytest.raises(ValidationError):
        ledger.resolve(bill.id, outcome="maybe", resolved_at=clock.now, source="Hansard")
    with pytest.raises(ValidationError):
        ledger.resolve(bill.id, outcome="passes", resolved_at=clock.now + timedelta(days=1), source="Hansard")
    with pytest.raises(ValidationError):
        ledger.resolve(bill.id, outcome="passes", resolved_at=clock.now, source=" ")
    ledger.resolve(bill.id, outcome="passes", resolved_at=clock.now, source="Hansard")
    with pytest.raises(ConflictError):
        ledger.resolve(bill.id, outcome="fails", resolved_at=clock.now, source="Hansard")


def test_turn_back_the_clock(ledger, clock, bill):
    first = ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                                  probabilities={"passes": 0.6, "fails": 0.4})
    checkpoint = clock.advance(hours=1)
    clock.advance(hours=1)
    ledger.issue_forecast(question_id=bill.id, model="m", model_version="1", method="baseline",
                          probabilities={"passes": 0.9, "fails": 0.1})
    later_q = ledger.add_question(id="later", title="t", resolution_criteria="c", outcomes=("a", "b"),
                                  domain="uk-parliament", resolves_at=clock.now + timedelta(days=30))
    clock.advance(days=2)
    ledger.resolve(bill.id, outcome="passes", resolved_at=clock.now, source="Hansard")

    past = ledger.as_of(checkpoint)
    assert [f.id for f in past.latest_forecasts()] == [first.id]
    assert past.questions() == [bill]
    assert past.resolution(bill.id) is None
    assert past.resolutions() == []

    now = ledger.as_of(clock.now)
    assert now.latest_forecasts(question_id=bill.id)[0].version == 2
    assert later_q in now.questions()
    assert now.resolution(bill.id).outcome == "passes"


def test_ledger_persists_and_remembers_mode(tmp_path, clock):
    path = tmp_path / "ledger.sqlite3"
    with Ledger(path, mode="backtest", clock=clock) as led:
        led.add_question(id="q", title="t", resolution_criteria="c", outcomes=("a", "b"), domain="d",
                         resolves_at=START + timedelta(days=1))
    with Ledger(path, mode="backtest", clock=clock) as led:
        assert led.question("q").title == "t"
    with pytest.raises(ConflictError):
        Ledger(path, mode="live")


def test_horizon_depends_on_lead_time(ledger, clock):
    q = ledger.add_question(id="gdp", title="UK GDP growth exceeds 1.5% in 2027", resolution_criteria="ONS first estimate",
                            outcomes=("yes", "no"), domain="economics",
                            resolves_at=START + timedelta(days=500))
    early = ledger.issue_forecast(question_id=q.id, model="m", model_version="1", method="baseline",
                                  probabilities={"yes": 0.4, "no": 0.6})
    clock.advance(days=480)
    late = ledger.issue_forecast(question_id=q.id, model="m", model_version="1", method="baseline",
                                 probabilities={"yes": 0.45, "no": 0.55})
    assert early.horizon is Horizon.STRATEGIC
    assert late.horizon is Horizon.MEDIUM_TERM


def test_method_is_recorded_and_validated(ledger, bill):
    from tomorrow import Method

    f = ledger.issue_forecast(question_id=bill.id, model="llm-analyst", model_version="1", method="reasoned",
                              probabilities={"passes": 0.53, "fails": 0.47})
    assert ledger.forecast(f.id).method is Method.REASONED
    with pytest.raises(ValidationError):
        ledger.issue_forecast(question_id=bill.id, model="x", model_version="1", method="vibes",
                              probabilities={"passes": 0.5, "fails": 0.5})


def _retro_evidence(when):
    return Evidence(source="Commons Votes record", summary="title", published_at=when, retrieved_at=when,
                    retrospective=True)


def test_retrospective_evidence_only_in_backtest(clock):
    later = START + timedelta(days=30)
    question = dict(id="q", title="t", resolution_criteria="r", outcomes=("a", "b"), domain="d",
                    resolves_at=START + timedelta(days=2))
    with Ledger(mode="backtest", clock=clock) as backtest:
        backtest.add_question(**question)
        f = backtest.issue_forecast(question_id="q", model="m", model_version="1", method="baseline",
                                    probabilities={"a": 0.6, "b": 0.4}, evidence=[_retro_evidence(later)])
        assert f.retrospective
        stored = backtest.forecasts(question_id="q")[0]
        assert stored.retrospective and stored.evidence[0].retrieved_at == later
    with Ledger(mode="live", clock=clock) as live:
        live.add_question(**question)
        with pytest.raises(LeakageError):
            live.issue_forecast(question_id="q", model="m", model_version="1", method="baseline",
                                probabilities={"a": 0.6, "b": 0.4}, evidence=[_retro_evidence(START)])
        # Non-retrospective evidence retrieved after the forecast is still rejected in a live ledger.
        late = Evidence(source="s", summary="x", published_at=START, retrieved_at=later)
        with pytest.raises(LeakageError):
            live.issue_forecast(question_id="q", model="m", model_version="1", method="baseline",
                                probabilities={"a": 0.6, "b": 0.4}, evidence=[late])
