import math
from datetime import timedelta

import pytest

from tomorrow import brier_score, calibration, log_loss, score_ledger, summarise

from .conftest import START


def test_brier_matches_binary_definition():
    assert brier_score({"yes": 0.76, "no": 0.24}, "yes") == pytest.approx((1 - 0.76) ** 2)
    assert brier_score({"yes": 0.76, "no": 0.24}, "no") == pytest.approx(0.76**2)
    assert brier_score({"yes": 1.0, "no": 0.0}, "yes") == 0.0
    assert brier_score({"yes": 0.0, "no": 1.0}, "yes") == 1.0


def test_brier_multi_outcome():
    probs = {"lab": 0.5, "con": 0.3, "ld": 0.2}
    expected = 0.5 * ((0.5 - 1) ** 2 + 0.3**2 + 0.2**2)
    assert brier_score(probs, "lab") == pytest.approx(expected)


def test_log_loss():
    assert log_loss({"yes": 0.5, "no": 0.5}, "yes") == pytest.approx(math.log(2))
    assert math.isfinite(log_loss({"yes": 0.0, "no": 1.0}, "yes"))


def _setup(ledger, clock, bill):
    ledger.issue_forecast(question_id=bill.id, model="party-line", model_version="0.1", method="baseline",
                          probabilities={"passes": 0.6, "fails": 0.4})
    clock.advance(days=1)
    ledger.issue_forecast(question_id=bill.id, model="party-line", model_version="0.1", method="baseline",
                          probabilities={"passes": 0.9, "fails": 0.1})
    ledger.issue_forecast(question_id=bill.id, model="coin", model_version="0", method="baseline",
                          probabilities={"passes": 0.5, "fails": 0.5})
    event = clock.advance(days=1)
    clock.advance(hours=2)
    # Issued after the vote but before the result was recorded: must never count.
    ledger.issue_forecast(question_id=bill.id, model="cheat", model_version="0", method="baseline",
                          probabilities={"passes": 1.0, "fails": 0.0})
    ledger.resolve(bill.id, outcome="passes", resolved_at=event, source="Hansard division 123")
    return event


def test_score_ledger_final_only(ledger, clock, bill):
    _setup(ledger, clock, bill)
    scored = {s.model: s for s in score_ledger(ledger)}
    assert set(scored) == {"party-line", "coin"}
    assert scored["party-line"].brier == pytest.approx(0.01)
    assert scored["party-line"].forecast.version == 2
    assert scored["coin"].brier == pytest.approx(0.25)


def test_score_ledger_all_versions_and_lead_time(ledger, clock, bill):
    _setup(ledger, clock, bill)
    scored = [s for s in score_ledger(ledger, final_only=False) if s.model == "party-line"]
    assert [s.forecast.version for s in scored] == [1, 2]
    assert scored[0].lead_time_to_event == timedelta(days=2)
    assert scored[0].brier > scored[1].brier


def test_score_ledger_as_of_and_annulled(ledger, clock, bill):
    _setup(ledger, clock, bill)
    assert score_ledger(ledger, as_of=START + timedelta(days=1)) == []
    pulled = ledger.add_question(id="pulled", title="t", resolution_criteria="c", outcomes=("a", "b"),
                                 domain="uk-parliament", resolves_at=clock.now + timedelta(days=1))
    ledger.issue_forecast(question_id=pulled.id, model="coin", model_version="0", method="baseline",
                          probabilities={"a": 0.5, "b": 0.5})
    clock.advance(days=1)
    ledger.resolve(pulled.id, outcome=None, resolved_at=clock.now, source="Order paper", notes="Vote pulled")
    assert all(s.question.id != pulled.id for s in score_ledger(ledger))


def test_summarise_and_skill(ledger, clock, bill):
    _setup(ledger, clock, bill)
    rows = {r.group: r for r in summarise(score_ledger(ledger), by=("model",))}
    assert rows[("coin",)].brier_skill == pytest.approx(0.0)
    assert rows[("party-line",)].brier_skill == pytest.approx(1 - 0.01 / 0.25)
    by_domain = summarise(score_ledger(ledger), by=("domain", "horizon"))
    assert by_domain[0].group == ("uk-parliament", "immediate")  # final versions issued 24h out
    assert by_domain[0].count == 2


def test_calibration_bins(ledger, clock, bill):
    _setup(ledger, clock, bill)
    bins = calibration(score_ledger(ledger), bins=10)
    assert len(bins) == 10
    top = bins[9]  # the 0.9 "passes" probability, which happened
    assert (top.count, top.observed_rate) == (1, 1.0)
    middle = bins[5]  # both 0.5s from the coin
    assert (middle.count, middle.mean_predicted, middle.observed_rate) == (2, 0.5, 0.5)
    assert bins[3].count == 0 and bins[3].observed_rate is None


def test_summarise_by_method(ledger, clock, bill):
    _setup(ledger, clock, bill)
    rows = summarise(score_ledger(ledger), by=("method",))
    assert [(r.group, r.count) for r in rows] == [(("baseline",), 2)]
