"""Phase 0 pipeline tests. All division data here is synthetic test input, not real votes."""

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from tomorrow import Ledger, score_ledger
from tomorrow.parliament.backtest import SimClock, main, question_id, render_report, run_backtest
from tomorrow.parliament.categories import categorise
from tomorrow.parliament.commons_votes import (
    PAGE_SIZE,
    CommonsVotesClient,
    Division,
    divisions_from_snapshots,
    parse_division,
)
from tomorrow.parliament.models import History, base_rate, category_rate
from tomorrow.parliament.snapshots import SnapshotStore


def api_item(i: int, title: str, ayes: int, noes: int, when: str) -> dict:
    return {
        "DivisionId": 1000 + i, "Number": i, "Title": title, "Date": when,
        "AyeCount": ayes, "NoCount": noes, "IsDeferred": False,
        "PublicationUpdated": when, "Ayes": [], "Noes": [],
    }


def test_parse_division_converts_uk_time_to_utc():
    summer = parse_division(api_item(1, "Example Bill: Second Reading", 330, 200, "2025-07-01T19:05:00"))
    winter = parse_division(api_item(2, "Example Bill: Second Reading", 330, 200, "2025-12-01T19:05:00"))
    assert summer.occurred_at == datetime(2025, 7, 1, 18, 5, tzinfo=timezone.utc)
    assert winter.occurred_at == datetime(2025, 12, 1, 19, 5, tzinfo=timezone.utc)
    assert summer.ayes_won is True
    assert parse_division(api_item(3, "t", 100, 100, "2025-07-01T19:05:00")).ayes_won is None


@pytest.mark.parametrize(
    "title, category",
    [
        ("Opposition Day (5th allotted day): Winter Fuel Payments", "opposition_day"),
        ("Example Bill: Second Reading", "second_reading"),
        ("Example Bill: Reasoned Amendment to Second Reading", "reasoned_amendment"),
        ("Example Bill: Third Reading", "third_reading"),
        ("Example Bill: Committee of the whole House: New Clause 7", "new_clause"),
        ("Example Bill: motion to disagree with Lords Amendment 12", "lords_amendment"),
        ("Example Bill: Amendment 4", "amendment"),
        ("Draft Example (Amendment) Regulations 2025", "delegated_legislation"),
        ("Draft Example (Amendment) Order 2025", "delegated_legislation"),
        ("Draft Example Regulations 2025", "delegated_legislation"),
        ("Example Bill: Programme (No. 2)", "programme_motion"),
        ("Something unusual", "other"),
    ],
)
def test_categorise(title, category):
    assert categorise(title) == category


def test_client_pages_and_snapshots(tmp_path):
    items = [api_item(i, "t", 300, 200, "2025-07-01T19:05:00") for i in range(PAGE_SIZE + 3)]
    calls = []

    def fake_fetch(url: str) -> bytes:
        calls.append(url)
        skip = int(url.split("queryParameters.skip=")[1].split("&")[0])
        return json.dumps(items[skip: skip + PAGE_SIZE]).encode()

    store = SnapshotStore(tmp_path / "snaps")
    client = CommonsVotesClient(store, fetch=fake_fetch)
    divisions = list(client.divisions(date(2025, 7, 1), date(2025, 7, 2)))
    assert len(divisions) == PAGE_SIZE + 3
    assert len(calls) == 2
    assert len(store.entries()) == 2
    assert all(d.snapshot_sha256 for d in divisions)
    assert len(divisions_from_snapshots(store)) == PAGE_SIZE + 3


def test_models_shrink_towards_base_rate():
    history = History([("opposition_day", False, 200.0, 320.0)] * 6 + [("second_reading", True, 330.0, 180.0)] * 10)
    assert base_rate(history).p_ayes == pytest.approx(11 / 18)
    opp = category_rate(history, "opposition_day")
    assert opp.p_ayes < 0.3
    assert opp.quantities == {"ayes": 200, "noes": 320}
    unseen = category_rate(history, "estimates")
    assert unseen.p_ayes == pytest.approx(base_rate(history).p_ayes)


def synthetic_divisions(n: int = 40) -> list[Division]:
    start = datetime(2025, 1, 6, 19, 0, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        opposition = i % 2 == 0
        # Some divisions only minutes apart, as happens on report stage.
        when = start + timedelta(days=i // 4, minutes=12 * (i % 4))
        out.append(
            Division(
                division_id=2000 + i, number=i, occurred_at=when, is_deferred=False,
                title="Opposition Day: Motion" if opposition else "Example Bill: Second Reading",
                aye_count=190 if opposition else 340, no_count=330 if opposition else 170,
            )
        )
    return out


def test_backtest_runs_end_to_end_without_leakage():
    divisions = synthetic_divisions()
    clock = SimClock(datetime(2000, 1, 1, tzinfo=timezone.utc))
    with Ledger(mode="backtest", clock=clock) as ledger:
        result = run_backtest(divisions, ledger, clock)
        assert result.forecasted == len(divisions)
        scored = score_ledger(ledger)
        # Every forecast was issued before its division, so all are scored.
        assert len(scored) == 2 * len(divisions)
        for d in divisions:
            for f in ledger.forecasts(question_id=question_id(d)):
                assert f.issued_at == d.occurred_at - timedelta(hours=1)
                # Nothing resolved at or after the forecast time was visible to it.
                seen = ledger.as_of(f.issued_at).resolutions()
                assert all(r.recorded_at <= f.issued_at for r in seen)
        late = [s for s in scored if s.model == "category-rate" and s.question.id == question_id(divisions[-1])][0]
        assert late.brier < 0.05  # the category pattern has been learnt
        report = render_report(result, start=date(2025, 1, 6), end=date(2025, 1, 20), warmup=10)
        assert "| category-rate | 30 |" in report


def test_cli_offline(tmp_path, capsys):
    store = SnapshotStore(tmp_path / "snaps")
    page = [api_item(i, "Example Bill: Second Reading", 330, 200, f"2025-07-{1 + i:02d}T19:05:00") for i in range(5)]
    store.put("https://example.test/divisions.json/search?x", json.dumps(page).encode(), datetime.now(timezone.utc))
    report = tmp_path / "report.md"
    main(["--start", "2025-07-01", "--end", "2025-07-31", "--ledger", str(tmp_path / "l.sqlite3"),
          "--snapshots", str(tmp_path / "snaps"), "--report", str(report), "--offline", "--warmup", "0"])
    assert "| base-rate | 5 |" in report.read_text()
    with pytest.raises(SystemExit):
        main(["--start", "2025-07-01", "--end", "2025-07-31", "--ledger", str(tmp_path / "l.sqlite3"),
              "--snapshots", str(tmp_path / "snaps"), "--offline"])


def test_tie_with_recorded_casting_vote_resolves_and_unknown_tie_stays_open():
    from tomorrow.parliament.commons_votes import CASTING_VOTES, decided_outcome

    when = datetime(2025, 12, 9, 14, 53, tzinfo=timezone.utc)
    known = Division(2215, 386, "Customs union: Ten Minute Rule Motion", when, 100, 100, False)
    unknown = Division(999999, 1, "Example tie", when, 50, 50, False)
    assert 2215 in CASTING_VOTES
    assert decided_outcome(known)[0] == "ayes"
    assert decided_outcome(unknown)[0] is None
    clock = SimClock(datetime(2000, 1, 1, tzinfo=timezone.utc))
    with Ledger(mode="backtest", clock=clock) as ledger:
        result = run_backtest([known, unknown], ledger, clock)
        assert result.unresolved == 1
        assert ledger.resolution(question_id(known)).outcome == "ayes"
        assert ledger.resolution(question_id(unknown)) is None  # open, not annulled


def test_title_evidence_keeps_real_provenance():
    from tomorrow.parliament.commons_votes import title_evidence

    when = datetime(2025, 7, 1, 18, 5, tzinfo=timezone.utc)
    retrieved = datetime(2026, 12, 13, 16, 0, tzinfo=timezone.utc)
    d = Division(1, 1, "Example Bill: Second Reading", when, 330, 200, False,
                 publication_updated=when + timedelta(hours=2), retrieved_at=retrieved)
    e = title_evidence(d)
    assert e.retrospective
    assert e.published_at == when + timedelta(hours=2) and e.retrieved_at == retrieved
    clock = SimClock(datetime(2000, 1, 1, tzinfo=timezone.utc))
    with Ledger(mode="backtest", clock=clock) as ledger:
        run_backtest([d], ledger, clock)
        f = ledger.forecasts(question_id=question_id(d), model="category-rate")[0]
        assert f.retrospective and f.evidence[0].retrieved_at == retrieved
