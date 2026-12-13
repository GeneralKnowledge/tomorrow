"""Tests for the political evidence model (src/tomorrow/sentiment/evidence.py)."""

import csv
import json
import math

from tomorrow.sentiment import evidence as ev

HEADER = ("person_id,person_name,election_id,ballot_paper_id,election_date,election_current,party_name,party_id,"
          "post_label,cancelled_poll,seats_contested,votes_cast,elected,turnout_reported").split(",")


def _dc_row(ballot, date, party, votes, seats="1", cancelled="f"):
    return ["1", "x", ballot.rsplit(".", 2)[0], ballot, date, "f", "p", party, "w", cancelled, seats, votes, "f", ""]


def test_sensor_registry_is_complete_and_honest():
    for name, s in ev.SENSORS.items():
        assert {"measures", "drivers", "reachable"} <= set(s), name
        if s["reachable"]:
            assert {"population", "misses", "source", "coverage"} <= set(s), name
        else:
            assert s.get("why_not"), f"{name}: unreachable sensors must say why"
    # sensors driven by media attention share a driver, so they cannot be counted as independent
    assert "national_attention" in ev.SENSORS["news_volume"]["drivers"]
    assert "national_attention" in ev.SENSORS["wiki_pageviews"]["drivers"]


def test_obs_dc_shares_and_stand_rates(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        _dc_row("local.a.w1.by.2026-11-05", "2026-11-05", "PP18382", "100"),   # Restore
        _dc_row("local.a.w1.by.2026-11-05", "2026-11-05", "PP53", "300"),
        _dc_row("local.a.w2.by.2026-11-12", "2026-11-12", "PP53", "50"),       # no Restore
        _dc_row("local.a.w2.by.2026-11-12", "2026-11-12", "PP52", "50"),
        _dc_row("local.b.w3.by.2026-11-19", "2026-11-19", "PP18382", "10", seats="2"),  # multi-seat: no share
        _dc_row("local.b.w3.by.2026-11-19", "2026-11-19", "PP53", "10", seats="2"),
        _dc_row("local.c.w4.by.2026-11-26", "2026-11-26", "PP18382", "", cancelled="t"),  # cancelled poll
        _dc_row("parl.x.by.2026-11-26", "2026-11-26", "PP18382", "5"),        # not a council contest
    ]
    with (raw / "dc_by_elections.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    contests, per_month = ev.obs_dc(tmp_path)
    assert [round(c["share"], 1) for c in contests if c["entity"] == "RB"] == [25.0]
    assert per_month["2026-11"]["contests"] == 3
    assert per_month["2026-11"]["RB"] == 2  # stood in w1 and w3


def test_obs_news_is_rate_not_count(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    data = {"timeline": [{"data": [{"date": "20260101T000000Z", "value": 2, "norm": 1_000_000},
                                   {"date": "20260102T000000Z", "value": 4, "norm": 1_000_000}]}]}
    (raw / "gdelt_RB_20260101.json").write_text(json.dumps(data))
    news = ev.obs_news(tmp_path)
    assert math.isclose(news[("RB", "2026-01")], 30 * 3.0)  # mean 3 per million per day, x30


def test_co_movement_detects_shared_signal():
    months = ev._months("2019-02", "2020-12")
    p = {e: {} for e in ("UKIP", "BRX_REF", "RB")}
    for i, mo in enumerate(months):
        x = 2 + math.sin(i) + 0.1 * i
        p["BRX_REF"][mo] = {"news_volume": 10 * x, "wiki_pageviews": 1000 * x, "national_poll": 5 + (i % 3)}
    p = {k: v for k, v in p.items()}
    from collections import defaultdict
    pd = defaultdict(lambda: defaultdict(dict))
    for e, d in p.items():
        for mo, v in d.items():
            pd[e][mo] = v
    rows = [r for r in ev.co_movement(pd, sensors=("news_volume", "wiki_pageviews"))
            if r["case"] == "Brexit Party"]
    assert rows and rows[0]["spearman_change"] == 1.0


def test_incremental_value_is_chronological():
    from collections import defaultdict
    p = defaultdict(lambda: defaultdict(dict))
    contests = []
    for y in range(2017, 2021):
        for m in range(1, 13):
            mo = f"{y}-{m:02d}"
            p["UKIP"][mo] = {"national_poll": 5.0, "news_volume": 10.0, "wiki_pageviews": 1000.0, "candidates": 20.0}
            for k in range(6):
                contests.append({"ballot": f"b{mo}{k}", "date": f"{mo}-1{k}", "month": mo, "entity": "UKIP",
                                 "share": 4.0 + k, "candidates": 4})
    out = ev.incremental_value(p, contests)["B_attention"]
    s = out["summary"]
    assert s["polls_only"]["all"]["contests"] > 0
    # every set is scored on the same contests
    assert len({v["all"]["contests"] for k, v in s.items() if not k.startswith("_")}) == 1
    # predictions only for periods after at least 60 training contests
    assert all(r["period"] >= "2017H2" for r in out["predictions"])
