import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from tomorrow.ledger import Ledger
from tomorrow.sentiment import invisible_vote as iv

RAW = Path(__file__).resolve().parents[1] / "data" / "sentiment" / "raw"
IV_RAW = iv.IV_DIR / "raw"


def poll(series, end, **shares):
    p = {"poll_id": f"{series}-{end}", "pollster_id": series.split("_")[0], "series": series,
         "end": date.fromisoformat(end), "published": date.fromisoformat(end), "public_by": date.fromisoformat(end),
         "commissioner_type": "self", "poll_type": "standard_vi", "client": "", "restore_commissioned": False,
         "n": 1000}
    for k in ("CON", "LAB", "REF", "LD", "GRN", "RB", "YP", "OTH"):
        p[k] = shares.get(k)
    p["OUT"] = sum(p[k] or 0.0 for k in ("RB", "YP", "OTH"))
    p["RIGHT"] = (p["REF"] or 0.0) + (p["RB"] or 0.0)
    return p


def test_prompt_classes_flag_the_disputed_pollster():
    assert iv.prompt_class("moreincommon") == "first"
    assert iv.prompt_class("yougov") == "second"
    assert iv.prompt_class("survation") == "disputed"
    assert iv.prompt_class("survation", "registry") == "first"
    assert iv.prompt_class("survation", "pollcheck") == "second"
    assert iv.prompt_class("nobody") == "unknown"


def test_permutation_p_is_exact_for_small_groups():
    # 3 v 3 with complete separation: only 1 of 20 relabellings is as extreme
    assert iv._perm_p([5, 6, 7], [1, 2, 3]) == pytest.approx(1 / 20)
    assert iv._perm_p([1, 2, 3], [5, 6, 7]) == 1.0


def test_usable_excludes_party_commissioned_and_late_published():
    p = poll("moreincommon", "2026-11-01", RB=5)
    assert iv.usable(p)
    assert not iv.usable({**p, "restore_commissioned": True})
    assert not iv.usable({**p, "commissioner_type": "party"})
    assert not iv.usable({**p, "public_by": date(2026, 12, 20)})


def test_fon_pairs_compare_prompted_poll_with_neighbouring_weekly_polls():
    polls = [poll("findoutnow", "2026-02-18", REF=28, CON=18, LAB=17, OTH=7),
             poll("findoutnow", "2026-02-25", REF=26, CON=18, LAB=17, OTH=6),
             poll("findoutnow_rb_prompted", "2026-02-21", REF=24, CON=18, LAB=18, RB=7, YP=0.5, OTH=2)]
    (row,) = iv.fon_paired(polls)
    assert row["other_in_weekly"] == 6.5
    assert row["out_diff"] == pytest.approx(9.5 - 6.5)
    assert row["ref_diff"] == pytest.approx(24 - 27)


def test_switch_events_net_out_the_never_named_control():
    polls = []
    for d in ("2026-07-01", "2026-07-15", "2026-07-29"):
        polls += [poll("moreincommon", d, REF=26, OTH=3), poll("findoutnow", d, REF=25, OTH=6)]
    for d in ("2026-08-12", "2026-08-26", "2026-09-09"):
        polls += [poll("moreincommon", d, REF=24, RB=5, OTH=1), poll("findoutnow", d, REF=24, OTH=6.5)]
    (row,) = iv.switch_events(polls)
    assert row["first_reported"] == "2026-08-12"
    assert row["out_change"] == pytest.approx(3.0)
    assert row["out_did"] == pytest.approx(2.5)
    assert row["ref_did"] == pytest.approx(-1.0)


def test_buckets_are_a_proper_distribution():
    probs = iv.buckets([4, 6, 8], ["<4", "4-6", "6-8", ">=8"], lambda x: iv._lognorm_cdf(x, math.log(5), 0.2))
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v > 0 for v in probs.values())
    assert max(probs, key=probs.get) == "4-6"


def test_questions_have_criteria_and_outcomes_matching_edges():
    for qid, spec in iv.QUESTIONS.items():
        assert len(spec["criteria"]) > 200
        if spec["edges"] is not None:
            assert len(spec["outcomes"]) == len(spec["edges"]) + 1


needs_data = pytest.mark.skipif(
    not (RAW / "times-headlines-wide.csv").exists() or not (IV_RAW / "tpt-crosstabs-bmg-2026.csv").exists(),
    reason="pinned sources not fetched (run tomorrow.sentiment.fetch for both manifests)")


@needs_data
def test_full_run_and_freeze_into_a_fresh_ledger(tmp_path):
    res = iv.run()
    fc = res["forecasts"]["questions"]
    assert set(fc) == set(iv.QUESTIONS)
    assert set(fc["iv-rb-council-byelections-2027q1"]) == {
        "conventional", "prompt_adjusted", "enthusiasm_adjusted", "geographic", "combined"}
    rows = iv.freeze(res, tmp_path / "l.sqlite", tmp_path / "l.jsonl")
    assert len(rows) == 13
    # freezing twice adds nothing: the ledger already holds each model's forecast
    assert len(iv.freeze(res, tmp_path / "l.sqlite", tmp_path / "l2.jsonl")) == 13
    with Ledger(tmp_path / "l.sqlite", mode="live") as led:
        assert len(led.forecasts()) == 13


def test_committed_ledger_export_matches_committed_ledger():
    path = iv.REPO_ROOT / "ledger" / "invisible-vote-live.sqlite"
    export = iv.REPO_ROOT / "ledger" / "invisible-vote-live.jsonl"
    if not path.exists():
        pytest.skip("live ledger not frozen yet")
    rows = [json.loads(line) for line in export.read_text().splitlines()]
    with Ledger(path, mode="live") as led:
        ids = {f.id for f in led.forecasts()}
        assert ids == {r["forecast_id"] for r in rows}
        assert all(f.issued_at < datetime(2027, 1, 1, tzinfo=timezone.utc) for f in led.forecasts())
