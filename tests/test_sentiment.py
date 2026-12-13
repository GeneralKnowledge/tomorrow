import csv
import io
import json
from datetime import date
from pathlib import Path

import pytest

from tomorrow.sentiment import analysis, build, fetch

DATA = Path(__file__).resolve().parents[1] / "data" / "sentiment"


# ------------------------------------------------------------------ parsing

@pytest.mark.parametrize("text,year,start,end", [
    ("6–7 Jun", 2017, date(2017, 6, 6), date(2017, 6, 7)),
    ("8 Apr", 1992, date(1992, 4, 8), date(1992, 4, 8)),
    ("30 Apr–1 May", 2015, date(2015, 4, 30), date(2015, 5, 1)),
    ("28 Dec–3 Jan", 2020, date(2019, 12, 28), date(2020, 1, 3)),
    ("12 Dec 2019", 2020, date(2019, 12, 12), date(2019, 12, 12)),
    ("19–23 Dec[2]", 2012, date(2012, 12, 19), date(2012, 12, 23)),
    ("garbage", 2012, None, None),
])
def test_parse_wiki_dates(text, year, start, end):
    assert build.parse_wiki_dates(text, year) == (start, end)


def test_pollster_ids_merge_renamed_houses_and_flag_mrp():
    assert build.pollster_id("Ipsos MORI")[0] == build.pollster_id("MORI")[0] == "ipsos"
    assert build.pollster_id("Savanta ComRes Archived 21 November 2020 at the Wayback Machine") == ("savanta", "standard")
    assert build.pollster_id("TNS BMRB")[0] == build.pollster_id("Verian")[0] == "kantar"
    assert build.pollster_id("YouGov (MRP)") == ("yougov", "mrp")


def test_psephology_party_mapping_tracks_populist_right():
    assert build.psephology_party("UKIP", "UKIP") == "POPR"
    assert build.psephology_party("UKIP", "BRX") == "OTH"
    assert build.psephology_party("RUK", "RUK") == "POPR"
    assert build._popr_for_date(date(2021, 6, 1)) == "RUK"
    assert build._popr_for_date(date(2019, 6, 1)) == "BRX"


# ------------------------------------------------------------------ fetching

def test_fetch_rejects_checksum_mismatch(tmp_path):
    (tmp_path / "sources.json").write_text(json.dumps({"sources": [
        {"id": "x", "url": "https://example.invalid/x.csv", "sha256": "0" * 64}]}))

    def opener(url, timeout):
        return io.BytesIO(b"tampered")
    with pytest.raises(fetch.ChecksumMismatch):
        fetch.fetch_all(tmp_path, opener=opener)
    assert not (tmp_path / "raw" / "x.csv").exists()


# ------------------------------------------------------------------ analysis

def _poll(pid, end, pub, n=1000, **shares):
    p = {"series": "s", "poll_type": "standard", "pollster_id": pid, "_end": end, "_pub": pub, "_n": n}
    p.update({k: shares.get(k) for k in build.PARTIES})
    return p


def test_knowable_excludes_polling_day_and_late_publication():
    eday = date(2019, 12, 12)
    ok = _poll("a", date(2019, 12, 11), date(2019, 12, 12))
    same_day = _poll("b", date(2019, 12, 12), date(2019, 12, 12))
    late_pub = _poll("c", date(2019, 12, 10), date(2020, 1, 15))
    old = _poll("d", date(2019, 11, 1), date(2019, 11, 2))
    got = analysis.knowable([ok, same_day, late_pub, old], {"s"}, eday, 7)
    assert got == [ok]


def test_ge_decomposition_shared_error_and_noise_test():
    eday = analysis.GENERAL_ELECTIONS["GE2015"]
    d = lambda k: date.fromordinal(eday.toordinal() - k)
    polls = [_poll("a", d(2), d(1), n=1000, CON=34, LAB=34),
             _poll("b", d(2), d(1), n=1000, CON=33, LAB=33),
             _poll("c", d(3), d(2), n=1000, CON=35, LAB=33)]
    for p in polls:
        p["series"] = "wiki-times-ge2015"
    data = {"polls": polls, "national": {"GE2015": {"CON": 38.0, "LAB": 31.0, "LD": None, "POPR": None}}}
    rows = {r["party"]: r for r in analysis.ge_decomposition(data, {"GE2015": "wiki-times-ge2015"})}
    con = rows["CON"]
    assert con["total_error"] == pytest.approx(-4.0)
    assert con["share_of_poll_mse_shared"] > 0.9  # every poll missed the same way
    assert con["residual_z"] < -2  # far beyond sampling noise
    assert con["polls_within_nominal_95pct"] == "0/3"
    assert rows["LEAD"]["total_error"] == pytest.approx(2 / 3 - 7, abs=0.01)


def test_pollster_correlation_counts_effective_pollsters():
    decomp = []
    for i, bias in enumerate([-3, 2, 4, -1, 0.5, -2]):
        for party in ("CON", "LAB"):
            b = bias if party == "CON" else -bias
            decomp.append({"election_id": f"GE{2000 + i}", "party": party, "total_error": b,
                           "final_errors": {"a": b + 0.1, "b": b - 0.1, "c": b}})
    out = analysis.pollster_correlation(decomp, min_elections=4)
    assert out["mean_pairwise_error_corr"] > 0.99
    assert out["effective_independent_pollsters_if_10"] == pytest.approx(1.0, abs=0.05)


# ------------------------------------------------------------------ committed dataset

def _rows(name):
    with (DATA / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_every_row_traces_to_a_pinned_source():
    ids = {s["id"] for s in json.loads((DATA / "sources.json").read_text())["sources"]}
    for name in ("polls.csv", "results_constituency.csv", "elections.csv"):
        for r in _rows(name):
            assert r["source_id"] in ids, (name, r["source_id"])
    for s in json.loads((DATA / "sources.json").read_text())["sources"]:
        assert len(s["commit"]) == 40 and s["commit"] in s["url"]


def test_official_gb_shares_match_known_totals():
    nat = {r["election_id"]: r for r in _rows("results_national.csv")}
    assert float(nat["GE2019"]["CON"]) == pytest.approx(44.7, abs=0.1)
    assert float(nat["GE2024"]["LAB"]) == pytest.approx(34.6, abs=0.1)
    assert nat["GE2010"]["tier"] == "official" and nat["GE1992"]["tier"] == "secondary"


def test_no_poll_is_marked_with_an_invented_publication_date():
    for r in _rows("polls.csv"):
        if r["series"].startswith("wiki-"):
            assert r["published_basis"] == "assumed:fieldwork_end+1"
        else:
            assert r["published_basis"] in ("reported", "unknown")


# ------------------------------------------------------------------ Wikipedia tables

WIKI_HTML = """
<h2>Opinion polls</h2>
<table class="wikitable"><tr><th>Pollster</th><th>Date(s) conducted</th><th>Sample size</th><th>Lab</th>
<th>Reform</th><th>Con</th><th>Binface</th><th>Others</th><th>Lead</th></tr>
<tr><td>2025 by-election</td><td>1 May 2025</td><td>–</td><td>38.7%</td><td>38.7%</td><td>7.2%</td><td>1%</td><td>5%</td><td>0</td></tr>
<tr><td>Lord Ashcroft[3]</td><td>3–12 Mar 2025</td><td>702</td><td>35%</td><td>40%</td><td>10%</td><td>&lt;1%</td><td>2%</td><td>5</td></tr>
</table>
<table class="wikitable"><tr><th>Pollster</th><th>Date(s) conducted</th><th>Labour (Burnham)</th><th>Reform</th></tr>
<tr><td>Survation</td><td>1 Mar 2025</td><td>47%</td><td>21%</td></tr></table>
"""


def test_wikipedia_constituency_poll_table_parsing():
    pytest.importorskip("pandas")
    pytest.importorskip("lxml")
    from tomorrow.sentiment import wikipedia

    tables = list(wikipedia.poll_tables(WIKI_HTML))
    rows = wikipedia.rows_from_table(tables[0], date(2025, 5, 1))
    assert len(rows) == 1  # the result row is not a poll
    r = rows[0]
    assert (r["pollster"], r["fieldwork_start"], r["fieldwork_end"]) == ("Lord Ashcroft", "2025-03-03", "2025-03-12")
    assert (r["LAB"], r["POPR"], r["CON"], r["OTH"]) == (35.0, 40.0, 10.0, 3.0)  # Binface <1% + Others 2%
    assert r["scenario"] == "standard"
    hyp = wikipedia.rows_from_table(tables[1], date(2025, 5, 1))
    assert hyp[0]["scenario"] == "hypothetical"
