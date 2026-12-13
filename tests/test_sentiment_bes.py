"""Tests for the BES loader and decomposition, on small synthetic Stata files.

The fixtures are invented and only exercise the code paths; they are not BES data and no
result in the report comes from them.
"""

import csv
import json
import random
import zipfile
from datetime import datetime

import pytest

pd = pytest.importorskip("pandas")

from tomorrow.sentiment import bes  # noqa: E402

CON, LAB, LD = "Conservative", "Labour", "Liberal Democrat"


@pytest.mark.parametrize("label,election,expected", [
    ("Conservative", "GE2019", "CON"), ("Labour Party", "GE2019", "LAB"),
    ("Liberal Democrats", "GE2019", "LD"), ("UK Independence Party (UKIP)", "GE2015", "POPR"),
    ("UK Independence Party (UKIP)", "GE2019", "OTH"), ("Brexit Party", "GE2019", "POPR"),
    ("Reform UK", "GE2024", "POPR"), ("Scottish National Party (SNP)", "GE2017", "SNP"),
    ("Plaid Cymru", "GE2017", "PC"), ("Green Party", "GE2017", "GRN"), ("Other", "GE2017", "OTH"),
    ("Don't know", "GE2017", None), ("I would not vote", "GE2017", None), ("Did not vote", "GE2017", None),
    (None, "GE2017", None),
])
def test_party_labels(label, election, expected):
    assert bes.party(label, election) == expected


@pytest.mark.parametrize("label,expected", [
    ("Yes, voted", 1), ("No, did not vote", 0), ("Voted", 1), ("Not voted", 0),
    ("Ineligible", None), ("Don't know", None), (None, None),
])
def test_turnout_labels(label, expected):
    assert bes.voted(label) == expected


def test_likelihood_labels():
    assert bes.likelihood("Very likely that I would vote") == 1.0
    assert bes.likelihood("Fairly unlikely") == 0.25
    assert bes.likelihood("7") == 0.7
    assert bes.likelihood("Don't know") is None


def _cat(values):
    return pd.Categorical(values)


def _world(tmp_path, n=4000, seed=1):
    """A toy election where each component is known by construction.

    True vote: CON 45, LAB 35, LD 20 among validated voters in the probability sample (F).
    The online panel over-represents Labour voters (coverage), Labour intenders turn out less
    (turnout), and some Labour intenders switch to the Conservatives (switching).
    """
    rng = random.Random(seed)
    f2f = []
    for _ in range(n):
        v = rng.choices([CON, LAB, LD], [45, 35, 20])[0]
        validated = rng.random() < 0.7
        reported = validated or rng.random() < 0.5  # over-reporting
        f2f.append({"b01": "Yes, voted" if reported else "No, did not vote",
                    "b02": v if reported else "Did not vote",
                    "validatedTurnout": "Voted" if validated else "Not voted",
                    "wt_demog": 1.0, "wt_vote": 1.0})
    pre, post = [], []
    for i in range(n):
        intent = rng.choices([CON, LAB, LD], [38, 44, 18])[0]
        turn = rng.random() < (0.75 if intent == LAB else 0.9)
        vote = CON if (intent == LAB and rng.random() < 0.1) else intent
        pre.append({"id": i, "generalElectionVote": intent, "turnoutUKGeneral": "Very likely that I would vote",
                    "wt": 1.0, "starttime": datetime(2019, 12, 9)})
        post.append({"id": i, "generalElectionVote": vote if turn else "Did not vote",
                     "turnoutUKGeneral": "Yes, voted" if turn else "No, did not vote"})
    paths = {}
    for name, rows in (("f2f", f2f), ("pre", pre), ("post", post)):
        df = pd.DataFrame(rows)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = _cat(df[c])
        p = tmp_path / f"{name}.dta"
        df.to_stata(p, write_index=False)
        paths[name] = p
    return paths


def _data_dir(tmp_path):
    d = tmp_path / "data"
    (d / "analysis").mkdir(parents=True)
    with (d / "analysis" / "ge_decomposition.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["election_id", "party", "poll_avg"])
        for p, v in (("CON", 40.0), ("LAB", 42.0), ("LD", 15.0), ("POPR", 1.0)):
            w.writerow(["GE2019", p, v])
    with (d / "results_national.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["election_id", "CON", "LAB", "LD", "POPR"])
        w.writerow(["GE2019", 45.0, 35.0, 20.0, 0.0])
    return d


def _ingest_world(tmp_path):
    paths = _world(tmp_path)
    d = _data_dir(tmp_path)
    z = tmp_path / "bes_rps_2019.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(paths["f2f"], "bes_rps_2019.dta")
    bes.ingest(d, z, "f2f-2019", "GE2019", "f2f", "https://example.invalid/f2f")
    bes.ingest(d, paths["pre"], "panel-w18", "GE2019", "panel_pre", "https://example.invalid/w18", wave=18)
    bes.ingest(d, paths["post"], "panel-w19", "GE2019", "panel_post", "https://example.invalid/w19", wave=19)
    return d


def test_ingest_pins_hash_logs_and_refuses_changed_file(tmp_path):
    d = _ingest_world(tmp_path)
    m = bes.load_manifest(d)
    assert [s["id"] for s in m["sources"]] == ["f2f-2019", "panel-w18", "panel-w19"]
    assert m["sources"][0]["download_sha256"] and m["sources"][0]["member"] == "bes_rps_2019.dta"
    log = [json.loads(x) for x in (d / "bes" / "fetch_log.jsonl").read_text().splitlines()]
    assert len(log) == 3 and all(e["retrieved_at"] for e in log)
    assert bes.verify_all(d) == []
    (d / "raw" / "bes" / "panel-w18.dta").write_bytes(b"tampered")
    assert bes.verify_all(d) == ["panel-w18"]
    with pytest.raises(RuntimeError):
        bes.run(d, reps=5)


def test_describe_suggests_columns(tmp_path):
    d = _ingest_world(tmp_path)
    s = bes.describe(d, "f2f-2019")["suggested_columns"]
    assert s["vote_reported"] == "b02" and s["turnout_validated"] == "validatedTurnout"
    assert s["weight"] == "wt_demog"


def test_run_requires_explicit_columns(tmp_path):
    d = _ingest_world(tmp_path)
    with pytest.raises(ValueError, match="map columns"):
        bes.run(d, reps=5)


def _map_columns(d):
    m = bes.load_manifest(d)
    cols = {
        "f2f-2019": {"vote_reported": "b02", "turnout_reported": "b01", "turnout_validated": "validatedTurnout",
                     "weight": "wt_demog", "weight_vote": "wt_vote"},
        "panel-w18": {"id": "id", "intention": "generalElectionVote", "likelihood": "turnoutUKGeneral",
                      "weight": "wt", "date": "starttime"},
        "panel-w19": {"id": "id", "vote_reported": "generalElectionVote", "turnout_reported": "turnoutUKGeneral"},
    }
    for s in m["sources"]:
        s["columns"] = cols[s["id"]]
    bes.save_manifest(d, m)


def test_decomposition_adds_up_and_recovers_components(tmp_path):
    d = _ingest_world(tmp_path)
    _map_columns(d)
    res = bes.run(d, reps=20)
    rows = {r["party"]: r for r in res["decomposition"]}
    for r in rows.values():
        if r["poll_error"] is not None:
            assert r["check_sum"] == pytest.approx(r["poll_error"], abs=0.02)
    con, lab = rows["CON"], rows["LAB"]
    # turnout: Labour intenders vote less, so dropping non-voters lowers Labour
    assert lab["turnout"] > 1
    # switching: Labour -> Conservative
    assert con["switching"] < -1 and lab["switching"] > 1
    # residual: the probability sample among validated voters matches the result (within noise)
    assert abs(con["residual"]) < 3 * con["residual_se"] + 0.5
    assert con["n_f2f_validated_voters"] > 2000
    # derived respondent tables stay under raw/ (git-ignored); aggregates go to analysis/
    assert (d / "raw" / "bes" / "derived" / "bes_panel_respondents.csv").exists()
    xt = list(csv.DictReader((d / "analysis" / "bes_crosstabs.csv").open()))
    assert {r["table"] for r in xt} == {"panel_intention_x_reported_vote", "f2f_reported_x_validated_turnout"}
    with (d / "raw" / "bes" / "derived" / "bes_f2f_respondents.csv").open() as fh:
        first = next(csv.DictReader(fh))
    assert first["source_id"] == "f2f-2019" and first["source_row"] == "0"


def test_small_cells_are_suppressed():
    rows = [{"a": "CON", "b": "CON", "weight": 1.0}] * 20 + [{"a": "CON", "b": "LAB", "weight": 1.0}] * 3
    out = {r["col"]: r for r in bes.crosstab(rows, "a", "b", "GE2019", "t")}
    assert out["LAB"]["row_pct"] is None and out["LAB"]["n"] == "<10"
    assert out["CON"]["n"] == 20
