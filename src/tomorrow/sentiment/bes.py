"""British Election Study respondent data: stated intention, reported vote and validated turnout.

The polls in this track understated the Conservatives in 8 of 9 general elections. National
toplines can show that this error is systematic, but not *why*. BES respondent data lets us split
it, election by election, into a chain of differences that adds up exactly to the poll error:

    poll error = P - R
               = (P - A)   method:    published polls vs the BES internet panel asked the same way
               + (A - B)   turnout:   people who said they would vote vs those who then did
               + (B - C)   switching: the same voters' pre-election intention vs the vote they report
               + (C - F)   coverage:  online opt-in panel vs a probability sample, among voters
               + (F - R)   residual:  what is left once the best sample is used and turnout is
                                      validated (misreported vote choice, non-response, noise)

    P  final-week pollster average (analysis/ge_decomposition.csv, built from polls.csv)
    A  panel pre-election wave: stated intention, weighted by stated likelihood to vote
    B  same respondents, stated intention, only those who reported voting after the election
    C  same respondents, the party they reported voting for
    F  face-to-face / random-probability survey: reported vote among validated voters
    R  official GB result (results_national.csv)

What "validated" means. BES vote validation checks the marked electoral register, so it confirms
*whether* someone voted, never *how*. Vote choice cannot be validated per person. Measurement of
vote choice is therefore tested by F - R: a probability sample, restricted to people the register
shows voted, compared with the count.

Licence. BES data are free for research but the terms forbid passing them to anyone who has not
agreed to them, and this repository is public. Raw files and respondent-level tables therefore live
under data/sentiment/raw/ (git-ignored). Only aggregate tables, the manifest of SHA-256 pins and the
retrieval log are committed.

BES downloads need a (free) account login, so files are fetched by a person and registered with
``ingest``, which hashes them and appends to the log. The column mapping for each file is written
into the manifest by hand, after ``describe`` has shown the variables; nothing is guessed silently.

    python -m tomorrow.sentiment.bes ingest FILE --id ID --election GE2019 --kind f2f --page URL
    python -m tomorrow.sentiment.bes describe ID
    python -m tomorrow.sentiment.bes run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .build import GENERAL_ELECTIONS
from .fetch import DEFAULT_DATA_DIR

KINDS = ("f2f", "panel_pre", "panel_post")
PARTIES = ["CON", "LAB", "LD", "POPR", "GRN", "SNP", "PC", "OTH"]
MAIN = ["CON", "LAB", "LD", "POPR"]
FINAL_WINDOW = 7          # days, same as the poll analysis
BOOTSTRAP_REPS = 200
SEED = 20261213
MIN_CELL = 10             # aggregate cells with fewer unweighted respondents are suppressed

# Columns each kind needs. Values are logical names; the manifest maps them to file columns.
REQUIRED = {
    "f2f": ["vote_reported", "turnout_reported", "turnout_validated", "weight"],
    "panel_pre": ["id", "intention", "likelihood", "weight"],
    "panel_post": ["id", "vote_reported", "turnout_reported"],
}
OPTIONAL = {"f2f": ["weight_vote", "id"], "panel_pre": ["date"], "panel_post": ["weight", "date"]}

# Suggestions shown by ``describe``; never used without being written into the manifest.
SUGGEST = {
    "id": ["id", "finalserialno", "serial"],
    "intention": ["generalElectionVote"],
    "likelihood": ["turnoutUKGeneral"],
    "vote_reported": ["b02", "generalElectionVote"],
    "turnout_reported": ["b01", "turnoutUKGeneral", "didVote"],
    "turnout_validated": ["validatedTurnout", "validated_turnout"],
    "weight": ["wt_demog", "wt_sel", "wt_design", "wt_full", "wt_new", "wt"],
    "weight_vote": ["wt_vote"],
    "date": ["starttime", "endtime"],
}


def bes_dir(data_dir: Path) -> Path:
    return data_dir / "bes"


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "raw" / "bes"


def load_manifest(data_dir: Path) -> dict:
    path = bes_dir(data_dir) / "sources.json"
    if not path.exists():
        return {"manifest_version": 1, "sources": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(data_dir: Path, manifest: dict) -> None:
    bes_dir(data_dir).mkdir(parents=True, exist_ok=True)
    (bes_dir(data_dir) / "sources.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- ingest

def ingest(data_dir: Path, file: Path, source_id: str, election: str, kind: str, page: str,
           wave: int | None = None, version: str = "", member: str | None = None) -> dict:
    """Register a manually downloaded BES file: copy into raw/, pin its hash, log the retrieval.

    ``file`` may be the .zip as downloaded (the hash of the zip is recorded too) or a .dta.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if election not in GENERAL_ELECTIONS:
        raise ValueError(f"unknown election {election}")
    raw_dir(data_dir).mkdir(parents=True, exist_ok=True)
    dest = raw_dir(data_dir) / f"{source_id}.dta"
    entry = {"id": source_id, "election": election, "kind": kind, "wave": wave, "page": page,
             "version": version, "licence": "BES terms and conditions of data use (research only; "
             "do not share with anyone who has not agreed to them)",
             "access": "manual: free BES account login required"}
    if zipfile.is_zipfile(file):
        entry["download_file"], entry["download_sha256"] = file.name, _sha(file)
        with zipfile.ZipFile(file) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".dta") and not n.startswith("__MACOSX")]
            if member:
                names = [n for n in names if n == member]
            if len(names) != 1:
                raise ValueError(f"expected one .dta in {file.name}, found {names}; pass --member")
            with zf.open(names[0]) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            entry["member"] = names[0]
    else:
        shutil.copyfile(file, dest)
        entry["download_file"] = file.name
    entry["sha256"], entry["bytes"] = _sha(dest), dest.stat().st_size
    manifest = load_manifest(data_dir)
    old = next((s for s in manifest["sources"] if s["id"] == source_id), None)
    if old and old["sha256"] != entry["sha256"]:
        raise RuntimeError(f"{source_id} already pinned to {old['sha256']}; give a new id for a new version")
    if old:
        entry["columns"] = old.get("columns", {})
        manifest["sources"][manifest["sources"].index(old)] = entry
    else:
        entry["columns"] = {}
        manifest["sources"].append(entry)
    save_manifest(data_dir, manifest)
    log = {"id": source_id, "url": page, "sha256": entry["sha256"], "download_file": entry["download_file"],
           "download_sha256": entry.get("download_sha256"), "method": "manual download by account holder",
           "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with (bes_dir(data_dir) / "fetch_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(log) + "\n")
    return entry


def verify_all(data_dir: Path) -> list[str]:
    """Return ids whose raw file is missing or no longer matches its pin."""
    bad = []
    for s in load_manifest(data_dir)["sources"]:
        p = raw_dir(data_dir) / f"{s['id']}.dta"
        if not p.exists() or _sha(p) != s["sha256"]:
            bad.append(s["id"])
    return bad


# ---------------------------------------------------------------- reading

def _reader(path: Path):
    import pandas as pd  # optional dependency, only needed for BES
    return pd.io.stata.StataReader(path)


def describe(data_dir: Path, source_id: str) -> dict:
    """Variables, labels and suggested mapping for one registered file."""
    path = raw_dir(data_dir) / f"{source_id}.dta"
    with _reader(path) as rd:
        labels = rd.variable_labels()
        value_labels = rd.value_labels()
        cols = list(labels)
    lower = {c.lower(): c for c in cols}
    suggest = {}
    for logical, cands in SUGGEST.items():
        for c in cands:
            hit = lower.get(c.lower()) or next((x for x in cols if re.fullmatch(rf"{re.escape(c)}_?W\d+", x, re.I)), None)
            if hit:
                suggest[logical] = hit
                break
    keywords = re.compile(r"vote|turnout|valid|weight|likely|party|serial|date|time", re.I)
    return {"id": source_id, "n_columns": len(cols), "suggested_columns": suggest,
            "relevant": {c: labels[c] for c in cols if keywords.search(c) or keywords.search(labels[c] or "")},
            "value_label_sets": len(value_labels)}


def read_columns(path: Path, columns: dict) -> list[dict]:
    """Read only the mapped columns, with value labels applied. Row index is kept as source_row."""
    import pandas as pd
    wanted = sorted(set(columns.values()))
    df = pd.read_stata(path, columns=wanted, convert_categoricals=True)
    out = []
    for i, rec in enumerate(df.to_dict("records")):
        row = {"source_row": i}
        for logical, col in columns.items():
            v = rec[col]
            row[logical] = None if (v is None or (isinstance(v, float) and v != v) or v is pd.NaT) else v
        out.append(row)
    return out


# ---------------------------------------------------------------- harmonising

def party(label, election: str) -> str | None:
    """Canonical party from a BES value label. None = no party (don't know, refused, did not vote)."""
    if label is None:
        return None
    s = str(label).strip().lower()
    if not s or re.search(r"don.?t know|refus|would not vote|wouldn.?t vote|did not vote|didn.?t vote|"
                          r"not vote|none|no party|spoil|not eligible|skipped|not asked|^nan$", s):
        return None
    if "liberal democrat" in s or s.startswith("lib dem"):
        return "LD"
    if "conservative" in s:
        return "CON"
    if "labour" in s:
        return "LAB"
    if "brexit party" in s or s.startswith("reform"):
        return "POPR"
    if "ukip" in s or "independence party" in s:
        return "POPR" if election in ("GE2015", "GE2017") else "OTH"
    if "green" in s:
        return "GRN"
    if "scottish national" in s or s == "snp":
        return "SNP"
    if "plaid" in s:
        return "PC"
    return "OTH"


def voted(label) -> int | None:
    """1 voted, 0 did not, None unknown/ineligible. Works for reported and validated turnout labels."""
    if label is None:
        return None
    s = str(label).strip().lower()
    if re.search(r"ineligible|not eligible|don.?t know|refus|unknown|not found|unable|no record|skipped", s):
        return None
    if re.search(r"^no\b|not vot|did not|didn.?t|^non.?voter|abstain", s):
        return 0
    if re.search(r"^yes\b|voted|^voter", s):
        return 1
    return None


LIKELIHOOD_WORDS = [("very unlikely", 0.0), ("fairly unlikely", 0.25), ("neither", 0.5),
                    ("fairly likely", 0.75), ("very likely", 1.0), ("certain", 1.0)]


def likelihood(label) -> float | None:
    """Stated probability of voting on [0, 1] from a 5-point label or a 0-10 score."""
    if label is None:
        return None
    s = str(label).strip().lower()
    for word, p in LIKELIHOOD_WORDS:
        if word in s:
            return p
    m = re.match(r"^(\d+(?:\.\d+)?)", s)
    if m and 0 <= float(m.group(1)) <= 10:
        return float(m.group(1)) / 10
    return None


def _weight(v) -> float | None:
    try:
        w = float(v)
    except (TypeError, ValueError):
        return None
    return w if w > 0 and w == w else None


def _day(v) -> date | None:
    if v is None:
        return None
    if hasattr(v, "date"):
        return v.date()
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def build_tables(data_dir: Path) -> dict[str, list[dict]]:
    """Respondent-level tables (kept in raw/, never committed).

    f2f:   one row per face-to-face respondent: reported turnout and vote, validated turnout, weights.
    panel: one row per panel respondent present in both the pre- and post-election wave.
    """
    manifest = load_manifest(data_dir)
    f2f, pre, post = [], {}, {}
    for s in manifest["sources"]:
        cols = s.get("columns") or {}
        missing = [c for c in REQUIRED[s["kind"]] if c not in cols]
        if missing:
            raise ValueError(f"{s['id']}: map columns {missing} in bes/sources.json (see `describe`)")
        el = s["election"]
        for r in read_columns(raw_dir(data_dir) / f"{s['id']}.dta", cols):
            base = {"election_id": el, "source_id": s["id"], "source_row": r["source_row"]}
            if s["kind"] == "f2f":
                f2f.append({**base, "respondent": r.get("id"),
                            "turnout_reported": voted(r["turnout_reported"]),
                            "turnout_validated": voted(r["turnout_validated"]),
                            "turnout_validated_label": r["turnout_validated"],
                            "vote_reported": party(r["vote_reported"], el),
                            "vote_reported_label": r["vote_reported"],
                            "weight": _weight(r["weight"]), "weight_vote": _weight(r.get("weight_vote"))})
            elif s["kind"] == "panel_pre":
                d = _day(r.get("date"))
                eday = GENERAL_ELECTIONS[el]
                if d is not None and not (eday - timedelta(days=FINAL_WINDOW) <= d < eday):
                    continue  # only the final week, to match the poll window
                pre[(el, r["id"])] = {**base, "respondent": r["id"], "pre_date": d.isoformat() if d else "",
                                      "intention": party(r["intention"], el), "intention_label": r["intention"],
                                      "likelihood": likelihood(r["likelihood"]), "likelihood_label": r["likelihood"],
                                      "weight": _weight(r["weight"])}
            else:
                post[(el, r["id"])] = {"post_source_id": s["id"], "post_source_row": r["source_row"],
                                       "turnout_reported": voted(r["turnout_reported"]),
                                       "vote_reported": party(r["vote_reported"], el),
                                       "vote_reported_label": r["vote_reported"]}
    panel = [{**p, **post[k]} for k, p in pre.items() if k in post]
    return {"f2f": f2f, "panel": panel, "panel_pre_only": len(pre) - len(panel)}


# ---------------------------------------------------------------- estimates

def shares(rows: list[dict], party_key: str, weight) -> dict | None:
    tot, acc = 0.0, {p: 0.0 for p in PARTIES}
    for r in rows:
        p, w = r.get(party_key), weight(r)
        if p is None or not w:
            continue
        acc[p] += w
        tot += w
    if tot == 0:
        return None
    out = {p: 100 * v / tot for p, v in acc.items()}
    out["LEAD"] = out["CON"] - out["LAB"]
    out["n"] = sum(1 for r in rows if r.get(party_key) is not None and weight(r))
    return out


def estimates(f2f: list[dict], panel: list[dict]) -> dict:
    """The quantities A, B, C, F (and a few diagnostics) for one election's respondents."""
    w = lambda r: r["weight"]
    a_rows = [r for r in panel if r["likelihood"] is not None]
    voters = [r for r in panel if r["turnout_reported"] == 1]
    return {
        "A": shares(a_rows, "intention", lambda r: (r["weight"] or 0) * r["likelihood"]),
        "A_unfiltered": shares(panel, "intention", w),
        "B": shares(voters, "intention", w),
        "C": shares(voters, "vote_reported", w),
        "F": shares([r for r in f2f if r["turnout_validated"] == 1], "vote_reported", w),
        "F_self_reported_voters": shares([r for r in f2f if r["turnout_reported"] == 1], "vote_reported", w),
        "F_vote_weight": shares([r for r in f2f if r["turnout_validated"] == 1], "vote_reported",
                                lambda r: r["weight_vote"]),
    }


def _boot(rows: list[dict], rng: random.Random) -> list[dict]:
    return [rows[rng.randrange(len(rows))] for _ in rows] if rows else rows


COMPONENTS = [("method", "P", "A"), ("turnout", "A", "B"), ("switching", "B", "C"),
              ("coverage", "C", "F"), ("residual", "F", "R")]


def decompose(election: str, f2f: list[dict], panel: list[dict], poll_avg: dict, result: dict,
              reps: int = BOOTSTRAP_REPS) -> list[dict]:
    """One row per party (and the Con-Lab lead): the five components and bootstrap SEs."""
    est = estimates(f2f, panel)
    rng = random.Random(f"{SEED}-{election}")
    boots = [estimates(_boot(f2f, rng), _boot(panel, rng)) for _ in range(reps)]
    rows = []
    for k in MAIN + ["LEAD"]:
        val = {"P": poll_avg.get(k), "R": result.get(k)}
        for q in "ABCF":
            val[q] = est[q][k] if est[q] else None
        row = {"election_id": election, "party": k, **{q: _r(v) for q, v in val.items()}}
        total = None if val["P"] is None or val["R"] is None else val["P"] - val["R"]
        row["poll_error"] = _r(total)
        acc = 0.0
        for name, hi, lo in COMPONENTS:
            d = None if val[hi] is None or val[lo] is None else val[hi] - val[lo]
            row[name] = _r(d)
            acc += d or 0.0
            draws = []
            for b in boots:
                bv = {"P": val["P"], "R": val["R"], **{q: (b[q][k] if b[q] else None) for q in "ABCF"}}
                if bv[hi] is not None and bv[lo] is not None:
                    draws.append(bv[hi] - bv[lo])
            row[f"{name}_se"] = _r(_sd(draws), 2)
        row["check_sum"] = _r(acc)
        for q in ("A_unfiltered", "F_self_reported_voters", "F_vote_weight"):
            row[q] = _r(est[q][k]) if est[q] else None
        row["n_panel"] = len(panel)
        row["n_f2f_validated_voters"] = est["F"]["n"] if est["F"] else 0
        rows.append(row)
    return rows


def _sd(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def _r(v, nd=2):
    return None if v is None else round(v, nd)


# ---------------------------------------------------------------- aggregate tables (committable)

def crosstab(rows: list[dict], a: str, b: str, election: str, table: str) -> list[dict]:
    """Weighted row percentages of b within a, with unweighted n; small cells suppressed."""
    cells, tot = {}, {}
    for r in rows:
        ka, kb, w = r.get(a), r.get(b), r.get("weight")
        if not w:
            continue
        ka, kb = ("none" if ka is None else ka), ("none" if kb is None else kb)
        c = cells.setdefault((ka, kb), [0.0, 0])
        c[0] += w
        c[1] += 1
        t = tot.setdefault(ka, [0.0, 0])
        t[0] += w
        t[1] += 1
    out = []
    for (ka, kb), (w, n) in sorted(cells.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        small = n < MIN_CELL
        out.append({"election_id": election, "table": table, "row": ka, "col": kb,
                    "row_pct": None if small else round(100 * w / tot[ka][0], 1),
                    "n": f"<{MIN_CELL}" if small else n,
                    "row_n": tot[ka][1] if tot[ka][1] >= MIN_CELL else f"<{MIN_CELL}"})
    return out


def _turnout_label(v):
    return {1: "voted", 0: "not_voted"}.get(v)


def turnout_by_party(f2f: list[dict], panel: list[dict], election: str) -> list[dict]:
    """Who over-reports turnout, and whose intenders turn out: the 'did supporters vote?' test."""
    out = []
    for p in PARTIES + [None]:
        g = [r for r in f2f if r["vote_reported"] == p and r["turnout_reported"] == 1
             and r["turnout_validated"] is not None and r["weight"]]
        if len(g) >= MIN_CELL:
            wsum = sum(r["weight"] for r in g)
            out.append({"election_id": election, "measure": "f2f_reported_voters_validated_as_voting",
                        "party": p or "none", "pct": round(100 * sum(r["weight"] for r in g if r["turnout_validated"] == 1) / wsum, 1),
                        "n": len(g)})
        g = [r for r in panel if r["intention"] == p and r["turnout_reported"] is not None and r["weight"]]
        if len(g) >= MIN_CELL:
            wsum = sum(r["weight"] for r in g)
            out.append({"election_id": election, "measure": "panel_intenders_reporting_voting",
                        "party": p or "none", "pct": round(100 * sum(r["weight"] for r in g if r["turnout_reported"] == 1) / wsum, 1),
                        "n": len(g)})
            lk = [r for r in g if r["likelihood"] is not None]
            if lk:
                out.append({"election_id": election, "measure": "panel_intenders_mean_stated_likelihood",
                            "party": p or "none",
                            "pct": round(100 * sum(r["weight"] * r["likelihood"] for r in lk) / sum(r["weight"] for r in lk), 1),
                            "n": len(lk)})
    return out


# ---------------------------------------------------------------- run

def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def run(data_dir: Path = DEFAULT_DATA_DIR, reps: int = BOOTSTRAP_REPS) -> dict:
    bad = verify_all(data_dir)
    if bad:
        raise RuntimeError(f"missing or changed BES files (re-ingest): {bad}")
    tables = build_tables(data_dir)
    derived = raw_dir(data_dir) / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    from .analysis import _write
    _write(derived / "bes_f2f_respondents.csv", tables["f2f"])
    _write(derived / "bes_panel_respondents.csv", tables["panel"])

    polls = {}
    for r in _read_csv(data_dir / "analysis" / "ge_decomposition.csv"):
        polls.setdefault(r["election_id"], {})[r["party"]] = float(r["poll_avg"])
    results = {}
    for r in _read_csv(data_dir / "results_national.csv"):
        results[r["election_id"]] = {p: float(r[p]) for p in ("CON", "LAB", "LD", "POPR") if r.get(p)}
    for d in (polls, results):
        for v in d.values():
            if "CON" in v and "LAB" in v:
                v["LEAD"] = v["CON"] - v["LAB"]

    elections = sorted({r["election_id"] for r in tables["f2f"]} | {r["election_id"] for r in tables["panel"]})
    decomp, xtabs, turnout = [], [], []
    for el in elections:
        f = [r for r in tables["f2f"] if r["election_id"] == el]
        p = [r for r in tables["panel"] if r["election_id"] == el]
        decomp += decompose(el, f, p, polls.get(el, {}), results.get(el, {}), reps)
        xtabs += crosstab(p, "intention", "vote_reported", el, "panel_intention_x_reported_vote")
        xtabs += crosstab([{**r, "a": _turnout_label(r["turnout_reported"]), "b": _turnout_label(r["turnout_validated"])}
                           for r in f], "a", "b", el, "f2f_reported_x_validated_turnout")
        turnout += turnout_by_party(f, p, el)
    out = data_dir / "analysis"
    _write(out / "bes_decomposition.csv", decomp)
    _write(out / "bes_crosstabs.csv", xtabs)
    _write(out / "bes_turnout_by_party.csv", turnout)
    summary = {"elections": elections, "f2f_respondents": len(tables["f2f"]),
               "panel_respondents_matched": len(tables["panel"]),
               "panel_pre_without_post": tables["panel_pre_only"], "bootstrap_reps": reps,
               "sources": [s["id"] for s in load_manifest(data_dir)["sources"]]}
    (out / "bes_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return {"summary": summary, "decomposition": decomp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("file", type=Path)
    i.add_argument("--id", required=True)
    i.add_argument("--election", required=True)
    i.add_argument("--kind", required=True, choices=KINDS)
    i.add_argument("--page", required=True)
    i.add_argument("--wave", type=int)
    i.add_argument("--version", default="")
    i.add_argument("--member")
    d = sub.add_parser("describe")
    d.add_argument("id")
    r = sub.add_parser("run")
    r.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    a = ap.parse_args()
    if a.cmd == "ingest":
        e = ingest(a.data_dir, a.file, a.id, a.election, a.kind, a.page, a.wave, a.version, a.member)
        print(json.dumps(e, indent=1))
    elif a.cmd == "describe":
        print(json.dumps(describe(a.data_dir, a.id), indent=1, default=str))
    else:
        res = run(a.data_dir, a.reps)
        print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
