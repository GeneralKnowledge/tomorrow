"""Build the normalised Public Sentiment vs Political Behaviour dataset from verified raw sources.

Outputs (all in data/sentiment/, all derived, all reproducible from sources.json):

- ``elections.csv``          one row per general election and by-election, with its date
- ``polls.csv``              one row per national voting-intention poll, with its own metadata
- ``results_national.csv``   GB vote shares per general election
- ``results_constituency.csv`` constituency votes, electorate and turnout for every GE and by-election

Every row carries ``source_id`` and ``source_row`` (1-based data row in that raw file), so each
number traces back to a pinned, checksummed upstream file. Where a value is an assumption rather
than a recorded fact (e.g. a publication date inferred from fieldwork), a ``*_basis`` column says so.

    python -m tomorrow.sentiment.build
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .fetch import DEFAULT_DATA_DIR, load_manifest, raw_path, verify

PARTIES = ["CON", "LAB", "LD", "POPR", "GRN", "SNP", "PC", "OTH"]
"""POPR is the populist-right challenger of the day: UKIP (to 2017), the Brexit Party (2019),
Reform UK (2024 on). In 2019 UKIP itself counts as OTH, matching how the poll tables report it."""

GENERAL_ELECTIONS = {
    "GE1992": date(1992, 4, 9), "GE1997": date(1997, 5, 1), "GE2001": date(2001, 6, 7),
    "GE2005": date(2005, 5, 5), "GE2010": date(2010, 5, 6), "GE2015": date(2015, 5, 7),
    "GE2017": date(2017, 6, 8), "GE2019": date(2019, 12, 12), "GE2024": date(2024, 7, 4),
}
PARLIAMENT_GE = {55: "GE2010", 56: "GE2015", 57: "GE2017", 58: "GE2019", 59: "GE2024"}

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def psephology_party(abbrev: str, popr: str) -> str:
    """Map a results abbreviation to a canonical party; ``popr`` is the populist-right code then."""
    a = abbrev.strip()
    if a in ("Con", "Lab", "LD", "SNP", "PC"):
        return {"Con": "CON", "Lab": "LAB", "LD": "LD", "SNP": "SNP", "PC": "PC"}[a]
    if a == "Green":
        return "GRN"
    return "POPR" if a == popr else "OTH"


# ---------------------------------------------------------------- poll parsing helpers

_FOOTNOTE = re.compile(r"\[[^\]]*\]")


def clean_text(s: str | None) -> str:
    s = _FOOTNOTE.sub("", s or "")
    s = re.sub(r"\(unpublished\)", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def parse_pct(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip()
    m = re.match(r"^<?\s*(\d+(?:\.\d+)?)\s*%?", s)
    return float(m.group(1)) if m else None


def parse_int(s: str | None) -> int | None:
    digits = re.sub(r"[^\d]", "", (s or "").split("(")[0])
    return int(digits) if digits else None


def parse_wiki_dates(text: str, year: int) -> tuple[date | None, date | None]:
    """Parse Wikipedia fieldwork strings like '6–7 Jun', '30 Apr–1 May', '28 Dec 2019–3 Jan'.

    ``year`` is the year the table row is listed under (that of the fieldwork end). Returns
    (start, end); start is None when only one day is given and equals end then.
    """
    t = clean_text(text).replace("—", "–").replace("-", "–")
    parts = [p.strip() for p in t.split("–") if p.strip()]
    if not parts:
        return None, None
    tok = re.compile(r"^(\d{1,2})(?:\s+([A-Za-z]{3,}))?(?:\s+(\d{4}))?$")

    def one(p):
        m = tok.match(p)
        if not m:
            return None
        d, mon, y = m.group(1), m.group(2), m.group(3)
        return int(d), (MONTHS.get(mon[:3].lower()) if mon else None), (int(y) if y else None)

    end = one(parts[-1])
    if not end or end[1] is None:
        return None, None
    ey = end[2] or year
    try:
        end_d = date(ey, end[1], end[0])
    except ValueError:
        return None, None
    if len(parts) == 1:
        return end_d, end_d
    st = one(parts[0])
    if not st:
        return None, end_d
    sm = st[1] or end[1]
    sy = st[2] or (ey - 1 if sm > end[1] else ey)
    try:
        return date(sy, sm, st[0]), end_d
    except ValueError:
        return None, end_d


POLLSTER_ALIASES = {
    "mori": "ipsos", "ipsos mori": "ipsos", "ipsos": "ipsos",
    "comres": "savanta", "savanta comres": "savanta", "savantacomres": "savanta", "savanta": "savanta",
    "icm research": "icm", "tns": "kantar", "tns bmrb": "kantar", "tns-bmrb": "kantar", "kantar public": "kantar",
    "kantar": "kantar", "verian": "kantar", "lord ashcroft": "ashcroft", "bmg research": "bmg",
    "harris interactive": "harris", "harris interative": "harris", "gfk": "nop", "gfk nop": "nop",
    "number cruncher politics": "ncp", "redfield & wilton": "redfield", "we think": "omnisis",
    "moreincommon": "more in common", "findoutnow": "find out now", "angus reid public opinion": "angus reid",
    "angus reid strategies": "angus reid", "freshwater": "freshwater strategy", "ipsos mor": "ipsos",
    "ipsos-mori": "ipsos", "comres-": "savanta", "lord ashcroft polls": "ashcroft", "people polling": "peoplepolling",
    "populus online": "populus",
}


def pollster_id(name: str) -> tuple[str, str]:
    """Canonical pollster id (renamed firms kept as one house) and poll type (standard or mrp)."""
    n = re.sub(r"\s*Archived .*$", "", name or "").strip()
    ptype = "mrp" if re.search(r"\((MRP|SRP)\)", n) else "standard"
    n = re.sub(r"\s*\((MRP|SRP)\)", "", n)
    n = n.split("/")[0].strip().lower()
    return POLLSTER_ALIASES.get(n, n), ptype


@dataclass
class Poll:
    poll_uid: str
    series: str
    pollster: str
    client: str
    fieldwork_start: str
    fieldwork_end: str
    published_date: str
    published_basis: str
    sample_size: int | None
    population: str
    mode: str
    headline_method: str
    shares: dict = field(default_factory=dict)
    source_id: str = ""
    source_row: int = 0

    def row(self) -> dict:
        d = asdict(self)
        d["pollster_id"], d["poll_type"] = pollster_id(self.pollster)
        shares = d.pop("shares")
        for p in PARTIES:
            v = shares.get(p)
            d[p] = "" if v is None else round(v, 2)
        return d


POLL_FIELDS = ([f for f in Poll.__dataclass_fields__ if f != "shares"][:3] + ["pollster_id", "poll_type"]
               + [f for f in Poll.__dataclass_fields__ if f != "shares"][3:] + PARTIES)

_IS_RESULT = re.compile(r"election|referendum|^results?$", re.I)

LAWTON_COLS = {
    "conservative": "CON", "labour": "LAB", "liberal_democrat": "LD", "green": "GRN",
    "scottish_national_party": "SNP", "plaid_cymru": "PC", "others": "OTH",
}
LAWTON_POPR = {"united_kingdom_independence_party": "UKIP", "brexit_party": "BRX", "reform_uk": "RUK"}


def _split_pollster(row: dict) -> tuple[str, str]:
    if row.get("pollster"):
        return clean_text(row["pollster"]), clean_text(row.get("client"))
    pc = clean_text(row.get("pollster_client"))
    if "/" in pc:
        a, b = pc.split("/", 1)
        return a.strip(), b.strip()
    return pc, ""


def _popr_for_date(d: date) -> str:
    if d >= date(2021, 1, 6):  # Brexit Party renamed Reform UK
        return "RUK"
    if d >= date(2019, 2, 1):
        return "BRX"
    return "UKIP"


def parse_lawton(path: Path, source_id: str) -> tuple[list[Poll], list[dict]]:
    """Parse one Wikipedia scrape. Returns polls plus any 'result' rows the page lists."""
    polls, results = [], []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), 1):
            pollster, client = _split_pollster(row)
            year = parse_int(row.get("year")) if (row.get("year") or "").strip().isdigit() else None
            if year is None:
                continue
            start, end = parse_wiki_dates(row.get("dates", ""), year)
            if end is None:
                continue
            shares = {}
            for col, code in LAWTON_COLS.items():
                if col in row:
                    shares[code] = parse_pct(row[col])
            popr = None
            for col, party in LAWTON_POPR.items():
                if col in row and party == _popr_for_date(end):
                    popr = parse_pct(row[col])
            shares["POPR"] = popr
            if shares.get("CON") is None or shares.get("LAB") is None:
                continue
            area = clean_text(row.get("area")) or "GB/UK (not stated)"
            if _IS_RESULT.search(pollster) or _IS_RESULT.search(client):
                if not re.search(r"general election|results? \(GB", pollster + client, re.I):
                    continue  # local, European or devolved elections printed as table markers
                results.append({"date": end, "area": area, "label": pollster, "shares": shares,
                                "source_id": source_id, "source_row": i})
                continue
            if not pollster or area not in ("GB", "UK", "GB/UK (not stated)"):
                continue
            uid = f"{source_id}:{i}"
            polls.append(Poll(uid, source_id.replace("lawton-wiki-", "wiki-lawton-"), pollster, client,
                              (start or end).isoformat(), end.isoformat(),
                              (end + timedelta(days=1)).isoformat(), "assumed:fieldwork_end+1",
                              parse_int(row.get("sample_size")), area, "unknown", "unknown",
                              shares, source_id, i))
    return polls, results


def parse_times_wiki(path: Path, source_id: str) -> list[Poll]:
    polls = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), 1):
            shares = {p: parse_pct(row.get(p if p != "POPR" else "REF")) for p in PARTIES}
            polls.append(Poll(row["poll_id"], source_id.replace("times-wiki-", "wiki-times-"), row["pollster"],
                              row.get("client", ""), row["fieldwork_start"], row["fieldwork_end"],
                              row["published_assumed"], "assumed:fieldwork_end+1",
                              parse_int(row.get("sample_size")), "GB/UK (not stated)", "unknown",
                              "unknown", shares, source_id, i))
    return polls


def parse_times_live(headlines: Path, meta: Path) -> list[Poll]:
    """Post-2024 polls the Times tracker read from pollsters' own tables (real publication dates)."""
    info = {}
    with meta.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            info[r["poll_id"]] = r
    polls = []
    with headlines.open(encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), 1):
            m = info.get(row["poll_id"], {})
            shares = {p: parse_pct(row.get(p if p != "POPR" else "REF")) for p in PARTIES}
            if row.get("RB") or row.get("YP"):
                extra = sum(parse_pct(row.get(k)) or 0 for k in ("RB", "YP"))
                shares["OTH"] = (shares.get("OTH") or 0) + extra
            polls.append(Poll(row["poll_id"], "times-live", m.get("pollster_id") or row["pollster_id"],
                              row.get("client", ""), row["fieldwork_start"], row["fieldwork_end"],
                              row["published_date"], "reported" if row["published_date"] else "unknown",
                              parse_int(row.get("sample_size_total")), row.get("geography_vi_base", ""),
                              m.get("mode", "") or "unknown", row.get("headline_method", "") or "unknown",
                              shares, "times-headlines-wide", i))
    return polls


# ---------------------------------------------------------------- results

GE_HEADER = ["ONS ID", "ONS region ID", "Constituency name", "County name", "Region name", "Country name",
             "Constituency type", "Party name", "Party abbreviation", "Electoral Commission party ID",
             "MNIS party ID", "Electoral Commission adjunct party ID", "Candidate first name",
             "Candidate surname", "Candidate gender", "Sitting MP", "Former MP", "Member MNIS ID", "Votes"]


def _rows(path: Path, header: list[str] | None = None):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if rows and rows[0] and rows[0][0].strip().startswith(("ONS", "By-election", "Election")):
        header, rows = [h.strip().lstrip("﻿") for h in rows[0]], rows[1:]
    return [(i, dict(zip(header, r))) for i, r in enumerate(rows, 1)]


def _key(d: dict, *starts: str) -> str:
    for k in d:
        if any(k.startswith(s) for s in starts):
            return k
    raise KeyError(starts)


def parse_constituency_results(data_dir: Path) -> tuple[list[dict], list[dict]]:
    out, elections = [], []
    for parl, ge in PARLIAMENT_GE.items():
        # ---- general election
        meta = {}
        for i, r in _rows(raw_path(data_dir, f"psephology-{parl}-general-election-constituencies"),
                          GE_HEADER[:7] + ["Declaration time", "fn", "sn", "g", "Result", "First", "Second",
                                           "Electorate", "Valid votes", "Invalid votes", "Majority"]):
            meta[r["ONS ID"]] = r
        sid = f"psephology-{parl}-general-election-candidacies"
        acc: dict[str, dict] = {}
        for i, r in _rows(raw_path(data_dir, sid), GE_HEADER):
            ons = r["ONS ID"]
            a = acc.setdefault(ons, {"election_id": ge, "date": GENERAL_ELECTIONS[ge].isoformat(), "ons_id": ons,
                                     "constituency": r["Constituency name"], "country": r["Country name"],
                                     "region": r["Region name"], "source_id": sid, "source_rows": [],
                                     **{p: 0 for p in PARTIES}})
            a[psephology_party(r["Party abbreviation"], _popr_for_date(GENERAL_ELECTIONS[ge]))] += int(r["Votes"])
            a["source_rows"].append(i)
        for ons, a in acc.items():
            m = meta[ons]
            a["electorate"], a["valid_votes"], a["invalid_votes"] = (
                int(m["Electorate"]), int(m["Valid votes"]), parse_int(m["Invalid votes"]))
            out.append(a)
        elections.append({"election_id": ge, "kind": "general", "date": GENERAL_ELECTIONS[ge].isoformat(),
                          "parliament": parl, "ons_id": "", "constituency": "", "writ_date": "",
                          "source_id": sid})
        # ---- by-elections in this parliament
        cmeta = {}
        for i, r in _rows(raw_path(data_dir, f"psephology-{parl}-by-elections-constituencies")):
            dk = _key(r, "By-election date", "Election date")
            cmeta[(r[dk], r[_key(r, "ONS ID")])] = r
        sid = f"psephology-{parl}-by-elections-candidacies"
        bacc: dict = {}
        for i, r in _rows(raw_path(data_dir, sid)):
            dk = _key(r, "By-election date", "Election date")
            ons = r[_key(r, "ONS ID")]
            d = _dmy(r[dk])
            eid = f"BY{d.isoformat()}-{ons}"
            a = bacc.setdefault((r[dk], ons), {"election_id": eid, "date": d.isoformat(), "ons_id": ons,
                                               "constituency": r["Constituency name"], "country": r["Country name"],
                                               "region": r["Region name"], "source_id": sid, "source_rows": [],
                                               **{p: 0 for p in PARTIES}})
            a[psephology_party(r["Party abbreviation"], _popr_for_date(d))] += int(r["Votes"])
            a["source_rows"].append(i)
        for k, a in bacc.items():
            m = cmeta[k]
            a["electorate"], a["valid_votes"] = int(m["Electorate"]), int(m["Valid votes"])
            a["invalid_votes"] = parse_int(m["Invalid votes"])  # "[x]" = not published
            out.append(a)
            elections.append({"election_id": a["election_id"], "kind": "by-election", "date": a["date"],
                              "parliament": parl, "ons_id": a["ons_id"], "constituency": a["constituency"],
                              "writ_date": _dmy(m["Writ date"]).isoformat(), "source_id": sid})
    # ---- notional 2019 on 2024 boundaries (baseline for 2024 swing tests)
    sid = "psephology-58-notional-2019-on-2024-boundaries"
    nacc: dict = {}
    with raw_path(data_dir, sid).open(encoding="utf-8-sig", newline="") as fh:
        for i, r in enumerate(csv.reader(fh), 1):
            ons = r[2]
            a = nacc.setdefault(ons, {"election_id": "GE2019-notional2024", "date": "2019-12-12", "ons_id": ons,
                                      "constituency": r[0], "country": r[5], "region": r[4], "source_id": sid,
                                      "source_rows": [], "electorate": int(r[8]), "valid_votes": int(r[9]),
                                      "invalid_votes": "", **{p: 0 for p in PARTIES}})
            a[psephology_party(r[13], "BRX")] += int(r[12])
            a["source_rows"].append(i)
    out.extend(nacc.values())
    for a in out:
        a["turnout"] = round(a["valid_votes"] / a["electorate"], 4) if a["electorate"] else ""
        a["source_rows"] = _ranges(a["source_rows"])
    return out, elections


def _dmy(s: str) -> date:
    d, m, y = s.strip().split("/")
    return date(int(y), int(m), int(d))


def _ranges(nums: list[int]) -> str:
    nums = sorted(nums)
    out, start, prev = [], nums[0], nums[0]
    for n in nums[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ";".join(out)


def national_results(constituency: list[dict], wiki_results: list[dict]) -> list[dict]:
    rows = []
    for ge in PARLIAMENT_GE.values():
        cs = [c for c in constituency if c["election_id"] == ge and c["country"] != "Northern Ireland"]
        tot = sum(c[p] for c in cs for p in PARTIES)
        rows.append({"election_id": ge, "date": GENERAL_ELECTIONS[ge].isoformat(), "population": "GB",
                     "tier": "official", "valid_votes": tot,
                     **{p: round(100 * sum(c[p] for c in cs) / tot, 2) for p in PARTIES},
                     "source_id": cs[0]["source_id"], "source_row": "sum of GB candidacies",
                     "note": "Computed from official constituency returns (Northern Ireland excluded)"})
    for ge, d in GENERAL_ELECTIONS.items():
        if ge in PARLIAMENT_GE.values():
            continue
        # Use the result row printed on that election's own poll page (other pages repeat it,
        # sometimes on a different GB/UK base).
        cands = [w for w in wiki_results if w["source_id"] == f"lawton-wiki-{d.year}"
                 and re.search(rf"{d.year}|general election", w["label"], re.I)]
        if not cands:
            continue
        w = cands[0]
        rows.append({"election_id": ge, "date": d.isoformat(), "population": f"{w['area']} (unverified)",
                     "tier": "secondary", "valid_votes": "",
                     **{p: ("" if w["shares"].get(p) is None else w["shares"][p]) for p in PARTIES},
                     "source_id": w["source_id"], "source_row": w["source_row"],
                     "note": "Result row printed in the Wikipedia poll table; GB vs UK base not verified"})
    return rows


# ---------------------------------------------------------------- build

def build(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    for src in load_manifest(data_dir):
        if not verify(raw_path(data_dir, src["id"]), src["sha256"]):
            raise RuntimeError(f"{src['id']} missing or altered; run python -m tomorrow.sentiment.fetch")
    polls: list[Poll] = []
    wiki_results: list[dict] = []
    for y in ["1992", "1997", "2001", "2005", "2010", "2012", "2015", "2017", "2019", "next"]:
        p, r = parse_lawton(raw_path(data_dir, f"lawton-wiki-{y}"), f"lawton-wiki-{y}")
        polls += p
        wiki_results += r
    for y in [2015, 2017, 2019, 2024]:
        polls += parse_times_wiki(raw_path(data_dir, f"times-wiki-ge{y}"), f"times-wiki-ge{y}")
    polls += parse_times_live(raw_path(data_dir, "times-headlines-wide"), raw_path(data_dir, "times-polls-meta"))

    constituency, elections = parse_constituency_results(data_dir)
    national = national_results(constituency, wiki_results)
    for ge, d in GENERAL_ELECTIONS.items():
        if not any(e["election_id"] == ge for e in elections):
            elections.append({"election_id": ge, "kind": "general", "date": d.isoformat(), "parliament": "",
                              "ons_id": "", "constituency": "", "writ_date": "",
                              "source_id": next((n["source_id"] for n in national if n["election_id"] == ge), "")})
    elections.sort(key=lambda e: (e["date"], e["election_id"]))

    _write(data_dir / "polls.csv", POLL_FIELDS, [p.row() for p in polls])
    cfields = ["election_id", "date", "ons_id", "constituency", "country", "region", "electorate",
               "valid_votes", "invalid_votes", "turnout", *PARTIES, "source_id", "source_rows"]
    _write(data_dir / "results_constituency.csv", cfields, constituency)
    nfields = ["election_id", "date", "population", "tier", "valid_votes", *PARTIES, "source_id", "source_row", "note"]
    _write(data_dir / "results_national.csv", nfields, sorted(national, key=lambda r: r["date"]))
    _write(data_dir / "elections.csv", ["election_id", "kind", "date", "writ_date", "parliament", "ons_id",
                                        "constituency", "source_id"], elections)
    summary = {"polls": len(polls), "constituency_results": len(constituency), "elections": len(elections),
               "by_elections": sum(e["kind"] == "by-election" for e in elections)}
    (data_dir / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    print(build(ap.parse_args().data_dir))


if __name__ == "__main__":
    main()
