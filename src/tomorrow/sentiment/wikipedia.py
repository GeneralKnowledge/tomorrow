"""Constituency polls for by-elections, and a check of the poll scrapes, from Wikipedia.

Pages are fetched politely (one request every five seconds, backing off on HTTP 429, generic user agent) and pinned to the
revision that was read: every row records the ``oldid``, so
``https://en.wikipedia.org/w/index.php?oldid=<revision_id>`` shows exactly the table it came from.
Raw HTML stays in the gitignored ``raw/wikipedia/`` folder. The extracted rows are committed with
``revision_id``, ``retrieved_at`` and ``table_sha256`` (a hash of the extracted table text).

Wikipedia gives fieldwork dates, not publication dates, so ``published_basis`` is
``assumed:fieldwork_end+1``, as for the national poll tables. Polls can also be added to a page
after the vote (for instance private polls released later); the analysis only counts polls whose
fieldwork ended before polling day, and cannot tell whether a poll was public at the time.

    python -m tomorrow.sentiment.wikipedia            # fetch pages, write data/sentiment/wiki_*.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .build import PARTIES, _popr_for_date, clean_text, parse_int, parse_pct, parse_wiki_dates, pollster_id
from .fetch import DEFAULT_DATA_DIR

UA = "TomorrowResearchBot/0.1 (historical election research)"
BASE = "https://en.wikipedia.org/wiki/"
PAUSE = 5.0

HEADER_MAP = [
    (re.compile(r"^(con|conservative)", re.I), "CON"),
    (re.compile(r"^(lab|labour)", re.I), "LAB"),
    (re.compile(r"^(lib dem|ld|liberal democrat)", re.I), "LD"),
    (re.compile(r"^(green|grn)", re.I), "GRN"),
    (re.compile(r"^snp", re.I), "SNP"),
    (re.compile(r"^(plaid|pc)", re.I), "PC"),
    (re.compile(r"^(others?|oth)", re.I), "OTH"),
]
POPR_HEADERS = {"UKIP": re.compile(r"^ukip", re.I), "BRX": re.compile(r"^brexit", re.I),
                "RUK": re.compile(r"^(reform|ref)", re.I)}


def fetch_page(title: str, cache: Path | None = None) -> tuple[str, int, str] | None:
    """Fetch a page (or reuse this run's cached copy). Backs off on HTTP 429."""
    slug = re.sub(r"[^\w-]+", "_", title)
    cached = cache / f"title_{slug}.html" if cache else None
    if cached and cached.exists():
        html = cached.read_text(encoding="utf-8")
    elif cached and (cache / f"title_{slug}.missing").exists():
        return None
    else:
        url = BASE + urllib.parse.quote(title.replace(" ", "_"))
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    html = resp.read().decode("utf-8")
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    if cache:
                        (cache / f"title_{slug}.missing").write_text("404")
                    return None
                if e.code != 429 or attempt == 5:
                    raise
                time.sleep(int(e.headers.get("Retry-After") or 0) or 30 * (attempt + 1))
        time.sleep(PAUSE)
        if cached:
            cached.write_text(html, encoding="utf-8")
    rev = int(re.search(r'"wgRevisionId":(\d+)', html).group(1))
    canonical = re.search(r'"wgPageName":"([^"]+)"', html).group(1)
    return html, rev, canonical


def _col_name(col) -> str:
    if isinstance(col, tuple):
        parts = [str(c) for c in col if not str(c).startswith("Unnamed")]
        return parts[0] if parts else str(col[0])
    return str(col)


def poll_tables(html: str):
    import pandas as pd  # optional dependency, only needed to refresh from Wikipedia

    for t in pd.read_html(io.StringIO(html)):
        names = [_col_name(c) for c in t.columns]
        low = [n.lower() for n in names]
        if any("pollster" in n or "polling organisation" in n for n in low) and any("date" in n or "fieldwork" in n for n in low):
            t.columns = names
            yield t


def rows_from_table(t, election_day: date, default_year: int | None = None) -> list[dict]:
    names = list(t.columns)
    pcol = next(n for n in names if "pollster" in n.lower() or "polling organisation" in n.lower())
    dcol = next(n for n in names if "date" in n.lower() or "fieldwork" in n.lower())
    ncol = next((n for n in names if "sample" in n.lower()), None)
    ccol = next((n for n in names if "client" in n.lower()), None)
    party_cols = {}
    popr = _popr_for_date(election_day)
    meta = {pcol, dcol, ncol, ccol}
    other_cols = []
    hypothetical = False
    for n in names:
        if n in meta or re.match(r"^(lead|area|margin|turnout)", n.strip(), re.I):
            continue
        if "(" in n:  # e.g. "Labour (Burnham)": a named-candidate scenario, not a standard question
            hypothetical = True
        code = None
        for rx, c in HEADER_MAP:
            if rx.match(n.strip()) and c not in party_cols.values():
                code = c
                break
        if POPR_HEADERS[popr].match(n.strip()):
            code = "POPR"
        if code and code != "OTH":
            party_cols[n] = code
        else:
            other_cols.append(n)  # named minor parties and "Others" are summed into OTH
    out = []
    for i, r in enumerate(t.to_dict("records"), 1):
        pollster = clean_text(str(r[pcol]))
        if not pollster or re.search(r"election|result", pollster, re.I):
            continue
        dtext = clean_text(str(r[dcol]))
        ym = re.search(r"(\d{4})", dtext)
        start, end = parse_wiki_dates(re.sub(r"\s*\d{4}\s*", " ", dtext).strip(),
                                      int(ym.group(1)) if ym else (default_year or election_day.year))
        if end is None:
            continue
        shares = {code: parse_pct(str(r[col])) for col, code in party_cols.items()}
        if all(v is None for v in shares.values()):
            continue  # event rows such as "London Bridge terror attack" span the table
        oth = [parse_pct(str(r[c])) for c in other_cols]
        shares["OTH"] = sum(v for v in oth if v is not None) if any(v is not None for v in oth) else None
        out.append({"table_row": i, "scenario": "hypothetical" if hypothetical else "standard", "pollster": pollster, "client": clean_text(str(r[ccol])) if ccol else "",
                    "fieldwork_start": (start or end).isoformat(), "fieldwork_end": end.isoformat(),
                    "sample_size": parse_int(str(r[ncol])) if ncol else None, **shares})
    return out


def by_election_titles(e: dict) -> list[str]:
    year = e["date"][:4]
    name = e["constituency"]
    smart = " ".join(w if w in ("and", "of", "upon", "the") else w[:1].upper() + w[1:]
                     for w in name.replace(",", "").split())
    return list(dict.fromkeys([f"{year} {name.replace(',', '')} by-election", f"{year} {name} by-election",
                               f"{year} {smart} by-election"]))


def fetch_by_election_polls(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    raw = data_dir / "raw" / "wikipedia"
    raw.mkdir(parents=True, exist_ok=True)
    with (data_dir / "elections.csv").open(encoding="utf-8") as fh:
        elections = [e for e in csv.DictReader(fh) if e["kind"] == "by-election"]
    polls, pages = [], []
    for e in elections:
        eday = date.fromisoformat(e["date"])
        got = None
        for title in by_election_titles(e):
            got = fetch_page(title, raw)
            if got:
                break
        if not got:
            pages.append({"election_id": e["election_id"], "title": by_election_titles(e)[0], "found": False})
            continue
        html, rev, canonical = got
        retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        for k, t in enumerate(poll_tables(html), 1):
            rows += [{**r, "table": k} for r in rows_from_table(t, eday)]
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()
        pages.append({"election_id": e["election_id"], "title": canonical, "found": True, "revision_id": rev,
                      "url": f"https://en.wikipedia.org/w/index.php?oldid={rev}", "retrieved_at": retrieved,
                      "poll_rows": len(rows), "table_sha256": digest})
        for r in rows:
            pid, ptype = pollster_id(r["pollster"])
            end = date.fromisoformat(r["fieldwork_end"])
            polls.append({"poll_uid": f"wiki-{rev}:t{r['table']}r{r['table_row']}", "scenario": r["scenario"], "election_id": e["election_id"],
                          "constituency": e["constituency"], "election_date": e["date"],
                          "pollster": r["pollster"], "pollster_id": pid, "poll_type": ptype, "client": r["client"],
                          "fieldwork_start": r["fieldwork_start"], "fieldwork_end": r["fieldwork_end"],
                          "published_date": (end + timedelta(days=1)).isoformat(),
                          "published_basis": "assumed:fieldwork_end+1", "sample_size": r["sample_size"] or "",
                          "population": "constituency adults (as reported by pollster)",
                          **{p: "" if r.get(p) is None else r[p] for p in PARTIES},
                          "source_id": f"wikipedia:{canonical}", "revision_id": rev, "source_table": r["table"],
                          "source_row": r["table_row"]})
    _write(data_dir / "wiki_by_election_polls.csv", polls)
    with (data_dir / "wiki_pages.jsonl").open("a", encoding="utf-8") as fh:
        for p in pages:
            fh.write(json.dumps(p) + "\n")
    return {"pages_found": sum(p["found"] for p in pages), "pages_missing": sum(not p["found"] for p in pages),
            "by_elections_with_polls": len({p["election_id"] for p in polls}), "poll_rows": len(polls)}


def _write(path: Path, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    print(fetch_by_election_polls(ap.parse_args().data_dir))


if __name__ == "__main__":
    main()


def national_year_tables(html: str):
    """Only the national voting-intention tables, which sit under a bare year heading.

    The same pages also carry Scottish, Welsh, regional, constituency, sub-group and seat-projection
    tables with the same columns; those are skipped.
    """
    import pandas as pd
    from bs4 import BeautifulSoup

    seen_year = False
    for table in BeautifulSoup(html, "lxml").select("table.wikitable"):
        head = table.find_previous(["h2", "h3", "h4"])
        is_year = bool(head and re.fullmatch(r"\d{4}", head.get_text(" ", strip=True)))
        if not is_year:
            if seen_year:
                break  # the national run of year tables is over; later year headings are leader ratings etc.
            continue
        seen_year = True
        for t in poll_tables(str(table)):
            yield int(head.get_text(" ", strip=True)), t


GE_PAGES = {"GE2015": "Opinion polling for the 2015 United Kingdom general election",
            "GE2017": "Opinion polling for the 2017 United Kingdom general election",
            "GE2019": "Opinion polling for the 2019 United Kingdom general election",
            "GE2024": "Opinion polling for the 2024 United Kingdom general election"}


def fetch_ge_final_polls(data_dir: Path = DEFAULT_DATA_DIR, days: int = 7) -> list[dict]:
    """Final-week national polls read straight from Wikipedia, to check the third-party scrapes."""
    from .build import GENERAL_ELECTIONS

    raw = data_dir / "raw" / "wikipedia"
    raw.mkdir(parents=True, exist_ok=True)
    out = []
    for ge, title in GE_PAGES.items():
        eday = GENERAL_ELECTIONS[ge]
        html, rev, canonical = fetch_page(title, raw)
        for k, (year, t) in enumerate(national_year_tables(html), 1):
            for r in rows_from_table(t, eday, year):
                end = date.fromisoformat(r["fieldwork_end"])
                if not (eday - timedelta(days=days) <= end < eday):
                    continue
                pid, ptype = pollster_id(r["pollster"])
                out.append({"election_id": ge, "pollster": r["pollster"], "pollster_id": pid, "poll_type": ptype,
                            "fieldwork_end": r["fieldwork_end"], "sample_size": r["sample_size"] or "",
                            **{p: "" if r.get(p) is None else r[p] for p in ("CON", "LAB", "LD", "POPR")},
                            "source_id": f"wikipedia:{canonical}", "revision_id": rev, "source_table": k,
                            "source_row": r["table_row"]})
    _write(data_dir / "wiki_ge_final_week_polls.csv", out)
    return out
