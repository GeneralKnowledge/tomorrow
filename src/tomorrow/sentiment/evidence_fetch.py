"""Collect raw observations for the political evidence model (see docs/EVIDENCE_MODEL.md).

Unlike the git-pinned poll and results files, these sources are live APIs: the same request can
return different data later (Democracy Club is edited continuously; Wikimedia and GDELT revise
counts). So every response is saved under data/sentiment/evidence/raw/ with its retrieval time and
SHA-256 in evidence/fetch_log.jsonl, and the analysis reads only those saved files. Re-fetching
creates a new snapshot; it never silently replaces the one an analysis used.

    python -m tomorrow.sentiment.evidence_fetch [--only pageviews|gdelt|dc]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .fetch import DEFAULT_DATA_DIR

EV_DIR = DEFAULT_DATA_DIR / "evidence"
UA = "tomorrow-research/0.1 (forecasting research; github.com/GeneralKnowledge/tomorrow)"

# Wikipedia articles. Brexit Party and Reform UK are one registered party (EC PP7931) whose article
# moved title in 2021, so both titles are fetched and summed for that entity.
PAGEVIEW_ARTICLES = {
    "UKIP": ["UK_Independence_Party"],
    "BRX_REF": ["Brexit_Party", "Reform_UK"],
    "RB": ["Restore_Britain"],
    "LD": ["Liberal_Democrats_(UK)"],
    "GRN": ["Green_Party_of_England_and_Wales"],
}
PAGEVIEW_RANGE = ("20150701", "20261201")  # Wikimedia's per-article API starts July 2015

# GDELT DOC 2.0 news volume (articles from UK-based outlets mentioning the phrase). Starts 2017.
GDELT_QUERIES = {  # LD and GRN are comparison series, fetched last
    "UKIP": '(UKIP OR "UK Independence Party") sourcecountry:UK',
    "BRX": '"Brexit Party" sourcecountry:UK',
    # GDELT drops two-letter tokens, so the phrase "Reform UK" matches almost nothing (3 UK articles in
    # June 2024). Those snapshots are kept as a record of the failure; REFP is the usable series.
    "REF": '"Reform UK" sourcecountry:UK',
    "REFP": '"Reform party" sourcecountry:UK',
    "RB": '"Restore Britain" sourcecountry:UK',
    "LD": '"Liberal Democrats" sourcecountry:UK',
    "GRN": '"Green Party" sourcecountry:UK',
}
# Chunk start years requested per series (each case's era; UKIP to 2024 to see its decline).
GDELT_YEARS = {"UKIP": ("2017", "2024"), "BRX": ("2017", "2020"), "REF": ("2020", "2026"), "REFP": ("2020", "2026"), "RB": ("2025", "2026"),
               "LD": ("2017", "2026"), "GRN": ("2017", "2026")}
GDELT_ORDER = ["RB", "REFP", "REF", "BRX", "UKIP", "LD", "GRN"]  # the series the analysis needs first
GDELT_CHUNKS = [("20170101000000", "20191231235959"), ("20200101000000", "20221231235959"),
                ("20230101000000", "20231231235959"), ("20240101000000", "20241231235959"),
                ("20250101000000", "20251231235959"), ("20260101000000", "20261212235959")]

# Democracy Club: every GB by-election candidacy with votes (all parties, so shares can be computed).
DC_URL = ("https://candidates.democracyclub.org.uk/data/export_csv/?by_election=True&field_group=results"
          "&extra_fields=votes_cast&extra_fields=elected&extra_fields=turnout_reported&format=csv")


def _get(url: str, tries: int = 6, pause: float = 6.0) -> bytes:
    """GET through curl. Python's urllib stalled for minutes on these hosts behind the sandbox proxy
    while curl got through, so curl is used for every live fetch. Retries on 429/5xx and resets."""
    for i in range(tries):
        r = subprocess.run(["curl", "-s", "-m", "150", "-A", UA, "-w", "\n%{http_code}", url], capture_output=True)
        body, _, code = r.stdout.rpartition(b"\n")
        if code == b"200":
            return body
        if code == b"404":
            raise urllib.error.HTTPError(url, 404, "not found", None, None)
        if i < tries - 1:
            time.sleep(min(pause * (i + 1), 120))
    raise urllib.error.URLError(f"gave up after {tries} tries (last status {code.decode() or 'none'})")


def _save(name: str, url: str, body: bytes, ev_dir: Path) -> dict:
    raw = ev_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / name).write_bytes(body)
    entry = {"file": name, "url": url, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
             "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with (ev_dir / "fetch_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def fetch_pageviews(ev_dir: Path = EV_DIR) -> list[dict]:
    out = []
    for titles in PAGEVIEW_ARTICLES.values():
        for t in titles:
            if (ev_dir / "raw" / f"pageviews_{t}.json").exists():
                continue  # keep the snapshot already taken
            q = urllib.parse.quote(t, safe="")
            url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                   f"{q}/monthly/{PAGEVIEW_RANGE[0]}/{PAGEVIEW_RANGE[1]}")
            try:
                body = _get(url, tries=10, pause=60.0)  # Wikimedia rate-limits cloud IPs hard
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                body = b'{"items": []}'  # article did not exist in the range
            out.append(_save(f"pageviews_{t}.json", url, body, ev_dir))
            time.sleep(2)
    return out


def fetch_gdelt(ev_dir: Path = EV_DIR) -> list[dict]:
    out = []
    for key in GDELT_ORDER:
        q = GDELT_QUERIES[key]
        for a, b in GDELT_CHUNKS:
            if not (GDELT_YEARS[key][0] <= a[:4] <= GDELT_YEARS[key][1]):
                continue  # outside the case's era: GDELT throttles hard, so ask only for what is analysed
            if (ev_dir / "raw" / f"gdelt_{key}_{a[:8]}.json").exists():
                continue  # keep the snapshot already taken
            url = ("https://api.gdeltproject.org/api/v2/doc/doc?" + urllib.parse.urlencode(
                {"query": q, "mode": "timelinevolraw", "format": "json", "startdatetime": a, "enddatetime": b}))
            try:
                body = _get(url, tries=20, pause=30.0)
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                print(f"gdelt {key} {a[:8]}: gave up ({exc}); the gap is left visible")
                continue
            out.append(_save(f"gdelt_{key}_{a[:8]}.json", url, body, ev_dir))
            time.sleep(8)  # GDELT asks for at most one request every 5 seconds
    return out


def fetch_dc(ev_dir: Path = EV_DIR) -> list[dict]:
    return [_save("dc_by_elections.csv", DC_URL, _get(DC_URL), ev_dir)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["pageviews", "gdelt", "dc"])
    args = ap.parse_args()
    jobs = {"pageviews": fetch_pageviews, "dc": fetch_dc, "gdelt": fetch_gdelt}
    for name, fn in jobs.items():
        if args.only in (None, name):
            got = fn()
            print(f"{name}: {len(got)} file(s)")


if __name__ == "__main__":
    main()
