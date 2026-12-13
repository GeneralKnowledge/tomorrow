"""Political evidence model: conventional polls as one sensor among several.

Research question (Reuben, 13 Dec 2026): what evidence of political support exists outside the
conventional polling process, and how does it develop into observable electoral behaviour? The
broader hypothesis is that conventional polling under-observes emerging political support, and the
task is to find out under what conditions.

Two rules shape the code:

* **Observations are kept apart from interpretations.** ``observations.csv`` holds what each sensor
  recorded (a count, a share, a vote), one row per entity, sensor and month, with its source.
  Everything in ``analysis.json`` is an interpretation and says which model produced it.
* **Correlated sensors are not independent confirmations.** Each sensor names the latent drivers it
  responds to (``SENSORS[...]["drivers"]``). Sensors that share a driver are grouped, and the analysis
  measures how far they actually move together before any of them is allowed to add information.

Cases are analysed separately, never pooled as if interchangeable: UKIP after the 2016 referendum,
the Brexit Party (2019-20), Reform UK's emergence (2021 to the 2024 election) and after it, and
Restore Britain (2026).

    python -m tomorrow.sentiment.evidence_fetch   # snapshot the live sources (once)
    python -m tomorrow.sentiment.evidence         # build observations and analyses
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from . import analysis as pr3
from . import invisible_vote as iv
from .fetch import DEFAULT_DATA_DIR

EV_DIR = DEFAULT_DATA_DIR / "evidence"

# ------------------------------------------------------------------ the sensor registry
SENSORS = {
    "national_poll": {
        "measures": "stated vote intention when asked by a pollster (prompted list)",
        "population": "online panel members (mostly), weighted to GB adults; turnout-filtered",
        "misses": "people outside panels; parties not on the first screen; weak or unstable preferences; "
                  "people unwilling to name a party",
        "drivers": ["stated_preference", "national_attention"],
        "unit": "% of GB vote intention", "reachable": True,
        "source": "PR 3 dataset (Wikipedia scrapes to 2024; The Times tracker 2024-26)",
        "coverage": "1992-2026 toplines; prompt metadata only 2024-26",
    },
    "constituency_poll": {
        "measures": "stated vote intention with every local candidate named",
        "population": "a few hundred respondents in one seat",
        "misses": "most contests (only high-profile by-elections are polled); small samples",
        "drivers": ["stated_preference", "local_campaign"],
        "unit": "% in the seat", "reachable": True,
        "source": "Wikipedia by-election pages (PR 3 wikipedia.py; Restore rows in invisible_vote/)",
        "coverage": "about 20 by-elections 2010-26",
    },
    "news_volume": {
        "measures": "how often UK online news mentions the party",
        "population": "UK news outlets in GDELT's crawl",
        "misses": "tone (praise and attack count the same); TV, radio, print-only; social media; names GDELT cannot "
                  "search (it drops two-letter words, so \"Reform UK\" is measured as \"Reform party\")",
        "drivers": ["national_attention", "news_events"],
        "unit": "share of all UK articles GDELT monitored, per million: daily mean over the month x 30",
        "reachable": True, "source": "GDELT DOC 2.0 API (api.gdeltproject.org)", "coverage": "2017-2026",
    },
    "wiki_pageviews": {
        "measures": "people looking the party up (a proxy for search interest)",
        "population": "English Wikipedia readers worldwide (not only UK voters)",
        "misses": "people who search elsewhere or never look anything up; curiosity is not support",
        "drivers": ["national_attention", "news_events", "curiosity"],
        "unit": "monthly human pageviews of the party's article", "reachable": True,
        "source": "Wikimedia pageviews API (wikimedia.org)", "coverage": "July 2015-2026",
    },
    "candidates": {
        "measures": "organisation: whether the party finds a candidate for a contest",
        "population": "every GB council by-election in Democracy Club's database",
        "misses": "paper candidates (a name on a ballot is not a campaign); main elections",
        "drivers": ["organisation", "strategy"],
        "unit": "share of that month's council by-elections with a candidate from the party",
        "reachable": True, "source": "Democracy Club candidates export (candidates.democracyclub.org.uk)",
        "coverage": "2016-2026",
    },
    "council_by_election_share": {
        "measures": "actual votes where the party stood",
        "population": "voters in contested wards (turnout about 25-30%)",
        "misses": "wards the party skipped (selection); low and unrepresentative turnout",
        "drivers": ["votes", "organisation", "local_campaign", "strategy"],
        "unit": "% of valid votes, single-seat contests", "reachable": True,
        "source": "Democracy Club candidates export (votes cast for every candidate)", "coverage": "2016-2026",
    },
    "westminster_result": {
        "measures": "actual votes at general and parliamentary by-elections",
        "population": "voters", "misses": "only happens rarely; candidate effects",
        "drivers": ["votes"], "unit": "% of valid votes", "reachable": True,
        "source": "UK Parliament results (ukparliament/psephology, pinned)", "coverage": "2010-2026",
    },
    # Asked for but not measurable from here, recorded so the gap is explicit.
    "unprompted_recognition": {
        "measures": "whether people name the party without a list", "drivers": ["stated_preference"],
        "reachable": False,
        "why_not": "No pollster in The Times tracker publishes an unprompted vote question; YouGov and others "
                   "run unprompted 'most important issue' questions but not unprompted party choice. Would "
                   "need a commissioned question.",
    },
    "search_trends": {
        "measures": "Google search interest", "drivers": ["national_attention", "curiosity"], "reachable": False,
        "why_not": "Google Trends has no official API and blocks automated access; Wikipedia pageviews stand in.",
    },
    "social_media": {
        "measures": "discussion and supporter networks online", "drivers": ["national_attention", "organisation"],
        "reachable": False,
        "why_not": "X's API is paid; Reddit and Bluesky are not on the allowed hosts. Even with access, "
                   "volume measures loudness, not prevalence (PR 3's expression-bias point).",
    },
    "donations": {
        "measures": "money given to the party", "drivers": ["organisation"], "reachable": False,
        "why_not": "search.electoralcommission.org.uk is allowed but sits behind a Cloudflare challenge "
                   "that refuses automated clients (HTTP 403). Quarterly reports could be downloaded by hand.",
    },
    "volunteering_membership": {
        "measures": "activists and members", "drivers": ["organisation"], "reachable": False,
        "why_not": "No public series. Parties' own membership claims (e.g. Restore 130,000 in June 2026, "
                   "via Wikipedia) are self-reported and unaudited.",
    },
}

DRIVER_NOTE = ("Drivers are hypotheses about what moves each sensor. Sensors that share a driver must not "
               "be counted as independent confirmations; the analysis measures how much they co-move.")

# Cases: entity, era label, months covered.
CASES = [
    ("UKIP", "UKIP after the referendum", "2016-07", "2019-01"),
    ("BRX_REF", "Brexit Party", "2019-02", "2020-12"),
    ("BRX_REF", "Reform UK, emergence to GE2024", "2021-01", "2024-07"),
    ("BRX_REF", "Reform UK after GE2024", "2024-08", "2026-12"),
    ("RB", "Restore Britain", "2026-02", "2026-12"),
]
DC_PARTY = {"PP85": "UKIP", "PP84": "UKIP", "PP7931": "BRX_REF", "PP18382": "RB"}
GDELT_KEYS = {"UKIP": ["UKIP"], "BRX_REF": ["BRX", "REFP"], "RB": ["RB"]}  # REF ("Reform UK") is broken in GDELT


def _month(d: str) -> str:
    return d[:7]


def _months(a: str, b: str) -> list[str]:
    y, m = int(a[:4]), int(a[5:7])
    out = []
    while f"{y:04d}-{m:02d}" <= b:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _prev(mo: str, k: int = 1) -> str:
    y, m = int(mo[:4]), int(mo[5:7])
    for _ in range(k):
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return f"{y:04d}-{m:02d}"


# ------------------------------------------------------------------ observations

def obs_pageviews(ev_dir: Path) -> dict:
    out = defaultdict(float)
    from .evidence_fetch import PAGEVIEW_ARTICLES, PAGEVIEW_RANGE
    for ent, titles in PAGEVIEW_ARTICLES.items():
        for t in titles:
            f = ev_dir / "raw" / f"pageviews_{t}.json"
            if not f.exists():
                continue
            last = PAGEVIEW_RANGE[1][:4] + "-" + PAGEVIEW_RANGE[1][4:6]
            for it in json.loads(f.read_text()).get("items", []):
                mo = it["timestamp"][:4] + "-" + it["timestamp"][4:6]
                if mo >= last:
                    continue  # the range ends on day 1 of this month: a partial month, not comparable
                out[(ent, mo)] += it["views"]
    return dict(out)


def obs_news(ev_dir: Path) -> dict:
    """Daily (articles / all monitored UK articles) per million, averaged over the month, x30."""
    out = defaultdict(float)
    days = defaultdict(int)
    for f in sorted((ev_dir / "raw").glob("gdelt_*.json")):
        key = f.name.split("_")[1]
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        for tl in d.get("timeline", []):
            for pt in tl["data"]:
                mo = pt["date"][:4] + "-" + pt["date"][4:6]
                if pt["norm"]:
                    out[(key, mo)] += 1e6 * pt["value"] / pt["norm"]
                    days[(key, mo)] += 1
    return {k: 30 * v / days[k] for k, v in out.items()}  # monthly equivalent of the daily mean


def obs_dc(ev_dir: Path) -> tuple[list[dict], dict]:
    """Council by-election contests (single seat, full votes) and monthly stand rates."""
    with (ev_dir / "raw" / "dc_by_elections.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    ballots = defaultdict(list)
    for r in rows:
        ballots[r[3]].append(r)
    contests, per_month = [], defaultdict(lambda: defaultdict(int))
    for b, cs in ballots.items():
        if not b.startswith("local.") or cs[0][9] == "t":
            continue
        mo = _month(cs[0][4])
        per_month[mo]["contests"] += 1
        stood = {DC_PARTY[c[7]] for c in cs if c[7] in DC_PARTY}
        for ent in stood:
            per_month[mo][ent] += 1
        if cs[0][10] != "1" or any(c[11] == "" for c in cs):
            continue
        tot = sum(int(c[11]) for c in cs)
        if tot == 0:
            continue
        for c in cs:
            if c[7] in DC_PARTY:
                contests.append({"ballot": b, "date": cs[0][4], "month": mo, "entity": DC_PARTY[c[7]],
                                 "share": 100 * int(c[11]) / tot, "candidates": len(cs)})
    return contests, per_month


def obs_polls(data_dir: Path) -> dict:
    """Monthly national poll average per entity (equal weight per poll; standard polls only)."""
    data = pr3.load(data_dir)
    acc = defaultdict(list)
    for p in data["polls"]:
        if p["poll_type"] != "standard" or p.get("POPR") is None:
            continue
        d = p["_end"]
        ent = "UKIP" if d < date(2019, 2, 1) else "BRX_REF"
        acc[(ent, d.isoformat()[:7])].append(p["POPR"])
    # The PR 3 series stops at the times-live cut; Restore comes from the tracker (all reporting pollsters)
    for p in iv.load_polls(data_dir):
        if p["RB"] is not None and p["poll_type"] == "standard_vi" and not p["restore_commissioned"]:
            acc[("RB", p["end"].isoformat()[:7])].append(p["RB"])
    return {k: st.fmean(v) for k, v in acc.items() if v}


def build_observations(data_dir: Path = DEFAULT_DATA_DIR, ev_dir: Path = EV_DIR) -> tuple[list[dict], list[dict]]:
    pv, news, polls = obs_pageviews(ev_dir), obs_news(ev_dir), obs_polls(data_dir)
    contests, per_month = obs_dc(ev_dir)
    rows = []

    def add(ent, mo, sensor, value, source):
        rows.append({"entity": ent, "month": mo, "sensor": sensor, "value": round(value, 4), "source": source})

    for (ent, mo), v in sorted(polls.items()):
        add(ent, mo, "national_poll", v, "PR 3 polls.csv / Times tracker")
    for (ent, mo), v in sorted(pv.items()):
        if ent in ("UKIP", "BRX_REF", "RB", "LD", "GRN"):
            add(ent, mo, "wiki_pageviews", v, "Wikimedia pageviews API")
    for (key, mo), v in sorted(news.items()):
        add(key, mo, "news_volume", v, "GDELT DOC 2.0")
    for mo, d in sorted(per_month.items()):
        add("ALL", mo, "council_by_elections_held", d["contests"], "Democracy Club")
        for ent in ("UKIP", "BRX_REF", "RB"):
            if d["contests"]:
                add(ent, mo, "candidates", 100 * d[ent] / d["contests"], "Democracy Club")
    by = defaultdict(list)
    for c in contests:
        by[(c["entity"], c["month"])].append(c["share"])
    for (ent, mo), v in sorted(by.items()):
        add(ent, mo, "council_by_election_share", st.fmean(v), "Democracy Club")
        add(ent, mo, "council_by_elections_contested", len(v), "Democracy Club")
    return rows, contests


def panel(rows: list[dict]) -> dict:
    """entity -> month -> sensor -> value. News series are mapped to entities by GDELT_KEYS (Brexit Party
    and "Reform party" are summed into BRX_REF); series not in GDELT_KEYS (the broken "Reform UK"
    query, LD, GRN) stay in observations.csv but are not used."""
    key_to_ent = {k: e for e, ks in GDELT_KEYS.items() for k in ks}
    p = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        ent = r["entity"]
        if r["sensor"] == "news_volume":
            if ent not in key_to_ent:
                continue
            e = key_to_ent[ent]
            p[e][r["month"]]["news_volume"] = p[e][r["month"]].get("news_volume", 0) + r["value"]
            continue
        p[ent][r["month"]][r["sensor"]] = r["value"]
    return p


# ------------------------------------------------------------------ interpretations

def _corr(x, y):
    if len(x) < 6:
        return None
    try:
        return st.correlation(x, y)
    except st.StatisticsError:
        return None


def _sig(c, n) -> str:
    """Whether |rho| exceeds the approximate 95% null band 1.96/sqrt(n-1). With 20-40 months most
    correlations below about 0.35-0.45 are indistinguishable from zero."""
    if c is None or n < 6:
        return ""
    return "yes" if abs(c) > 1.96 / math.sqrt(n - 1) else "no"


def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def co_movement(p: dict, sensors=("national_poll", "news_volume", "wiki_pageviews", "candidates",
                                   "council_by_election_share")) -> list[dict]:
    """Spearman correlation of month-on-month log changes, per case. High values mean two sensors are
    largely one signal and must not be counted twice."""
    out = []
    for ent, label, a, b in CASES:
        months = _months(a, b)
        for i, s1 in enumerate(sensors):
            for s2 in sensors[i + 1:]:
                xs, ys = [], []
                for mo in months:
                    pm = _prev(mo)
                    v = [p[ent].get(mo, {}).get(s1), p[ent].get(pm, {}).get(s1),
                         p[ent].get(mo, {}).get(s2), p[ent].get(pm, {}).get(s2)]
                    if all(x and x > 0 for x in v):
                        xs.append(math.log(v[0] / v[1]))
                        ys.append(math.log(v[2] / v[3]))
                c = _corr(_rank(xs), _rank(ys)) if len(xs) >= 6 else None
                out.append({"case": label, "sensor_a": s1, "sensor_b": s2, "months": len(xs),
                            "spearman_change": round(c, 2) if c is not None else "",
                            "beyond_noise_95": _sig(c, len(xs))})
    return out


def lead_lag(p: dict, target="national_poll", sensors=("news_volume", "wiki_pageviews", "candidates")) -> list[dict]:
    """Does a change in a sensor this month go with a change in the polls next month (lead), or follow
    a change in the polls last month (lag)? Log changes, Spearman, for each case and pooled."""
    out = []
    groups = [(c[1], [c]) for c in CASES] + [("pooled", CASES)]
    for gname, cases in groups:
        for s in sensors:
            for k in (-2, -1, 0, 1, 2):  # k>0: sensor leads polls by k months
                xs, ys = [], []
                for ent, label, a, b in cases:
                    for mo in _months(a, b):
                        t = mo
                        for _ in range(abs(k)):
                            t = _prev(t) if k < 0 else _next(t)
                        vs = [p[ent].get(mo, {}).get(s), p[ent].get(_prev(mo), {}).get(s),
                              p[ent].get(t, {}).get(target), p[ent].get(_prev(t), {}).get(target)]
                        if all(x and x > 0 for x in vs):
                            xs.append(math.log(vs[0] / vs[1]))
                            ys.append(math.log(vs[2] / vs[3]))
                c = _corr(_rank(xs), _rank(ys))
                out.append({"case": gname, "sensor": s, "sensor_leads_polls_by_months": k, "n": len(xs),
                            "spearman_change": round(c, 3) if c is not None else "",
                            "beyond_noise_95": _sig(c, len(xs))})
    return out


def _next(mo: str) -> str:
    y, m = int(mo[:4]), int(mo[5:7])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y:04d}-{m:02d}"


def _ols(X, y):
    """Least squares with a small ridge for stability; returns coefficients."""
    k = len(X[0])
    A = [[sum(X[r][i] * X[r][j] for r in range(len(X))) + (1e-6 if i == j else 0) for j in range(k)] for i in range(k)]
    bvec = [sum(X[r][i] * y[r] for r in range(len(X))) for i in range(k)]
    # Gaussian elimination
    for i in range(k):
        piv = max(range(i, k), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        bvec[i], bvec[piv] = bvec[piv], bvec[i]
        for r in range(i + 1, k):
            f = A[r][i] / A[i][i]
            for c in range(i, k):
                A[r][c] -= f * A[i][c]
            bvec[r] -= f * bvec[i]
    beta = [0.0] * k
    for i in reversed(range(k)):
        beta[i] = (bvec[i] - sum(A[i][c] * beta[c] for c in range(i + 1, k))) / A[i][i]
    return beta


FEATURE_SETS = {
    "polls_only": ["log_poll"],
    "polls+local_history": ["log_poll", "log_local_hist"],
    "polls+local_history+attention": ["log_poll", "log_local_hist", "log_news", "log_pageviews"],
    "polls+local_history+organisation": ["log_poll", "log_local_hist", "log_stand_rate"],
    "all": ["log_poll", "log_local_hist", "log_news", "log_pageviews", "log_stand_rate"],
    "local_history_only": ["log_local_hist"],
}
# Two comparisons, each scored on its own common sample. A: every contest with polls, local history and
# candidate data (all cases). B: the subset that also has news and pageviews, to test attention.
COMPARISONS = {
    "A_organisation": {"needs": ["poll", "prior", "stand"],
                       "sets": ["polls_only", "local_history_only", "polls+local_history",
                                "polls+local_history+organisation"]},
    "B_attention": {"needs": ["poll", "prior", "stand", "news", "pv"],
                    "sets": ["polls_only", "polls+local_history", "polls+local_history+attention",
                             "polls+local_history+organisation", "all"]},
}


def case_of(entity: str, month: str) -> str:
    for ent, label, a, b in CASES:
        if ent == entity and a <= month <= b:
            return label
    return "outside the case windows"


def incremental_value(p: dict, contests: list[dict]) -> dict:
    return {name: _incremental(p, contests, c["needs"], c["sets"]) for name, c in COMPARISONS.items()}


def _incremental(p: dict, contests: list[dict], needs: list[str], sets: list[str]) -> dict:
    """Chronological test: predict the party's share in each council by-election from information
    available the month before, adding one sensor family at a time. A sensor family earns its place
    only if it lowers the error on contests the model has not seen."""
    hist = defaultdict(list)
    for c in sorted(contests, key=lambda c: c["date"]):
        hist[c["entity"]].append(c)
    rows = []
    for c in contests:
        pm = _prev(c["month"])
        pe = p[c["entity"]]
        poll = pe.get(pm, {}).get("national_poll") or pe.get(_prev(pm), {}).get("national_poll")
        prior = [x["share"] for x in hist[c["entity"]] if _prev(c["month"], 6) <= x["month"] < c["month"]]
        news = pe.get(pm, {}).get("news_volume")
        pv = pe.get(pm, {}).get("wiki_pageviews")
        sr = pe.get(pm, {}).get("candidates")
        have = {"poll": bool(poll), "prior": len(prior) >= 3, "stand": sr is not None,
                "news": news is not None, "pv": pv is not None}
        if not all(have[n] for n in needs):
            continue
        # small offsets keep months with zero coverage or zero candidates in the sample
        rows.append({**c, "log_poll": math.log(poll), "log_local_hist": math.log(st.fmean(prior)),
                     "log_news": math.log((news or 0) + 1), "log_pageviews": math.log((pv or 0) + 100),
                     "log_stand_rate": math.log(sr + 0.5),
                     "y": math.log(max(c["share"], 0.1))})
    rows.sort(key=lambda r: r["date"])
    periods = sorted({r["date"][:4] + ("H1" if r["date"][5:7] <= "06" else "H2") for r in rows})
    res = {name: defaultdict(list) for name in ["national_poll_as_is"] + sets}
    preds = []
    for per in periods:
        test = [r for r in rows if r["date"][:4] + ("H1" if r["date"][5:7] <= "06" else "H2") == per]
        train = [r for r in rows if r["date"] < test[0]["date"]]
        if len(train) < 60:
            continue
        for r in test:  # naive reference: the party gets its national poll share
            e = abs(math.exp(r["log_poll"]) - r["share"])
            res["national_poll_as_is"]["all"].append(e)
            res["national_poll_as_is"][case_of(r["entity"], r["month"])].append(e)
        for name in sets:
            feats = FEATURE_SETS[name]
            X = [[1.0] + [r[f] for f in feats] for r in train]
            beta = _ols(X, [r["y"] for r in train])
            for r in test:
                yhat = math.exp(beta[0] + sum(b * r[f] for b, f in zip(beta[1:], feats)))
                e = abs(yhat - r["share"])
                res[name]["all"].append(e)
                res[name][case_of(r["entity"], r["month"])].append(e)
                if name in ("polls+local_history", sets[-1]):
                    preds.append({"period": per, "entity": r["entity"], "ballot": r["ballot"], "model": name,
                                  "actual": round(r["share"], 2), "predicted": round(yhat, 2)})
    def mae(v):
        return round(st.fmean(v), 2) if v else None
    summary = {name: {k: {"contests": len(e), "mae": mae(e)} for k, e in v.items()} for name, v in res.items()}
    # full-sample coefficients for the largest model, for interpretation only
    if rows:
        X = [[1.0] + [r[f] for f in FEATURE_SETS[sets[-1]]] for r in rows]
        beta = _ols(X, [r["y"] for r in rows])
        summary["_full_sample_coefficients"] = dict(zip(["intercept"] + FEATURE_SETS[sets[-1]], [round(b, 3) for b in beta]))
    summary["_usable_contests"] = len(rows)
    summary["_usable_by_case"] = dict(Counter(case_of(r["entity"], r["month"]) for r in rows))
    return {"summary": summary, "predictions": preds}


def visibility(p: dict, lo: float = 2.0, hi: float = 8.0) -> list[dict]:
    """Each case's months with a national poll share between lo and hi: attention, organisation and
    local results per poll point. Matching on poll level compares parties at the same polled size."""
    out = []
    for ent, label, a, b in CASES:
        ms = [mo for mo in _months(a, b) if p[ent].get(mo, {}).get("national_poll") is not None
              and lo <= p[ent][mo]["national_poll"] <= hi]
        if not ms:
            out.append({"case": label, "months_in_band": 0})
            continue

        def per_point(s):
            v = [p[ent][mo][s] / p[ent][mo]["national_poll"] for mo in ms if p[ent][mo].get(s)]
            return (round(st.fmean(v), 3), len(v)) if v else ("", 0)
        news, n_news = per_point("news_volume")
        pv, n_pv = per_point("wiki_pageviews")
        stand, _ = per_point("candidates")
        loc = [p[ent][mo]["council_by_election_share"] / p[ent][mo]["national_poll"] for mo in ms
               if p[ent][mo].get("council_by_election_share") and p[ent][mo].get("council_by_elections_contested", 0) >= 2]
        out.append({"case": label, "months_in_band": len(ms),
                    "mean_poll": round(st.fmean(p[ent][mo]["national_poll"] for mo in ms), 2),
                    "news_per_poll_point": news, "news_months": n_news,
                    "pageviews_per_poll_point": round(pv) if pv != "" else "", "pageview_months": n_pv,
                    "stand_rate_per_poll_point": stand,
                    "local_share_to_poll_ratio": round(st.median(loc), 2) if loc else "", "local_months": len(loc)})
    return out


def _write(path: Path, rows: list[dict]) -> None:
    iv._write(path, rows)


def run(data_dir: Path = DEFAULT_DATA_DIR, ev_dir: Path = EV_DIR) -> dict:
    rows, contests = build_observations(data_dir, ev_dir)
    _write(ev_dir / "observations.csv", rows)
    (ev_dir / "sensors.json").write_text(json.dumps({"note": DRIVER_NOTE, "sensors": SENSORS}, indent=1) + "\n",
                                         encoding="utf-8")
    p = panel(rows)
    out_dir = ev_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    cm = co_movement(p)
    ll = lead_lag(p)
    inc = incremental_value(p, contests)
    vis = visibility(p)
    _write(out_dir / "co_movement.csv", cm)
    _write(out_dir / "lead_lag.csv", ll)
    _write(out_dir / "visibility.csv", vis)
    _write(out_dir / "incremental_predictions.csv",
           [{"comparison": k, **r} for k, v in inc.items() for r in v["predictions"]])
    res = {"cases": CASES, "co_movement": cm, "lead_lag": ll,
           "incremental_value": {k: v["summary"] for k, v in inc.items()}, "visibility": vis}
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["incremental_value"], indent=1))
    for v in r["visibility"]:
        print(v)
