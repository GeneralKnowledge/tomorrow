"""Error analysis for the Public Sentiment vs Political Behaviour dataset.

This module does not build a forecasting model. It asks, for each election, *what kind* of gap
there was between what polls said and what voters did, using only polls that were knowable before
polling day.

Four analyses:

1. ``ge_decomposition``   per general election and party: the final-week pollster average's error
   split into a timing part (late movement the polls were already showing) and a residual
   systematic part, with a test of whether the residual is larger than sampling and house-effect
   noise can explain ("insufficient data"), and the coverage of each poll's nominal 95% margin.
2. ``pollster_correlation``  how much pollsters' errors move together, within and across elections,
   and the effective number of independent pollsters that implies.
3. ``constituency_translation``  for general elections with a comparable previous result, how much
   of the constituency-level miss is the national poll error and how much is local variation in
   how national sentiment turned into votes.
4. ``by_election_translation``  whether national polling, applied to the constituency's previous
   result, tells you more about a by-election than the previous result alone, and how that
   depends on turnout.

What these can and cannot separate is written in docs/SENTIMENT_VS_BEHAVIOUR.md. In short: national
toplines identify *shared, systematic* error and timing, and rule noise in or out, but they cannot by
themselves split the systematic part into measurement, coverage and turnout translation. That needs
respondent-level data with validated turnout (British Election Study), which is not reachable here.

    python -m tomorrow.sentiment.analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

from .build import GENERAL_ELECTIONS, PARTIES
from .fetch import DEFAULT_DATA_DIR

GE_SERIES = {
    "GE1992": "wiki-lawton-1992", "GE1997": "wiki-lawton-1997", "GE2001": "wiki-lawton-2001",
    "GE2005": "wiki-lawton-2005", "GE2010": "wiki-lawton-2010", "GE2015": "wiki-times-ge2015",
    "GE2017": "wiki-times-ge2017", "GE2019": "wiki-times-ge2019", "GE2024": "wiki-times-ge2024",
}
CROSSCHECK_SERIES = {"GE2015": "wiki-lawton-2015", "GE2017": "wiki-lawton-2017", "GE2019": "wiki-lawton-2019",
                     "GE2024": "wiki-lawton-next"}
BY_ELECTION_SERIES = {55: ["wiki-lawton-2012", "wiki-lawton-2015"], 56: ["wiki-lawton-2017"],
                      57: ["wiki-lawton-2019"], 58: ["wiki-lawton-next"], 59: ["times-live"]}
PREV_GE = {"GE2015": "GE2010", "GE2017": "GE2015", "GE2019": "GE2017", "GE2024": "GE2019-notional2024"}
FINAL_WINDOW = 7
TREND_WINDOW = 28
DEFAULT_N = 1000
MAIN = ["CON", "LAB", "LD", "POPR"]


# ---------------------------------------------------------------- loading

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(data_dir: Path) -> dict:
    def rows(name):
        with (data_dir / name).open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    polls = rows("polls.csv")
    for p in polls:
        p["_end"] = date.fromisoformat(p["fieldwork_end"])
        # unknown publication date: never treated as knowable before any vote
        p["_pub"] = date.fromisoformat(p["published_date"]) if p["published_date"] else date.max
        p["_n"] = int(p["sample_size"]) if p["sample_size"] else None
        for k in PARTIES:
            p[k] = _num(p[k])
    nat = {r["election_id"]: {**r, **{k: _num(r[k]) for k in PARTIES}} for r in rows("results_national.csv")}
    cons = rows("results_constituency.csv")
    for c in cons:
        for k in PARTIES + ["valid_votes", "electorate"]:
            c[k] = _num(c[k]) or 0.0
    return {"polls": polls, "national": nat, "constituency": cons, "elections": rows("elections.csv")}


def knowable(polls: list[dict], series: set[str], before: date, window: int) -> list[dict]:
    """Polls whose fieldwork ended before polling day, published by polling day, inside the window.

    For rows whose publication date is assumed (fieldwork end + 1), this keeps eve-of-poll polls
    whose fieldwork ended the day before; those were, in practice, published on polling-day morning.
    """
    lo = before - timedelta(days=window)
    return [p for p in polls if p["series"] in series and p["poll_type"] == "standard"
            and lo <= p["_end"] < before and p["_pub"] <= before]


def last_per_pollster(polls: list[dict]) -> list[dict]:
    best = {}
    for p in sorted(polls, key=lambda p: (p["_end"], p["_n"] or 0)):
        best[p["pollster_id"]] = p
    return list(best.values())


def lead(d: dict) -> float | None:
    return None if d.get("CON") is None or d.get("LAB") is None else d["CON"] - d["LAB"]


def sampling_var(share: float, n: int) -> float:
    q = min(max(share / 100.0, 0.005), 0.995)
    return 1e4 * q * (1 - q) / n


# ---------------------------------------------------------------- 1. GE decomposition

def _trend_slope(polls: list[dict], party: str, eday: date) -> float | None:
    """Pooled within-pollster slope of share on days-before-election (points per day)."""
    by = defaultdict(list)
    for p in polls:
        if p.get(party) is not None:
            by[p["pollster_id"]].append(((eday - p["_end"]).days, p[party]))
    sxy = sxx = 0.0
    for pts in by.values():
        if len(pts) < 2:
            continue
        mx = st.fmean(x for x, _ in pts)
        my = st.fmean(y for _, y in pts)
        sxy += sum((x - mx) * (y - my) for x, y in pts)
        sxx += sum((x - mx) ** 2 for x, _ in pts)
    return sxy / sxx if sxx > 0 else None


def ge_decomposition(data: dict, series_map: dict = GE_SERIES) -> list[dict]:
    out = []
    for ge, series in series_map.items():
        eday = GENERAL_ELECTIONS[ge]
        res = data["national"].get(ge)
        if not res:
            continue
        final = last_per_pollster(knowable(data["polls"], {series}, eday, FINAL_WINDOW))
        trend_polls = knowable(data["polls"], {series}, eday, TREND_WINDOW)
        known_n = [p["_n"] for p in final if p["_n"]]
        for party in MAIN + ["LEAD"]:
            truth = lead(res) if party == "LEAD" else res.get(party)
            vals = [(p, lead(p) if party == "LEAD" else p.get(party)) for p in final]
            vals = [(p, v) for p, v in vals if v is not None]
            if truth is None or len(vals) < 2:
                continue
            k = len(vals)
            avg = st.fmean(v for _, v in vals)
            errors = [v - truth for _, v in vals]
            var_s = []
            for p, v in vals:
                n = p["_n"] or (int(st.median(known_n)) if known_n else DEFAULT_N)
                if party == "LEAD":
                    c, l = p["CON"] / 100, p["LAB"] / 100
                    var_s.append(1e4 * (c + l - (c - l) ** 2) / n)
                else:
                    var_s.append(sampling_var(v, n))
            samp_sd = math.sqrt(st.fmean(var_s))
            between_sd = st.stdev([v for _, v in vals])
            house_sd = math.sqrt(max(0.0, between_sd ** 2 - samp_sd ** 2))
            se_avg = math.sqrt((samp_sd ** 2 + house_sd ** 2) / k)
            if party == "LEAD":
                sc, sl = _trend_slope(trend_polls, "CON", eday), _trend_slope(trend_polls, "LAB", eday)
                slope = None if sc is None or sl is None else sc - sl
            else:
                slope = _trend_slope(trend_polls, party, eday)
            mean_days = st.fmean((eday - p["_end"]).days for p, _ in vals)
            timing = (slope * mean_days) if slope is not None else 0.0  # avg - trend projected to polling day
            total = avg - truth
            residual = total - timing
            within = [abs(e) <= 1.96 * math.sqrt(v) for e, v in zip(errors, var_s)]
            out.append({
                "election_id": ge, "party": party, "result": round(truth, 2), "poll_avg": round(avg, 2),
                "pollsters": k, "polls_in_trend_window": len(trend_polls),
                "sample_size_known": f"{len(known_n)}/{k}",
                "total_error": round(total, 2), "timing_component": round(timing, 2),
                "residual_systematic": round(residual, 2), "se_of_average": round(se_avg, 2),
                "residual_z": round(residual / se_avg, 2) if se_avg else None,
                "sampling_sd": round(samp_sd, 2), "between_pollster_sd": round(between_sd, 2),
                "house_effect_sd": round(house_sd, 2),
                "share_of_poll_mse_shared": round(total ** 2 / st.fmean(e * e for e in errors), 3)
                if any(errors) else None,
                "polls_within_nominal_95pct": f"{sum(within)}/{k}",
                "final_errors": {p["pollster_id"]: round(e, 2) for (p, _), e in zip(vals, errors)},
            })
    return out


def series_crosscheck(data: dict) -> list[dict]:
    """Same elections, two independent scrapes of Wikipedia: do they give the same final average?"""
    a = {(r["election_id"], r["party"]): r for r in ge_decomposition(data)}
    b = {(r["election_id"], r["party"]): r for r in ge_decomposition(data, CROSSCHECK_SERIES)}
    return [{"election_id": k[0], "party": k[1], "primary_avg": a[k]["poll_avg"], "crosscheck_avg": b[k]["poll_avg"],
             "primary_pollsters": a[k]["pollsters"], "crosscheck_pollsters": b[k]["pollsters"],
             "difference": round(a[k]["poll_avg"] - b[k]["poll_avg"], 2)} for k in sorted(a) if k in b]


def wikipedia_crosscheck(data: dict, data_dir: Path) -> dict:
    """Final-week polls read directly from Wikipedia vs the third-party scrape used as primary."""
    path = data_dir / "wiki_ge_final_week_polls.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        wiki = [r for r in csv.DictReader(fh) if r["poll_type"] == "standard"]
    out = {}
    for ge in ("GE2015", "GE2017", "GE2019", "GE2024"):
        eday = GENERAL_ELECTIONS[ge]
        ours = knowable(data["polls"], {GE_SERIES[ge]}, eday, FINAL_WINDOW)
        key = lambda pid, end, c, l: (pid, end, float(c), float(l))
        a = {key(p["pollster_id"], p["fieldwork_end"], p["CON"], p["LAB"]) for p in ours}
        b = {key(r["pollster_id"], r["fieldwork_end"], r["CON"], r["LAB"]) for r in wiki if r["election_id"] == ge}
        out[ge] = {"primary_polls": len(a), "wikipedia_polls": len(b), "identical": len(a & b),
                   "only_primary": len(a - b), "only_wikipedia": len(b - a)}
    return out


# ---------------------------------------------------------------- 2. pollster correlation

def pollster_correlation(decomp: list[dict], min_elections: int = 4, parties=("CON", "LAB", "LD")) -> dict:
    errs = defaultdict(dict)  # pollster -> {(ge, party): err}
    common = {}
    for r in decomp:
        if r["party"] not in parties:
            continue
        common[(r["election_id"], r["party"])] = r["total_error"]
        for pid, e in r["final_errors"].items():
            errs[pid][(r["election_id"], r["party"])] = e
    elections_per = {pid: len({g for g, _ in d}) for pid, d in errs.items()}
    keep = sorted(p for p, n in elections_per.items() if n >= min_elections)

    def corr(x, y):
        if len(x) < 6 or st.pstdev(x) == 0 or st.pstdev(y) == 0:
            return None
        return st.correlation(x, y)

    raw, house = [], []
    pairs = []
    for a, b in combinations(keep, 2):
        ks = sorted(set(errs[a]) & set(errs[b]))
        if len(ks) < 6:
            continue
        xa, xb = [errs[a][k] for k in ks], [errs[b][k] for k in ks]
        ra = corr(xa, xb)
        # house effects: remove the cross-pollster average error for that election and party
        ha = [errs[a][k] - common[k] for k in ks]
        hb = [errs[b][k] - common[k] for k in ks]
        rh = corr(ha, hb)
        pairs.append({"a": a, "b": b, "items": len(ks), "error_corr": None if ra is None else round(ra, 2),
                      "house_effect_corr": None if rh is None else round(rh, 2)})
        if ra is not None:
            raw.append(ra)
        if rh is not None:
            house.append(rh)
    rho = st.fmean(raw) if raw else None

    def n_eff(k):
        return None if rho is None else round(k / (1 + (k - 1) * max(rho, 0)), 2)

    # benefit of averaging: RMSE of single polls vs RMSE of the pollster average
    singles = [e for pid in errs for e in errs[pid].values()]
    avgs = list(common.values())
    ks = [len([1 for pid in errs if key in errs[pid]]) for key in common]
    rmse = lambda xs: math.sqrt(st.fmean(x * x for x in xs))
    return {
        "pollsters_with_min_elections": keep, "min_elections": min_elections, "pairs": pairs,
        "mean_pairwise_error_corr": None if rho is None else round(rho, 3),
        "mean_pairwise_house_effect_corr": round(st.fmean(house), 3) if house else None,
        "effective_independent_pollsters_if_10": n_eff(10), "effective_independent_pollsters_if_5": n_eff(5),
        "rmse_single_final_poll": round(rmse(singles), 2), "rmse_pollster_average": round(rmse(avgs), 2),
        "rmse_average_if_errors_independent": round(rmse(singles) / math.sqrt(st.fmean(ks)), 2),
        "items": len(avgs),
    }


# ---------------------------------------------------------------- 3. GE constituency translation

def _shares(c: dict) -> dict:
    tot = sum(c[p] for p in PARTIES) or 1.0
    return {p: 100 * c[p] / tot for p in PARTIES}


def constituency_translation(data: dict, decomp: list[dict]) -> list[dict]:
    out = []
    avg = {(r["election_id"], r["party"]): r["poll_avg"] for r in decomp}
    for ge, prev in PREV_GE.items():
        prev_ge = "GE2019" if prev.startswith("GE2019-") else prev
        cur = {c["ons_id"]: c for c in data["constituency"] if c["election_id"] == ge and c["country"] != "Northern Ireland"}
        old = {c["ons_id"]: c for c in data["constituency"] if c["election_id"] == prev and c["country"] != "Northern Ireland"}
        nat_now, nat_prev = data["national"][ge], data["national"][prev_ge]
        for party in ["CON", "LAB", "LD", "POPR"]:
            if (ge, party) not in avg or nat_prev.get(party) is None:
                continue
            true_swing = nat_now[party] - nat_prev[party]
            poll_swing = avg[(ge, party)] - nat_prev[party]
            local, polled, by_region = [], [], defaultdict(list)
            turnout_change, local_dev = [], []
            for ons, c in cur.items():
                if ons not in old:
                    continue
                s_now, s_old = _shares(c)[party], _shares(old[ons])[party]
                if s_old == 0 and s_now == 0:
                    continue
                dev = s_now - max(0.0, s_old + true_swing)  # local deviation from uniform national swing
                local.append(dev)
                polled.append(s_now - max(0.0, s_old + poll_swing))
                by_region[c["region"] or c["country"]].append(dev)
                t_new = c["valid_votes"] / c["electorate"] if c["electorate"] else None
                t_old = old[ons]["valid_votes"] / old[ons]["electorate"] if old[ons]["electorate"] else None
                if t_new and t_old:
                    turnout_change.append(100 * (t_new - t_old))
                    local_dev.append(dev)
            if len(local) < 50:
                continue
            mse_polled = st.fmean(x * x for x in polled)
            national_part = (poll_swing - true_swing) ** 2
            regions = sorted(((r, round(st.fmean(v), 2), len(v)) for r, v in by_region.items()), key=lambda t: t[1])
            out.append({
                "election_id": ge, "baseline": prev, "party": party, "constituencies": len(local),
                "national_swing_actual": round(true_swing, 2), "national_swing_polled": round(poll_swing, 2),
                "rmse_uns_with_polls": round(math.sqrt(mse_polled), 2),
                "rmse_uns_with_true_national": round(math.sqrt(st.fmean(x * x for x in local)), 2),
                "share_of_mse_from_national_poll_error": round(national_part / mse_polled, 3) if mse_polled else None,
                "region_mean_deviation_low": regions[0], "region_mean_deviation_high": regions[-1],
                "corr_turnout_change_vs_local_deviation": round(st.correlation(turnout_change, local_dev), 3)
                if len(turnout_change) > 10 else None,
            })
    return out


# ---------------------------------------------------------------- 4. by-election translation

def by_election_translation(data: dict, window: int = 14) -> tuple[list[dict], dict]:
    cons = defaultdict(dict)
    for c in data["constituency"]:
        cons[c["election_id"]][c["ons_id"]] = c
    parl_ge = {55: "GE2010", 56: "GE2015", 57: "GE2017", 58: "GE2019", 59: "GE2024"}
    rows = []
    for e in data["elections"]:
        if e["kind"] != "by-election":
            continue
        parl = int(e["parliament"])
        ge = parl_ge[parl]
        bday = date.fromisoformat(e["date"])
        by = cons[e["election_id"]].get(e["ons_id"])
        base = cons[ge].get(e["ons_id"])
        if not by or not base or by["country"] == "Northern Ireland":
            continue
        polls = last_per_pollster(knowable(data["polls"], set(BY_ELECTION_SERIES[parl]), bday, window))
        if len(polls) < 2:
            continue
        nat = data["national"][ge]
        sb, sa = _shares(base), _shares(by)
        rec = {"election_id": e["election_id"], "date": e["date"], "constituency": e["constituency"],
               "country": by["country"], "pollsters": len(polls),
               "turnout_ge": round(base["valid_votes"] / base["electorate"], 3),
               "turnout_by": round(by["valid_votes"] / by["electorate"], 3)}
        abs_hist, abs_uns, abs_prop = [], [], []
        for p in ["CON", "LAB", "LD", "POPR", "GRN"]:
            vals = [x[p] for x in polls if x.get(p) is not None]
            if len(vals) < 2 or nat.get(p) is None:
                continue
            pavg = st.fmean(vals)
            uns = max(0.0, sb[p] + pavg - nat[p])
            prop = sb[p] * (pavg / nat[p]) if nat[p] > 0 else sb[p]
            rec[f"{p}_ge"] = round(sb[p], 1)
            rec[f"{p}_by"] = round(sa[p], 1)
            rec[f"{p}_uns_pred"] = round(uns, 1)
            rec[f"{p}_natl_swing"] = round(pavg - nat[p], 1)
            abs_hist.append(abs(sa[p] - sb[p]))
            abs_uns.append(abs(sa[p] - uns))
            abs_prop.append(abs(sa[p] - prop))
        if not abs_hist:
            continue
        rec["mae_history_only"] = round(st.fmean(abs_hist), 2)
        rec["mae_uniform_swing"] = round(st.fmean(abs_uns), 2)
        rec["mae_proportional_swing"] = round(st.fmean(abs_prop), 2)
        rows.append(rec)

    # government party: largest party at the GE that opened the parliament (Con 2010-24, Lab 2024-)
    def gov(d):
        return "LAB" if d >= "2024-07-05" else "CON"
    gov_err_uns, gov_err_hist, gov_turnout = [], [], []
    for r in rows:
        g = gov(r["date"])
        if f"{g}_by" in r:
            gov_err_uns.append(r[f"{g}_by"] - r[f"{g}_uns_pred"])
            gov_err_hist.append(r[f"{g}_by"] - r[f"{g}_ge"])
            gov_turnout.append(r["turnout_by"] - r["turnout_ge"])
    # does national swing explain local change? regress actual change on national swing, all parties pooled
    xs, ys = [], []
    for r in rows:
        for p in ["CON", "LAB", "LD", "POPR", "GRN"]:
            if f"{p}_natl_swing" in r:
                xs.append(r[f"{p}_natl_swing"])
                ys.append(r[f"{p}_by"] - r[f"{p}_ge"])
    slope = st.linear_regression(xs, ys).slope if len(xs) > 3 else None
    summary = {
        "by_elections": len(rows),
        "mae_history_only": round(st.fmean(r["mae_history_only"] for r in rows), 2),
        "mae_uniform_swing": round(st.fmean(r["mae_uniform_swing"] for r in rows), 2),
        "mae_proportional_swing": round(st.fmean(r["mae_proportional_swing"] for r in rows), 2),
        "uniform_swing_beats_history_in": sum(r["mae_uniform_swing"] < r["mae_history_only"] for r in rows),
        "government_party_mean_error_vs_uniform_swing": round(st.fmean(gov_err_uns), 2),
        "government_party_mean_change_vs_ge": round(st.fmean(gov_err_hist), 2),
        "mean_turnout_change": round(st.fmean(gov_turnout) * 100, 1),
        "corr_turnout_drop_vs_government_underperformance": round(st.correlation(gov_turnout, gov_err_uns), 3)
        if len(gov_turnout) > 5 else None,
        "r2_local_change_on_national_swing": round(st.correlation(xs, ys) ** 2, 3) if len(xs) > 3 else None,
        "slope_local_change_on_national_swing": round(slope, 2) if slope is not None else None,
        "party_observations": len(xs),
    }
    return rows, summary


# ---------------------------------------------------------------- 5. by-election constituency polls

def constituency_poll_test(data: dict, by_rows: list[dict], data_dir: Path, window: int = 28) -> tuple[list[dict], dict]:
    """Constituency polls vs national-swing projection vs history, on the by-elections that had polls."""
    path = data_dir / "wiki_by_election_polls.csv"
    if not path.exists():
        return [], {}
    with path.open(encoding="utf-8") as fh:
        cpolls = [r for r in csv.DictReader(fh) if r["scenario"] == "standard" and r["poll_type"] == "standard"]
    uns = {r["election_id"]: r for r in by_rows}
    cons = {(c["election_id"], c["ons_id"]): c for c in data["constituency"]}
    elections = {e["election_id"]: e for e in data["elections"]}
    gov = lambda d: "LAB" if d >= "2024-07-05" else "CON"
    out, cmp_poll, cmp_uns, cmp_hist, gov_poll_err, popr_err = [], [], [], [], [], []
    for eid in sorted({r["election_id"] for r in cpolls}):
        e = elections[eid]
        bday = date.fromisoformat(e["date"])
        ps = [r for r in cpolls if r["election_id"] == eid
              and bday - timedelta(days=window) <= date.fromisoformat(r["fieldwork_end"]) < bday
              and date.fromisoformat(r["published_date"]) <= bday]
        latest = {}
        for r in sorted(ps, key=lambda r: r["fieldwork_end"]):
            latest[r["pollster_id"]] = r
        if not latest:
            continue
        actual = _shares(cons[(eid, e["ons_id"])])
        rec = {"election_id": eid, "constituency": e["constituency"], "date": e["date"], "polls": len(latest),
               "pollsters": ";".join(sorted(latest))}
        for p in ["CON", "LAB", "LD", "POPR", "GRN"]:
            vals = [float(r[p]) for r in latest.values() if r[p] != ""]
            if not vals:
                continue
            pavg = st.fmean(vals)
            rec[f"{p}_poll"], rec[f"{p}_actual"] = round(pavg, 1), round(actual[p], 1)
            rec[f"{p}_poll_error"] = round(pavg - actual[p], 1)
            u = uns.get(eid, {})
            if f"{p}_uns_pred" in u:
                cmp_poll.append(abs(pavg - actual[p]))
                cmp_uns.append(abs(u[f"{p}_uns_pred"] - actual[p]))
                cmp_hist.append(abs(u[f"{p}_ge"] - actual[p]))
            if p == gov(e["date"]):
                gov_poll_err.append(pavg - actual[p])
            if p == "POPR":
                popr_err.append(pavg - actual[p])
        out.append(rec)
    summary = {
        "by_elections_with_constituency_polls": len(out), "window_days": window,
        "party_comparisons": len(cmp_poll),
        "mae_constituency_polls": round(st.fmean(cmp_poll), 2) if cmp_poll else None,
        "mae_national_uniform_swing_same_cases": round(st.fmean(cmp_uns), 2) if cmp_uns else None,
        "mae_history_only_same_cases": round(st.fmean(cmp_hist), 2) if cmp_hist else None,
        "government_party_mean_poll_error": round(st.fmean(gov_poll_err), 2) if gov_poll_err else None,
        "populist_right_mean_poll_error": round(st.fmean(popr_err), 2) if popr_err else None,
        "populist_right_cases": len(popr_err),
    }
    return out, summary


# ---------------------------------------------------------------- run

def run(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    data = load(data_dir)
    decomp = ge_decomposition(data)
    out_dir = data_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    corr_all = pollster_correlation(decomp)
    corr_modern = pollster_correlation([r for r in decomp if r["election_id"] >= "GE2010"], min_elections=3)
    cons = constituency_translation(data, decomp)
    by_rows, by_summary = by_election_translation(data)
    by_summary["sensitivity_window_days"] = {
        str(w): {k: v for k, v in by_election_translation(data, w)[1].items()
                 if k in ("by_elections", "mae_history_only", "mae_uniform_swing",
                          "government_party_mean_error_vs_uniform_swing", "r2_local_change_on_national_swing")}
        for w in (21, 28)}
    cpoll_rows, cpoll_summary = constituency_poll_test(data, by_rows, data_dir)
    live = [p for p in data["polls"] if p["series"] == "times-live"]
    knowability = {
        "times_live_polls": len(live),
        "no_publication_date": sum(1 for p in live if p["_pub"] == date.max),
        "published_over_30_days_after_fieldwork": sum(
            1 for p in live if p["_pub"] != date.max and (p["_pub"] - p["_end"]).days > 30),
        "polls_with_assumed_publication_date": sum(1 for p in data["polls"] if p["published_basis"].startswith("assumed")),
        "polls_without_sample_size": sum(1 for p in data["polls"] if not p["_n"]),
        "polls_with_known_mode": sum(1 for p in data["polls"] if p["mode"] not in ("", "unknown")),
        "polls_total": len(data["polls"]),
    }
    result = {
        "ge_decomposition": decomp, "series_crosscheck": series_crosscheck(data),
        "pollster_correlation_1992_2024": corr_all, "pollster_correlation_2010_2024": corr_modern,
        "constituency_translation": cons, "by_election_summary": by_summary, "knowability": knowability,
        "by_election_constituency_polls": cpoll_summary, "wikipedia_crosscheck": wikipedia_crosscheck(data, data_dir),
    }
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    flat = [{k: v for k, v in r.items() if k != "final_errors"} for r in decomp]
    _write(out_dir / "ge_decomposition.csv", flat)
    _write(out_dir / "by_election_translation.csv", by_rows)
    if cpoll_rows:
        _write(out_dir / "by_election_constituency_polls.csv", cpoll_rows)
    _write(out_dir / "pollster_final_errors.csv",
           [{"election_id": r["election_id"], "party": r["party"], "pollster_id": pid, "error": e}
            for r in decomp for pid, e in r["final_errors"].items()])
    return result


def _write(path: Path, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    res = run(ap.parse_args().data_dir)
    print(json.dumps({k: res[k] for k in ("pollster_correlation_2010_2024", "by_election_summary")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
