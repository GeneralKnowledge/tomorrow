"""The Invisible Vote: is support for an emerging party (Restore Britain) hidden from conventional indicators?

Reuben's hypothesis, split into parts that can each be confirmed or refuted:

1. **Undercounted support (prompting).** Respondents pick Restore when it is on the first screen of
   the party list, but otherwise land in "Other" or "Don't know".
2. **Enthusiasm.** Restore supporters are more certain to vote than other parties' supporters.
3. **Hidden geography.** Support is concentrated, so the national average hides its local strength.
4. **Late conversion.** People who might vote Restore come round later.

The analyses below use only data that were public before the cutoff, from pinned sources:

* ``prompt_cross_section``  pollsters that put Restore on the first screen vs those that show it
  only after "another party", in the same weeks, equal weight per pollster (so YouGov's weekly
  volume does not dominate). Exact permutation test over pollster labels.
* ``switch_events``         each pollster's own before/after when it started reporting Restore,
  against pollsters that never did (difference in differences). Measures whether naming Restore
  *adds* to the non-mainstream total or only relabels "Other".
* ``fon_paired``            Find Out Now ran occasional polls with Restore named alongside its
  weekly tracker, which keeps Restore inside "Other". Same panel, same method, same weeks: the
  closest thing to the randomised prompt experiment available.
* ``enthusiasm``            BMG certainty-to-vote by current vote; More in Common's own turnout
  filter (raw first-screen share vs headline share).
* ``regional``              More in Common regional crosstabs.
* ``contests``              Restore's actual results against the national polls on the day, and
  constituency polls against the result where both exist.
* ``popr_backtest``         the same "is the challenger hidden?" question for UKIP, the Brexit Party
  and Reform UK, 2010-2026: by-election shares against national polls (chronological, no leakage)
  and final general-election polls against results.
* ``forecasts``             five forecast variants for upcoming contests, with distributions.

    python -m tomorrow.sentiment.invisible_vote            # analyses -> data/sentiment/invisible_vote/analysis/
    python -m tomorrow.sentiment.invisible_vote freeze     # write the forecasts to the live ledger (once)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

from . import analysis as pr3
from .fetch import DEFAULT_DATA_DIR

IV_DIR = DEFAULT_DATA_DIR / "invisible_vote"
REPO_ROOT = DEFAULT_DATA_DIR.parents[1]

CUTOFF = date(2026, 12, 13)
# The pinned tracker snapshot (times/times-poll-tracker@ff06f15) was committed 2026-12-11 12:35 UTC.
# A poll inside it was public by then at the latest, whatever its own published_date field says
# (two More in Common rows carry a future date, 2026-12-28, which is a tracker error).
SNAPSHOT_PUBLIC = date(2026, 12, 11)
SNAPSHOT_PUBLIC_DT = datetime(2026, 12, 11, 12, 35, tzinfo=timezone.utc)

# ------------------------------------------------------------------ prompt classification
# How each pollster shows Restore Britain to respondents, from two independent audits.
#   registry : The Times tracker's pollster audit (registry/pollsters.json, restore_britain_prompt)
#   pollcheck: PollCheck, "Restore or Others?" (6 Dec 2026) and its GB polls page
# "first" = on the main list; "second" = only after choosing another party; "none" = not named.
PROMPT = {
    "moreincommon": {"registry": "first", "pollcheck": "first"},
    "bmg": {"registry": "first", "pollcheck": "first"},
    "trajectory": {"registry": "first", "pollcheck": "first"},  # PollCheck: Trajectory doesn't say which screen
    "findoutnow_rb_prompted": {"registry": "first", "pollcheck": "first"},
    "yougov": {"registry": "second", "pollcheck": "second"},
    "ipsos": {"registry": "second", "pollcheck": "second"},
    "opinium": {"registry": "second", "pollcheck": "second"},  # Restore kept inside Other in its headline
    "survation": {"registry": "first", "pollcheck": "second"},  # the one disputed classification
    "findoutnow": {"registry": "none", "pollcheck": "none"},
    "freshwater": {"registry": "none", "pollcheck": "none"},
    "deltapoll": {"registry": "unknown", "pollcheck": "none"},
}
NEVER_NAMED = ("findoutnow", "freshwater", "deltapoll")


def prompt_class(series: str, scheme: str = "agreed") -> str:
    entry = PROMPT.get(series)
    if entry is None:
        return "unknown"
    if scheme == "agreed":
        return entry["registry"] if entry["registry"] == entry["pollcheck"] else "disputed"
    return entry[scheme]


# ------------------------------------------------------------------ loading

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_polls(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict]:
    """Post-2024 GB voting-intention polls with Restore Britain where the pollster reports it."""
    wide = _rows(data_dir / "raw" / "times-headlines-wide.csv")
    meta = {r["poll_id"]: r for r in _rows(data_dir / "raw" / "times-polls-meta.csv")}
    polls = []
    for r in wide:
        m = meta.get(r["poll_id"], {})
        pub = date.fromisoformat(r["published_date"]) if r["published_date"] else None
        public_by = min(pub, SNAPSHOT_PUBLIC) if pub else SNAPSHOT_PUBLIC
        method_text = " ".join((m.get("methodology_text") or "").split())
        p = {
            "poll_id": r["poll_id"], "pollster_id": r["pollster_id"],
            "series": m.get("series") or r["pollster_id"],
            "end": date.fromisoformat(r["fieldwork_end"]),
            "published": pub, "public_by": public_by,
            "commissioner_type": m.get("commissioner_type", ""), "poll_type": m.get("poll_type", ""),
            "client": r.get("client") or m.get("client") or "",
            "restore_commissioned": "Client: Restore Britain" in method_text,
            "n": _num(r["sample_size_total"]),
        }
        for k in ("CON", "LAB", "REF", "LD", "GRN", "RB", "YP", "OTH"):
            p[k] = _num(r[k])
        p["OUT"] = sum(p[k] or 0.0 for k in ("RB", "YP", "OTH"))  # everything outside the named big parties
        p["RIGHT"] = (p["REF"] or 0.0) + (p["RB"] or 0.0)
        polls.append(p)
    return polls


def usable(p: dict, cutoff: date = CUTOFF) -> bool:
    """Standard GB VI, public before the cutoff, not commissioned by a party or campaign."""
    return (p["poll_type"] == "standard_vi" and p["public_by"] <= cutoff and p["end"] < cutoff
            and p["commissioner_type"] not in ("party", "campaign") and not p["restore_commissioned"])


def _window(polls, lo: date, hi: date):
    return [p for p in polls if lo <= p["end"] <= hi]


def _pollster_means(polls, key) -> dict[str, float]:
    by = defaultdict(list)
    for p in polls:
        if p.get(key) is not None:
            by[p["series"]].append(p[key])
    return {s: st.fmean(v) for s, v in by.items()}


# ------------------------------------------------------------------ 1. prompt: cross-section

def _perm_p(first: list[float], second: list[float]) -> float | None:
    """Exact one-sided permutation p for mean(first) - mean(second) over pollster labels."""
    allv = first + second
    k = len(first)
    if k == 0 or len(second) == 0:
        return None
    obs = st.fmean(first) - st.fmean(second)
    count = total = 0
    for idx in combinations(range(len(allv)), k):
        a = [allv[i] for i in idx]
        b = [allv[i] for i in range(len(allv)) if i not in idx]
        total += 1
        count += (st.fmean(a) - st.fmean(b)) >= obs - 1e-12
    return count / total


def national_levels(polls, lo: date, hi: date, scheme: str = "agreed") -> dict:
    """Pollster-equal-weight Restore averages by prompt class for fieldwork ending in [lo, hi]."""
    win = [p for p in _window(polls, lo, hi) if usable(p, hi + timedelta(days=1)) and p["RB"] is not None]
    rb = _pollster_means(win, "RB")
    cls = {s: prompt_class(s, scheme) for s in rb}
    first = [v for s, v in rb.items() if cls[s] == "first"]
    second = [v for s, v in rb.items() if cls[s] == "second"]
    return {
        "window": f"{lo}..{hi}", "scheme": scheme,
        "pollsters": {s: round(v, 2) for s, v in sorted(rb.items())},
        "classes": cls,
        "all_reporting": round(st.fmean(rb.values()), 2) if rb else None,
        "first_screen": round(st.fmean(first), 2) if first else None,
        "second_screen": round(st.fmean(second), 2) if second else None,
    }


def prompt_cross_section(polls, lo=date(2026, 9, 1), hi=date(2026, 12, 12)) -> dict:
    win = [p for p in _window(polls, lo, hi) if usable(p)]
    out = {"window": f"{lo}..{hi}", "schemes": {}}
    rows = []
    means = {k: _pollster_means(win, k) for k in ("RB", "OUT", "REF", "RIGHT", "CON", "LAB")}
    npolls = defaultdict(int)
    for p in win:
        npolls[p["series"]] += 1
    for s in sorted(means["OUT"]):
        rows.append({"series": s, "polls": npolls[s],
                     "class_registry": prompt_class(s, "registry"), "class_pollcheck": prompt_class(s, "pollcheck"),
                     **{k.lower(): (round(means[k][s], 2) if s in means[k] else "") for k in means}})
    for scheme in ("agreed", "registry", "pollcheck"):
        res = {}
        for key in ("RB", "OUT", "REF", "RIGHT"):
            f = [means[key][s] for s in means[key] if prompt_class(s, scheme) == "first"]
            g = [means[key][s] for s in means[key] if prompt_class(s, scheme) == "second"]
            if key == "RB":  # the never-named group has no RB figure by construction
                n = []
            else:
                n = [means[key][s] for s in means[key] if prompt_class(s, scheme) == "none"]
            res[key] = {
                "first_screen": round(st.fmean(f), 2) if f else None, "n_first": len(f),
                "second_screen": round(st.fmean(g), 2) if g else None, "n_second": len(g),
                "not_named": round(st.fmean(n), 2) if n else None, "n_not_named": len(n),
                "gap_first_minus_second": round(st.fmean(f) - st.fmean(g), 2) if f and g else None,
                "ratio_first_to_second": round(st.fmean(f) / st.fmean(g), 2) if f and g and st.fmean(g) else None,
                "perm_p_one_sided": _perm_p(f, g),
            }
        out["schemes"][scheme] = res
    out["pollsters"] = rows
    return out


# ------------------------------------------------------------------ 2. prompt: switch events

def switch_events(polls, span: int = 63) -> list[dict]:
    """Within-pollster change when Restore was first reported, minus the same-window change among
    pollsters that never reported it (difference in differences)."""
    use = [p for p in polls if usable(p)]
    by = defaultdict(list)
    for p in use:
        by[p["series"]].append(p)
    out = []
    for s, ps in sorted(by.items()):
        if s in NEVER_NAMED or s == "findoutnow_rb_prompted":
            continue
        named = sorted(p["end"] for p in ps if p["RB"] is not None)
        if not named:
            continue
        d = named[0]
        pre = [p for p in ps if d - timedelta(days=span) <= p["end"] < d and p["RB"] is None]
        post = [p for p in ps if d <= p["end"] < d + timedelta(days=span) and p["RB"] is not None]
        if len(pre) < 2 or len(post) < 2:
            continue
        rec = {"series": s, "class_agreed": prompt_class(s), "first_reported": d.isoformat(),
               "pre_polls": len(pre), "post_polls": len(post),
               "rb_post": round(st.fmean(p["RB"] for p in post), 2)}
        for key in ("OUT", "REF", "RIGHT"):
            own = st.fmean(p[key] for p in post) - st.fmean(p[key] for p in pre)
            ctrl = []
            for c in NEVER_NAMED:
                cpre = [p[key] for p in by.get(c, []) if d - timedelta(days=span) <= p["end"] < d]
                cpost = [p[key] for p in by.get(c, []) if d <= p["end"] < d + timedelta(days=span)]
                if cpre and cpost:
                    ctrl.append(st.fmean(cpost) - st.fmean(cpre))
            rec[f"{key.lower()}_pre"] = round(st.fmean(p[key] for p in pre), 2)
            rec[f"{key.lower()}_post"] = round(st.fmean(p[key] for p in post), 2)
            rec[f"{key.lower()}_change"] = round(own, 2)
            rec[f"{key.lower()}_control_change"] = round(st.fmean(ctrl), 2) if ctrl else ""
            rec[f"{key.lower()}_did"] = round(own - st.fmean(ctrl), 2) if ctrl else ""
        rec["control_pollsters"] = len(ctrl)
        out.append(rec)
    return out


# ------------------------------------------------------------------ 3. prompt: Find Out Now pairs

def fon_paired(polls, span: int = 7) -> list[dict]:
    weekly = [p for p in polls if p["series"] == "findoutnow" and p["poll_type"] == "standard_vi"]
    out = []
    for p in sorted((p for p in polls if p["series"] == "findoutnow_rb_prompted"), key=lambda p: p["end"]):
        near = [w for w in weekly if abs((w["end"] - p["end"]).days) <= span]
        if not near:
            continue
        rec = {"poll_id": p["poll_id"], "fieldwork_end": p["end"].isoformat(),
               "commissioned_by_restore": p["restore_commissioned"], "weekly_polls_compared": len(near),
               "rb_prompted": p["RB"], "yp_prompted": p["YP"], "oth_prompted": p["OTH"],
               "other_in_weekly": round(st.fmean(w["OTH"] for w in near), 2)}
        for key in ("OUT", "REF", "CON", "LAB", "RIGHT"):
            rec[f"{key.lower()}_diff"] = round(p[key] - st.fmean(w[key] for w in near), 2)
        rec["rb_minus_weekly_other"] = round(p["RB"] - rec["other_in_weekly"], 2)
        out.append(rec)
    return out


# ------------------------------------------------------------------ 4. enthusiasm

def enthusiasm(iv_dir: Path = IV_DIR) -> dict:
    res = {}
    # BMG: share "10 - Definitely vote" by current Westminster VI (polls that name Restore)
    bmg = [r for r in _rows(iv_dir / "raw" / "tpt-crosstabs-bmg-2026.csv")
           if r["table_base"] == "turnout" and r["break_var"].startswith("Voting Intention (Westminster")
           and r["option_label"].startswith("10")]
    per_poll, pooled = [], defaultdict(lambda: [0.0, 0.0])
    polls_with_rb = sorted({r["poll_id"] for r in bmg if "Restore" in r["break_label"]})
    for r in bmg:
        if r["poll_id"] not in polls_with_rb:
            continue
        lab = " ".join(r["break_label"].split())
        if lab in ("Will not vote", "Prefer not to say", "Another party") or not r["n_unweighted_col"]:
            continue
        n, pct = float(r["n_unweighted_col"]), float(r["pct"])
        group = "Restore Britain" if "Restore" in lab else ("Reform UK" if "Reform" in lab else "other parties")
        pooled[group][0] += pct * n
        pooled[group][1] += n
        if group == "Restore Britain":
            per_poll.append({"poll_id": r["poll_id"], "certain_pct": round(pct, 1), "n": int(n)})
    bm = {g: {"certain_to_vote_pct": round(v[0] / v[1], 1), "n_unweighted": int(v[1])} for g, v in pooled.items()}
    res["bmg_certain_to_vote"] = {"polls": polls_with_rb, "pooled": bm, "restore_by_poll": per_poll,
                                  "ratio_restore_to_other_parties": round(
                                      bm["Restore Britain"]["certain_to_vote_pct"] / bm["other parties"]["certain_to_vote_pct"], 3),
                                  "ratio_restore_to_reform": round(
                                      bm["Restore Britain"]["certain_to_vote_pct"] / bm["Reform UK"]["certain_to_vote_pct"], 3)}
    # More in Common: how the pollster's own turnout filter and don't-know treatment move each party
    mic = [r for r in _rows(iv_dir / "raw" / "tpt-crosstabs-moreincommon-2026.csv")
           if r["break_std"] == "total" and r["table_base"] in ("vi_first", "vi_headline_derived") and r["party_code"]]
    tab = defaultdict(lambda: defaultdict(dict))
    for r in mic:
        tab[r["poll_id"]][r["table_base"]][r["party_code"]] = float(r["pct"])
    rel_rb, rel_ref, rows = [], [], []
    for pid, t in sorted(tab.items()):
        f, h = t.get("vi_first", {}), t.get("vi_headline_derived", {})
        if "RB" not in f or "RB" not in h:
            continue
        parties = [k for k in f if k in h and k not in ("DK", "OTH", "WNV", "REFUSED") and f[k] > 0.5]
        avg = sum(h[k] for k in parties) / sum(f[k] for k in parties)  # common rescaling
        rrb, rref = (h["RB"] / f["RB"]) / avg, (h["REF"] / f["REF"]) / avg
        rel_rb.append(rrb)
        rel_ref.append(rref)
        rows.append({"poll_id": pid, "rb_first_screen_raw": round(f["RB"], 2), "rb_headline": round(h["RB"], 2),
                     "restore_relative_factor": round(rrb, 3), "reform_relative_factor": round(rref, 3)})
    res["moreincommon_turnout_filter"] = {
        "polls": len(rows), "by_poll": rows,
        "restore_relative_factor_mean": round(st.fmean(rel_rb), 3) if rel_rb else None,
        "reform_relative_factor_mean": round(st.fmean(rel_ref), 3) if rel_ref else None,
        "note": "headline share / raw first-question share, divided by the same ratio for all named parties: "
                ">1 means the pollster's turnout filter and don't-know handling favour the party",
    }
    res["yougov_commitment"] = {
        "very_favourable_to_leader_pct": 88, "no_reservations_pct": 61, "reform_no_reservations_pct": 43,
        "established_parties_no_reservations_pct": "21-28",
        "source": "https://yougov.com/en-gb/articles/55157-big-yougov-voter-study-2026-what-do-restore-britain-supporters-see-in-the-party",
        "published": "2026-07-13",
    }
    factors = [res["bmg_certain_to_vote"]["ratio_restore_to_other_parties"]]
    if rel_rb:
        factors.append(res["moreincommon_turnout_filter"]["restore_relative_factor_mean"])
    res["turnout_factor"] = round(math.exp(st.fmean(math.log(x) for x in factors)), 3)
    return res


# ------------------------------------------------------------------ 5. regional

def regional(iv_dir: Path = IV_DIR) -> dict:
    """BMG headline Restore share by region/nation, pooled over its polls that name Restore (unweighted n).

    Also asks whether the regional spread is larger than sampling noise alone would produce
    (observed variance of regional shares / expected binomial variance; about 1 means no real spread)."""
    rows = [r for r in _rows(iv_dir / "raw" / "tpt-crosstabs-bmg-2026.csv")
            if r["table_base"] == "vi_headline_derived" and r["party_code"] in ("RB", "REF")
            and r["break_var"] in ("Region", "Country") and r["n_unweighted_col"]]
    acc = defaultdict(lambda: [0.0, 0.0])
    seen = set()
    for r in rows:
        lab = " ".join(r["break_label"].split())
        key = (r["poll_id"], lab, r["party_code"])
        if key in seen or lab in ("England", "England + Wales"):
            continue
        seen.add(key)
        n = float(r["n_unweighted_col"])
        acc[(lab, r["party_code"])][0] += float(r["pct"]) * n
        acc[(lab, r["party_code"])][1] += n
    regions = sorted({k[0] for k in acc})
    out, shares, ns = [], [], []
    for reg in regions:
        rb, ref = acc[(reg, "RB")], acc.get((reg, "REF"))
        s_rb = rb[0] / rb[1]
        s_ref = ref[0] / ref[1] if ref else None
        out.append({"region": reg, "restore": round(s_rb, 2), "reform": round(s_ref, 2) if s_ref else "",
                    "restore_share_of_right": round(s_rb / (s_rb + s_ref), 3) if s_ref else "",
                    "unweighted_n_pooled": int(rb[1]),
                    "se_approx": round(100 * math.sqrt((s_rb / 100) * (1 - s_rb / 100) / rb[1]), 2)})
        shares.append(s_rb)
        ns.append(rb[1])
    mean = sum(s * n for s, n in zip(shares, ns)) / sum(ns)
    obs = sum(n * (s - mean) ** 2 for s, n in zip(shares, ns)) / sum(ns)
    exp = sum(n * 1e4 * (mean / 100) * (1 - mean / 100) / n for n in ns) / sum(ns)
    # chi-square for heterogeneity across regions
    chi2 = sum(n * ((s - mean) / 100) ** 2 / ((mean / 100) * (1 - mean / 100)) for s, n in zip(shares, ns))
    return {"source": "BMG headline VI, polls 2026-08-26..2026-11-26", "regions": out,
            "pooled_mean": round(mean, 2), "chi2_heterogeneity": round(chi2, 1), "df": len(shares) - 1,
            "note": "Each poll has 55-200 respondents per region; differences under about 3 points are noise. "
                    "BMG's design effect is ignored, so the chi-square overstates the evidence for real spread."}


# ------------------------------------------------------------------ 6. Restore's actual results

def contests(polls, iv_dir: Path = IV_DIR) -> dict:
    rows = _rows(iv_dir / "restore_contests.csv")
    local = _rows(iv_dir / "restore_local_polls.csv")
    out = []
    for r in rows:
        d = date.fromisoformat(r["date"])
        lv = national_levels(polls, d - timedelta(days=21), d)
        share = float(r["rb_share"])
        rec = {"contest_id": r["contest_id"], "level": r["level"], "date": r["date"], "area": r["area"],
               "ward": r["ward"], "nation": r["nation"], "rb_share": share,
               "natl_all_reporting": lv["all_reporting"], "natl_first_screen": lv["first_screen"],
               "natl_second_screen": lv["second_screen"],
               "ratio_to_first_screen": round(share / lv["first_screen"], 2) if lv["first_screen"] else "",
               "ratio_to_second_screen": round(share / lv["second_screen"], 2) if lv["second_screen"] else "",
               "source_tier": r["source_tier"]}
        lp = [x for x in local if x["contest_id"] == r["contest_id"]]
        if lp:
            rec["local_polls"] = len(lp)
            rec["local_poll_rb_mean"] = round(st.fmean(float(x["rb"]) for x in lp), 2)
            rec["local_poll_rb_error"] = round(rec["local_poll_rb_mean"] - share, 2)
            rec["local_poll_reform_mean"] = round(st.fmean(float(x["reform"]) for x in lp), 2)
            rec["local_poll_reform_error"] = round(rec["local_poll_reform_mean"] - float(r["reform_share"]), 2)
        out.append(rec)
    council = [c for c in out if c["level"] == "council_by_election"]

    def summ(cs):
        if not cs:
            return None
        return {"contests": len(cs), "mean_rb_share": round(st.fmean(c["rb_share"] for c in cs), 2),
                "median_rb_share": round(st.median(c["rb_share"] for c in cs), 2),
                "mean_natl_first_screen": round(st.fmean(c["natl_first_screen"] for c in cs if c["natl_first_screen"]), 2),
                "mean_natl_second_screen": round(st.fmean(c["natl_second_screen"] for c in cs if c["natl_second_screen"]), 2),
                "sd_log_share": round(st.stdev(math.log(c["rb_share"]) for c in cs), 3) if len(cs) > 2 else None,
                "mean_log": st.fmean(math.log(c["rb_share"]) for c in cs)}
    summary = {
        "council_26aug_10nov": summ([c for c in council if "2026-08-26" <= c["date"] <= "2026-11-10"]),
        "council_26aug_10nov_pollcheck_aggregate": {"contests": 13, "of_contests_held": 52, "mean_rb_share": 7.0},
        "council_11nov_12dec": summ([c for c in council if "2026-11-11" <= c["date"] <= "2026-12-12"]),
        "council_last_12_weeks": summ([c for c in council if c["date"] >= (CUTOFF - timedelta(weeks=12)).isoformat()]),
        "westminster_and_mayoral": [c for c in out if c["level"] != "council_by_election"],
        "note": "Council rows (v1.1) are every single-seat GB council by-election with a Restore candidate in "
                "Democracy Club's export, with all candidates' votes, plus two Scottish STV contests from PollCheck "
                "that Democracy Club has no votes for. v1.0 used rows read from PollCheck's weekly pages through a "
                "summariser, which dropped many low Restore results and overstated the recent mean (8.8 vs 7.0).",
    }
    return {"contests": out, "summary": summary}


# ------------------------------------------------------------------ 7. backtest on earlier challengers

def _popr_name(d: date) -> str:
    return "Reform UK" if d >= date(2021, 1, 6) else ("Brexit Party" if d >= date(2019, 2, 1) else "UKIP")


def popr_backtest(data_dir: Path = DEFAULT_DATA_DIR, window: int = 14) -> dict:
    """UKIP / Brexit Party / Reform UK: national polls against by-elections and general elections."""
    data = pr3.load(data_dir)
    cons = defaultdict(dict)
    for c in data["constituency"]:
        cons[c["election_id"]][c["ons_id"]] = c
    parl_ge = {55: "GE2010", 56: "GE2015", 57: "GE2017", 58: "GE2019", 59: "GE2024"}
    rows = []
    for e in sorted(data["elections"], key=lambda e: e["date"]):
        if e["kind"] != "by-election":
            continue
        by = cons[e["election_id"]].get(e["ons_id"])
        if not by or by["country"] == "Northern Ireland" or not by["valid_votes"]:
            continue
        share = 100 * by["POPR"] / by["valid_votes"]
        if share <= 0:
            continue  # did not stand
        bday = date.fromisoformat(e["date"])
        polls = pr3.last_per_pollster(pr3.knowable(data["polls"], set(pr3.BY_ELECTION_SERIES[int(e["parliament"])]),
                                                   bday, window))
        vals = [p["POPR"] for p in polls if p.get("POPR") is not None]
        if len(vals) < 2:
            continue
        natl = st.fmean(vals)
        base = cons[parl_ge[int(e["parliament"])]].get(e["ons_id"])
        ge_share = 100 * base["POPR"] / base["valid_votes"] if base and base["valid_votes"] else None
        nat_ge = data["national"][parl_ge[int(e["parliament"])]].get("POPR")
        rows.append({"election_id": e["election_id"], "date": e["date"], "constituency": e["constituency"],
                     "party": _popr_name(bday), "by_share": round(share, 2), "natl_poll": round(natl, 2),
                     "log_ratio": math.log(share / natl),
                     "uniform_swing_pred": round(max(0.5, ge_share + natl - nat_ge), 2)
                     if ge_share and nat_ge is not None else None})
    # chronological predictions: geographic = national x median ratio of strictly earlier by-elections
    for i, r in enumerate(rows):
        prior = [x["log_ratio"] for x in rows[:i]]
        r["conventional_pred"] = r["natl_poll"]
        r["geographic_pred"] = round(r["natl_poll"] * math.exp(st.median(prior)), 2) if len(prior) >= 3 else None
        if r["geographic_pred"] is not None and len(prior) >= 3:
            sd_g = st.stdev(prior) if len(prior) > 2 else 1.0
            # combined: precision-weighted in logs; the conventional forecast's error variance is the
            # earlier mean squared log ratio (its bias plus spread), the geographic one's is the spread
            mse_c = st.fmean(x * x for x in prior)
            wc, wg = 1 / mse_c, 1 / (sd_g ** 2)
            r["combined_pred"] = round(math.exp((wc * math.log(r["natl_poll"]) + wg * math.log(r["geographic_pred"]))
                                                / (wc + wg)), 2)
        else:
            r["combined_pred"] = None
        r["log_ratio"] = round(r["log_ratio"], 3)
    scored = [r for r in rows if r["geographic_pred"] is not None]

    def score(key, rs):
        e = [r[key] - r["by_share"] for r in rs if r[key] is not None]
        return {"n": len(e), "mae": round(st.fmean(abs(x) for x in e), 2), "mean_error": round(st.fmean(e), 2)} if e else None

    by_party = {}
    for party in ("UKIP", "Brexit Party", "Reform UK"):
        rs = [r for r in rows if r["party"] == party]
        if not rs:
            continue
        lr = [r["log_ratio"] for r in rs]
        by_party[party] = {"by_elections_stood": len(rs), "median_ratio_by_to_national": round(math.exp(st.median(lr)), 2),
                           "sd_log_ratio": round(st.stdev(lr), 3) if len(lr) > 2 else None,
                           "share_above_national_poll": sum(x > 0 for x in lr)}
    summary = {
        "by_elections": len(rows), "scored_chronologically": len(scored),
        "scores": {k: score(k, scored) for k in ("conventional_pred", "uniform_swing_pred", "geographic_pred", "combined_pred")},
        "by_party": by_party,
        "sd_log_ratio_all": round(st.stdev(r["log_ratio"] for r in rows), 3),
        "median_ratio_all": round(math.exp(st.median(r["log_ratio"] for r in rows)), 2),
        "sd_log_ratio_halfyear_means": _halfyear_sd(rows),
    }
    # general elections: did polls understate the challenger?
    decomp = {(r["election_id"], r["party"]): r for r in _rows(data_dir / "analysis" / "ge_decomposition.csv")}
    ge_rows = []
    for ge, gday in (("GE2015", "2015-05-07"), ("GE2017", "2017-06-08"), ("GE2019", "2019-12-12"), ("GE2024", "2024-07-04")):
        d = decomp.get((ge, "POPR"))
        if not d:
            continue
        seats = [c for c in data["constituency"] if c["election_id"] == ge and c["country"] != "Northern Ireland"]
        stood = [c for c in seats if c["POPR"] > 0]
        where = 100 * sum(c["POPR"] for c in stood) / sum(c["valid_votes"] for c in stood) if stood else None
        g0 = date.fromisoformat(gday)
        prior = [r for r in rows if g0 - timedelta(days=730) <= date.fromisoformat(r["date"]) < g0]
        ge_rows.append({"election": ge, "party": _popr_name(g0 - timedelta(days=1)),
                        "final_poll_avg": float(d["poll_avg"]), "result_gb": float(d["result"]),
                        "poll_error": float(d["total_error"]), "seats_stood": len(stood), "gb_seats": len(seats),
                        "share_where_stood": round(where, 2) if where else None,
                        "by_elections_prior_24m": len(prior),
                        "mean_by_share_prior_24m": round(st.fmean(r["by_share"] for r in prior), 2) if prior else None,
                        "median_by_ratio_prior_24m": round(math.exp(st.median(r["log_ratio"] for r in prior)), 2) if prior else None})
    summary["general_elections"] = ge_rows
    return {"rows": rows, "summary": summary}


def _halfyear_sd(rows) -> float:
    """How much the challenger's *average* by-election ratio to its national polls moves between
    half-years (half-years with at least two by-elections). This is the uncertainty in translating a
    national poll share into an average over many local contests, as opposed to one seat."""
    by = defaultdict(list)
    for r in rows:
        by[(r["date"][:4], int(r["date"][5:7]) > 6)].append(r["log_ratio"])
    means = [st.fmean(v) for v in by.values() if len(v) >= 2]
    return round(st.stdev(means), 3)


# ------------------------------------------------------------------ 8. forecasts

def _lognorm_cdf(x: float, mu: float, sd: float) -> float:
    if x <= 0:
        return 0.0
    return 0.5 * (1 + math.erf((math.log(x) - mu) / (sd * math.sqrt(2))))


def _norm_cdf(x: float, mu: float, sd: float) -> float:
    return 0.5 * (1 + math.erf((x - mu) / (sd * math.sqrt(2))))


def buckets(edges: list[float], labels: list[str], cdf) -> dict[str, float]:
    cuts = [0.0] + [cdf(e) for e in edges] + [1.0]
    probs = {lab: max(cuts[i + 1] - cuts[i], 0.0) for i, lab in enumerate(labels)}
    # keep every outcome possible and the total exactly 1
    probs = {k: max(v, 0.002) for k, v in probs.items()}
    tot = sum(probs.values())
    probs = {k: round(v / tot, 4) for k, v in probs.items()}
    drift = round(1 - sum(probs.values()), 4)
    probs[max(probs, key=probs.get)] = round(probs[max(probs, key=probs.get)] + drift, 4)
    return probs


def national_drift_sd(data_dir: Path = DEFAULT_DATA_DIR, months: int = 3) -> float:
    """SD of the log change in the challenger's national poll average over `months` (2012-2026)."""
    data = pr3.load(data_dir)
    monthly = defaultdict(list)
    for p in data["polls"]:
        if p["poll_type"] == "standard" and p.get("POPR") and p["_end"] >= date(2012, 1, 1):
            monthly[(p["_end"].year, p["_end"].month)].append(p["POPR"])
    keys = sorted(k for k, v in monthly.items() if len(v) >= 4)
    avg = {k: st.fmean(monthly[k]) for k in keys}
    ch = []
    for (y, m) in keys:
        y2, m2 = (y + (m + months - 1) // 12, (m + months - 1) % 12 + 1)
        if (y2, m2) in avg and avg[(y, m)] >= 2 and avg[(y2, m2)] >= 2:
            ch.append(math.log(avg[(y2, m2)] / avg[(y, m)]))
    return st.stdev(ch)


QUESTIONS = {
    "iv-rb-council-byelections-2027q1": {
        "title": "Restore Britain's mean vote share in council by-elections it contests, January to March 2027",
        "criteria": (
            "Take every principal-authority council by-election in Great Britain held from 1 January 2027 to 31 March "
            "2027 inclusive in which a Restore Britain candidate stood (candidates of its local affiliates, such as "
            "Great Yarmouth First, do not count). For each, take Restore Britain's share of valid votes (first "
            "preferences in Scottish STV contests). The answer is the unweighted mean of those shares, in percent, "
            "from PollCheck's council by-election pages (pollcheck.co.uk/by-elections/council/), checked against the "
            "council's declaration where PollCheck is missing or disputed. A share exactly on a bucket edge goes in "
            "the higher bucket. Annulled if Restore stood in fewer than 5 such contests."),
        "outcomes": ["<4", "4-6", "6-8", "8-10", "10-13", ">=13"], "edges": [4, 6, 8, 10, 13],
        "resolves_at": datetime(2027, 4, 10, 12, tzinfo=timezone.utc),
        "tags": ["invisible-vote", "restore-britain", "council-by-elections", "case-study"],
    },
    "iv-rb-next-westminster-byelection": {
        "title": "Restore Britain's vote share at the next UK Parliament by-election it contests",
        "criteria": (
            "The first UK House of Commons by-election held between 14 December 2026 and 31 December 2027 inclusive "
            "with a Restore Britain candidate. The answer is Restore Britain's share of valid votes, in percent, as "
            "published by the UK Parliament election results service (electionresults.parliament.uk) or, until it "
            "is published there, the returning officer's declaration. A share exactly on a bucket edge goes in the "
            "higher bucket. Annulled if no such by-election is held in that period."),
        "outcomes": ["<3", "3-6", "6-10", "10-15", ">=15"], "edges": [3, 6, 10, 15],
        "resolves_at": datetime(2027, 12, 31, 23, tzinfo=timezone.utc),
        "tags": ["invisible-vote", "restore-britain", "westminster-by-election", "case-study"],
    },
    "iv-rb-first-screen-avg-2027-03": {
        "title": "Restore Britain's average in first-screen polls, March 2027 (late-conversion check)",
        "criteria": (
            "The mean, with equal weight per pollster, of each pollster's average Restore Britain share in "
            "standard GB Westminster voting-intention polls with fieldwork ending 1-31 March 2027, over the "
            "pollsters that show Restore Britain on the first screen of their party list (on 13 Dec 2026: More in "
            "Common, BMG, Trajectory). Party- or campaign-commissioned polls are excluded. Shares from the pollsters' "
            "published tables (as collected by The Times poll tracker, github.com/times/times-poll-tracker). A value "
            "exactly on a bucket edge goes in the higher bucket. Annulled if fewer than two of those pollsters "
            "publish such a poll in March 2027."),
        "outcomes": ["<4", "4-5", "5-6", "6-7", ">=7"], "edges": [4, 5, 6, 7],
        "resolves_at": datetime(2027, 4, 15, 12, tzinfo=timezone.utc),
        "tags": ["invisible-vote", "restore-britain", "polling", "late-conversion"],
    },
    "iv-rb-prompt-gap-2027-03": {
        "title": "Is the first-screen vs second-screen gap for Restore Britain still at least 1.5 points in March 2027?",
        "criteria": (
            "Compute, for standard GB Westminster voting-intention polls with fieldwork ending 1-31 March 2027 and "
            "equal weight per pollster, the mean Restore Britain share among pollsters that show it on the first "
            "screen of the party list minus the mean among pollsters that show it only after 'another party' "
            "(on 13 Dec 2026: YouGov, Ipsos; Survation counts only if both The Times tracker and PollCheck then agree "
            "on its classification). 'yes' if the difference is 1.5 points or more. Annulled if either group has no "
            "such poll."),
        "outcomes": ["yes", "no"], "edges": None,
        "resolves_at": datetime(2027, 4, 15, 12, tzinfo=timezone.utc),
        "tags": ["invisible-vote", "restore-britain", "polling", "measurement"],
    },
}


def forecasts(polls, ent: dict, cont: dict, back: dict, drift3: float) -> dict:
    """The five variants for the two behaviour questions, plus the two polling checks."""
    hi = CUTOFF - timedelta(days=1)
    now = national_levels(polls, hi - timedelta(days=55), hi)  # 8 weeks: every monthly pollster appears
    n_conv, n_first, n_second = now["all_reporting"], now["first_screen"], now["second_screen"]
    E = ent["turnout_factor"]
    sd_single = back["summary"]["sd_log_ratio_all"]  # seat-to-seat spread of a challenger vs national polls
    drift_q1 = drift3                                   # ~3 months to the end of Q1 2027
    drift_q2 = drift3 * math.sqrt(2)                    # ~6 months: a guess at when the next by-election falls

    # ---- Q1: council by-elections, mean where stood
    recent = cont["summary"]["council_last_12_weeks"]
    k_next = 15  # contests expected in a quarter at the recent stand rate (about 19 of 23 since mid-November)
    sd_sel = back["summary"]["sd_log_ratio_halfyear_means"]  # national share -> average over many chosen contests
    sd_poll = math.sqrt(sd_sel ** 2 + drift_q1 ** 2)
    sd_geo_own = math.sqrt(recent["sd_log_share"] ** 2 / recent["contests"] + recent["sd_log_share"] ** 2 / k_next)
    sd_geo = math.sqrt(sd_geo_own ** 2 + drift_q1 ** 2)
    q1 = {
        "conventional": (n_conv, sd_poll, "baseline",
                         f"Restore gets its national poll share where it stands: equal-pollster mean of every poll that "
                         f"reports Restore, last 8 weeks = {n_conv}%."),
        "prompt_adjusted": (n_first, sd_poll, "evidence_informed",
                            f"Only pollsters that put Restore on the first screen, as a ballot paper does: {n_first}% "
                            f"(second-screen pollsters {n_second}%)."),
        "enthusiasm_adjusted": (n_first * E, sd_poll, "evidence_informed",
                                f"First-screen level x turnout factor {E} (BMG certainty to vote; More in Common's own "
                                f"turnout filter). Below 1 means Restore supporters are no more likely to vote."),
        "geographic": (recent["mean_rb_share"], sd_geo, "evidence_informed",
                       f"Restore's own council by-election record: mean share in the {recent['contests']} contests it "
                       f"stood in over the last 12 weeks = {recent['mean_rb_share']}% (median {recent['median_rb_share']}%)."),
    }
    q1["combined"] = _combine(q1["enthusiasm_adjusted"], q1["geographic"], sd_sel, sd_geo_own, drift_q1,
                              "Precision-weighted mix of the poll family (counted once: its three variants reuse the "
                              "same polls) and Restore's own council results. Future national movement is common to "
                              "both, so it is added once after weighting rather than averaged away.")

    # ---- Q2: next Westminster by-election
    big = [c for c in cont["summary"]["westminster_and_mayoral"]]
    logs = [math.log(c["rb_share"]) for c in big]
    sd_p2 = math.sqrt(sd_single ** 2 + drift_q2 ** 2)
    sd_geo2_own = math.sqrt(sd_single ** 2 + st.pvariance(logs) / len(logs))
    sd_geo2 = math.sqrt(sd_geo2_own ** 2 + drift_q2 ** 2)
    q2 = {
        "conventional": (n_conv, sd_p2, "baseline", f"National poll share, all pollsters that report Restore, last 8 weeks: {n_conv}%."),
        "prompt_adjusted": (n_first, sd_p2, "evidence_informed", f"First-screen pollsters only: {n_first}%."),
        "enthusiasm_adjusted": (n_first * E, sd_p2, "evidence_informed", f"First-screen level x turnout factor {E}."),
        "geographic": (math.exp(st.fmean(logs)), sd_geo2, "evidence_informed",
                       "Geometric mean of Restore's results in large single-seat contests so far: "
                       + ", ".join(f"{c['area']} {c['rb_share']}%" for c in big) + "."),
    }
    q2["combined"] = _combine(q2["enthusiasm_adjusted"], q2["geographic"], sd_single, sd_geo2_own, drift_q2,
                              "Precision-weighted mix of the poll family (counted once) and Restore's own large-contest "
                              "results; the seat-to-seat spread and future national movement are added once.")

    out = {"inputs": {"national_now": now, "turnout_factor": E, "sd_log_seat_spread": sd_single,
                      "sd_log_halfyear_translation": sd_sel,
                      "sd_log_drift_3m": round(drift3, 3), "council_recent": recent}, "questions": {}}
    for qid, variants in (("iv-rb-council-byelections-2027q1", q1), ("iv-rb-next-westminster-byelection", q2)):
        spec = QUESTIONS[qid]
        out["questions"][qid] = {}
        for name, (centre, sd, method, why) in variants.items():
            mu = math.log(centre)
            probs = buckets(spec["edges"], spec["outcomes"], lambda x, mu=mu, sd=sd: _lognorm_cdf(x, mu, sd))
            lo80, hi80 = math.exp(mu - 1.2816 * sd), math.exp(mu + 1.2816 * sd)
            out["questions"][qid][name] = {"median": round(centre, 2), "sd_log": round(sd, 3),
                                           "interval_80": [round(lo80, 1), round(hi80, 1)], "method": method,
                                           "probabilities": probs, "rationale": why}

    # ---- Q3: late conversion, first-screen average in March 2027
    first_series = [s for s, c in now["classes"].items() if c == "first"]
    trend_pts = []
    for p in polls:
        if usable(p) and p["series"] in first_series and p["RB"] is not None and p["end"] >= date(2026, 9, 1):
            trend_pts.append(((p["end"] - CUTOFF).days, p["RB"]))
    slope = st.linear_regression([x for x, _ in trend_pts], [y for _, y in trend_pts]).slope if len(trend_pts) > 3 else 0.0
    horizon = (date(2027, 3, 16) - CUTOFF).days
    sd3 = n_first * drift3  # in points
    q3spec = QUESTIONS["iv-rb-first-screen-avg-2027-03"]
    out["questions"]["iv-rb-first-screen-avg-2027-03"] = {
        "persistence": {"median": n_first, "sd": round(sd3, 2), "method": "baseline",
                        "probabilities": buckets(q3spec["edges"], q3spec["outcomes"],
                                                 lambda x: _norm_cdf(x, n_first, sd3)),
                        "rationale": f"No change from today's first-screen average ({n_first}%); spread from the 3-month "
                                     f"drift of earlier challengers' poll averages."},
        "late_conversion_trend": {"median": round(n_first + slope * horizon, 2), "sd": round(sd3, 2),
                                  "method": "evidence_informed",
                                  "probabilities": buckets(q3spec["edges"], q3spec["outcomes"],
                                                           lambda x: _norm_cdf(x, n_first + slope * horizon, sd3)),
                                  "rationale": f"Extends the Sep-Dec 2026 trend in first-screen polls "
                                               f"({slope * 30:+.2f} points a month) to mid-March. Late conversion "
                                               f"predicts a rise; this model says how much the recent trend implies."},
    }
    # ---- Q4: does the prompt gap persist?
    gaps = []
    for m0 in (date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 1)):
        m1 = (m0.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        lv = national_levels(polls, m0, m1)
        if lv["first_screen"] and lv["second_screen"]:
            gaps.append(lv["first_screen"] - lv["second_screen"])
    g_now = n_first - n_second
    g_sd = max(st.stdev(gaps) if len(gaps) > 2 else 0.5, 0.5)
    p_yes = 1 - _norm_cdf(1.5, g_now, g_sd)
    p_yes = min(max(p_yes, 0.02), 0.98)
    out["questions"]["iv-rb-prompt-gap-2027-03"] = {
        "persistence": {"median_gap": round(g_now, 2), "sd": round(g_sd, 2), "monthly_gaps_sep_nov": [round(g, 2) for g in gaps],
                        "method": "baseline", "probabilities": {"yes": round(p_yes, 4), "no": round(1 - p_yes, 4)},
                        "rationale": f"Today's gap ({g_now:.2f} points) persists, with the month-to-month spread of "
                                     f"the gap since September."}}
    return out


def _combine(poll_v, geo_v, sd_poll_own, sd_geo_own, drift, why):
    """Inverse-variance mix in logs, with the shared drift term added once afterwards."""
    mp, mg = math.log(poll_v[0]), math.log(geo_v[0])
    wp, wg = 1 / sd_poll_own ** 2, 1 / sd_geo_own ** 2
    mu = (wp * mp + wg * mg) / (wp + wg)
    sd = math.sqrt(1 / (wp + wg) + drift ** 2)
    return (math.exp(mu), sd, "evidence_informed",
            f"{why} Weights: polls {wp / (wp + wg):.2f}, local results {wg / (wp + wg):.2f}.")


# ------------------------------------------------------------------ run

def _write(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(data_dir: Path = DEFAULT_DATA_DIR, iv_dir: Path = IV_DIR) -> dict:
    polls = load_polls(data_dir)
    cross = prompt_cross_section(polls)
    sw = switch_events(polls)
    fon = fon_paired(polls)
    ent = enthusiasm(iv_dir)
    reg = regional(iv_dir)
    cont = contests(polls, iv_dir)
    back = popr_backtest(data_dir)
    drift3 = national_drift_sd(data_dir)
    fc = forecasts(polls, ent, cont, back, drift3)
    out_dir = iv_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    _write(out_dir / "prompt_pollsters.csv", cross["pollsters"])
    _write(out_dir / "prompt_switch_events.csv", sw)
    _write(out_dir / "prompt_fon_pairs.csv", fon)
    _write(out_dir / "regional.csv", reg["regions"])
    _write(out_dir / "restore_contests_vs_polls.csv", cont["contests"])
    _write(out_dir / "popr_by_election_backtest.csv", back["rows"])
    result = {"cutoff": CUTOFF.isoformat(), "prompt_cross_section": {k: v for k, v in cross.items() if k != "pollsters"},
              "switch_events": sw, "fon_pairs": fon, "enthusiasm": ent, "regional": reg,
              "contests_summary": cont["summary"], "popr_backtest": back["summary"], "forecasts": fc}
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    return result


# ------------------------------------------------------------------ freeze into the live ledger

MODEL_VERSION = "1.1"
REVISION_NOTE = ("input correction: v1.0 read Restore's council by-election results from PollCheck through a "
                 "summariser that dropped many low results; v1.1 uses Democracy Club's complete export")


def freeze(result: dict, ledger_path: Path, export_path: Path, model_version: str = MODEL_VERSION,
           revision_note: str = REVISION_NOTE) -> list[dict]:
    """Register the questions and issue every variant's forecast, once, in a live ledger."""
    from ..ledger import Ledger
    from ..models import Evidence

    retrieved = datetime(2026, 12, 13, 19, 45, tzinfo=timezone.utc)  # web sources read in this session, before 19:46 UTC
    ev_polls = Evidence(source="The Times poll tracker (pollsters' published tables), commit ff06f15",
                        summary="GB voting-intention polls with Restore Britain where reported, prompt metadata, "
                                "BMG and More in Common crosstabs",
                        published_at=SNAPSHOT_PUBLIC_DT, retrieved_at=datetime(2026, 12, 13, 19, 38, tzinfo=timezone.utc),
                        url="https://github.com/times/times-poll-tracker/tree/ff06f156fbdaf956afc94fe4fe24a37e6da5aa29")
    ev_council = Evidence(source="PollCheck council by-election pages",
                          summary="Restore Britain shares in council by-elections, Aug-Dec 2026",
                          published_at=datetime(2026, 12, 11, 12, tzinfo=timezone.utc), retrieved_at=retrieved,
                          url="https://www.pollcheck.co.uk/by-elections/council/")
    if model_version != "1.0":
        retrieved = datetime(2026, 12, 13, 20, 11, 27, tzinfo=timezone.utc)
        ev_council = Evidence(source="Democracy Club candidates export (by-elections, all candidates with votes)",
                              summary="Every single-seat council by-election with a Restore candidate, 2026",
                              published_at=datetime(2026, 12, 11, 12, tzinfo=timezone.utc), retrieved_at=retrieved,
                              url="https://candidates.democracyclub.org.uk/data/")
    ev_prompt = Evidence(source="PollCheck, 'Restore or Others?'",
                         summary="Main-list 4.97% vs second-screen 2.83% over 18 weeks; pollster groupings",
                         published_at=datetime(2026, 12, 6, tzinfo=timezone.utc), retrieved_at=retrieved,
                         url="https://pollcheck.substack.com/p/restore-or-others")
    ev_yougov = Evidence(source="YouGov big voter study 2026",
                         summary="88% of Restore voters very favourable to Lowe; 61% no reservations (Reform 43%)",
                         published_at=datetime(2026, 7, 13, tzinfo=timezone.utc), retrieved_at=retrieved,
                         url="https://yougov.com/en-gb/articles/55157-big-yougov-voter-study-2026-what-do-restore-britain-supporters-see-in-the-party")
    ev_results = Evidence(source="UK Parliament election results (ukparliament/psephology@85b703d) and Wikipedia",
                          summary="Makerfield 6.84%, Holborn and St Pancras 2.54%, Greater Manchester mayor 8.7%",
                          published_at=datetime(2026, 10, 9, tzinfo=timezone.utc), retrieved_at=retrieved,
                          url="https://electionresults.parliament.uk/")
    ev_hist = Evidence(source="Tomorrow sentiment dataset (PR 3): UKIP/Brexit Party/Reform by-elections 2010-2026",
                       summary="Seat-to-seat spread of a challenger's by-election share around its national poll share",
                       published_at=datetime(2026, 12, 13, 19, 10, tzinfo=timezone.utc), retrieved_at=retrieved)
    evidence = {"conventional": [ev_polls, ev_hist], "prompt_adjusted": [ev_polls, ev_prompt, ev_hist],
                "enthusiasm_adjusted": [ev_polls, ev_prompt, ev_yougov, ev_hist],
                "geographic": [ev_council, ev_results, ev_hist],
                "combined": [ev_polls, ev_prompt, ev_yougov, ev_council, ev_results, ev_hist],
                "persistence": [ev_polls, ev_hist], "late_conversion_trend": [ev_polls]}
    fc = result["forecasts"]["questions"]
    issued = []
    with Ledger(ledger_path, mode="live") as led:
        existing = {q.id for q in led.questions()}
        for qid, spec in QUESTIONS.items():
            if qid not in existing:
                led.add_question(id=qid, title=spec["title"], resolution_criteria=spec["criteria"],
                                 outcomes=spec["outcomes"], domain="uk-elections", resolves_at=spec["resolves_at"],
                                 tags=spec["tags"])
            for variant, f in fc[qid].items():
                prior = led.forecasts(question_id=qid, model=f"invisible-vote/{variant}")
                if prior and dict(prior[-1].probabilities) == f["probabilities"]:
                    continue  # already frozen and unchanged
                rationale = f["rationale"]
                if prior:  # a deliberate new version; the earlier one stays in the ledger
                    rationale = f"REVISION ({revision_note}) {rationale}"
                quantities = {k: v for k, v in f.items() if k in ("median", "sd_log", "sd", "median_gap")}
                if "interval_80" in f:
                    quantities["p10"], quantities["p90"] = f["interval_80"]
                fo = led.issue_forecast(question_id=qid, model=f"invisible-vote/{variant}",
                                        model_version=model_version,
                                        method=f["method"], probabilities=f["probabilities"],
                                        knowledge_cutoff=retrieved,
                                        evidence=evidence[variant], rationale=rationale, quantities=quantities)
                issued.append(fo)
        rows = []
        for q in led.questions():
            for fo in led.forecasts(question_id=q.id):
                rows.append({"question_id": q.id, "question_title": q.title, "resolution_criteria": q.resolution_criteria,
                             "outcomes": list(q.outcomes), "resolves_at": q.resolves_at.isoformat(),
                             "forecast_id": fo.id, "model": fo.model, "model_version": fo.model_version,
                             "method": fo.method.value, "version": fo.version, "issued_at": fo.issued_at.isoformat(),
                             "knowledge_cutoff": fo.knowledge_cutoff.isoformat(), "horizon": fo.horizon.value,
                             "probabilities": dict(fo.probabilities), "quantities": dict(fo.quantities),
                             "rationale": fo.rationale, "evidence": [e.source for e in fo.evidence]})
    export_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="analyse", choices=["analyse", "freeze"])
    ap.add_argument("--ledger", type=Path, default=REPO_ROOT / "ledger" / "invisible-vote-live.sqlite")
    ap.add_argument("--export", type=Path, default=REPO_ROOT / "ledger" / "invisible-vote-live.jsonl")
    args = ap.parse_args()
    res = run()
    if args.command == "freeze":
        args.ledger.parent.mkdir(exist_ok=True)
        rows = freeze(res, args.ledger, args.export)
        print(f"{len(rows)} forecasts in {args.ledger}")
    else:
        print(json.dumps(res["forecasts"]["inputs"], indent=1, default=str))


if __name__ == "__main__":
    main()
