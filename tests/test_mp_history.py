"""S1 MP-level baseline tests. All members and votes here are synthetic test input."""

from datetime import date, timedelta

from tomorrow.parliament.commons_votes import MemberVote
from tomorrow.parliament.mp_history import (
    MPHistoryModel,
    Roster,
    actual_party_states,
    auc,
    parse_member_history,
)

D0 = date(2025, 1, 6)


def history(mid, party_spells, start="2024-07-04", end=None):
    return parse_member_history({
        "id": mid,
        "houseMembershipHistory": [{"house": 1, "membershipStartDate": f"{start}T00:00:00",
                                    "membershipEndDate": f"{end}T00:00:00" if end else None,
                                    "membershipFrom": "Somewhere"}],
        "partyHistory": [{"startDate": f"{s}T00:00:00", "endDate": f"{e}T00:00:00" if e else None,
                          "party": {"name": p}} for s, e, p in party_spells],
    })


def test_party_membership_over_time():
    m = history(1, [("2024-07-04", "2025-03-01", "Labour (Co-op)"), ("2025-03-02", None, "Independent")])
    late = history(2, [("2025-05-01", None, "Reform UK")], start="2025-05-01")
    roster = Roster({1: m, 2: late})
    assert roster.on(date(2025, 1, 1)) == {1: "Labour"}
    assert roster.on(date(2025, 6, 1)) == {1: "Independent", 2: "Reform UK"}


def build(n_gov=20, n_opp=10):
    members = {i: history(i, [("2024-07-04", None, "Gov")]) for i in range(n_gov)}
    members.update({100 + i: history(100 + i, [("2024-07-04", None, "Opp")]) for i in range(n_opp)})
    votes = {}
    for k in range(40):
        division = []
        for i in range(n_gov):
            vote = "no" if i == 0 else "aye"  # member 0 always rebels
            if i == 1 and k % 2:
                continue  # member 1 attends half the time
            division.append(MemberVote(i, "Gov", vote))
        division += [MemberVote(100 + i, "Opp", "no") for i in range(n_opp)]
        votes[k] = division
    return Roster(members), votes


def test_individual_records_pick_out_rebels_and_absentees():
    roster, votes = build()
    model = MPHistoryModel(roster, votes, simulations=50)
    party_avg = MPHistoryModel(roster, votes, individual=False, simulations=50)
    for k in range(40):
        for m in (model, party_avg):
            m.learn(k, D0 + timedelta(days=k), "government_business")
    p, ayes, noes, per_mp = model.predict(D0 + timedelta(days=50), "government_business", None)
    assert per_mp[0].p_rebel > 5 * per_mp[2].p_rebel
    assert per_mp[1].p_out > per_mp[2].p_out + 0.2
    _, _, _, flat = party_avg.predict(D0 + timedelta(days=50), "government_business", None)
    assert flat[0].p_rebel == flat[2].p_rebel


def test_learning_ignores_unseen_divisions():
    roster, votes = build()
    a = MPHistoryModel(roster, votes, simulations=50)
    poisoned = dict(votes)
    poisoned[99] = [MemberVote(i, "Gov", "no") for i in range(20)]
    b = MPHistoryModel(roster, poisoned, simulations=50)
    for k in range(40):
        a.learn(k, D0 + timedelta(days=k), "x")
        b.learn(k, D0 + timedelta(days=k), "x")
    day = D0 + timedelta(days=50)
    assert a.predict(day, "x", None)[:3] == b.predict(day, "x", None)[:3]


def test_actual_party_states_and_auc():
    roster = {1: "Gov", 2: "Gov", 3: "Gov", 4: "Opp", 5: "Independent"}
    votes = [MemberVote(1, "Gov", "aye"), MemberVote(2, "Gov", "aye"), MemberVote(3, "Gov", "no"),
             MemberVote(5, "Independent", "no")]
    assert actual_party_states(roster, votes) == {"Gov": "aye", "Opp": "out", "Independent": "out"}
    assert auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auc([0.5, 0.5], [True, False]) == 0.5
