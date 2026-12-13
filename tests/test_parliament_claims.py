from datetime import date, datetime, timezone

import numpy as np

from tomorrow.parliament.claims import (Target, check_claim, division_target, extract_claims, parse_stance,
                                        sentences)
from tomorrow.parliament.commons_votes import Division
from tomorrow.parliament.hansard import DivisionMark, MemberIndex, Speech, index_divisions, parse_debate
from tomorrow.parliament.source_reliability import ShrunkRate, Context, fit_offset_logistic

WHEN = datetime(2025, 3, 31, 19, 44, tzinfo=timezone.utc)

DEBATE = """[Commons] [2025-03-31] Example Bill

The Minister for Skills (Jane Doe): I will turn to new clause 1. The Government cannot accept new clause 1. I commend the Bill to the House.

John Smith (Somewhere) (Con): We will press new clause 1 to a vote.

Mary Major: I will not be voting for the Bill. If the Minister moves, I would support it.

Question put, That the clause be read a Second time.

161|20:44|168|302| The House divided: | Question accordingly negatived. ||0|0

Question put, That the Bill be now read the Third time.

162|20:58|300|100| The House divided: | Question accordingly agreed to. ||0|0
"""


def division(div_id, number, title, at=WHEN):
    return Division(div_id, number, title, at, 0, 0, False)


def members():
    idx = MemberIndex()
    item = {"Ayes": [{"MemberId": 1, "Name": "Jane Doe", "Party": "Labour"}],
            "Noes": [{"MemberId": 2, "Name": "John Smith", "Party": "Conservative"}],
            "NoVoteRecorded": [{"MemberId": 3, "Name": "Mary Major", "Party": "Labour"}]}
    idx.add_division(item, WHEN)
    return idx


def test_parse_debate_drops_counts_and_keeps_order():
    debate = parse_debate(DEBATE)
    assert debate.sitting == date(2025, 3, 31)
    marks = [i for i in debate.items if isinstance(i, DivisionMark)]
    assert [(m.number, m.time) for m in marks] == [(161, "20:44"), (162, "20:58")]
    assert "168" not in str(debate.items)  # the result never reaches the claim extractor
    assert isinstance(debate.items[0], Speech) and debate.items[0].label.startswith("The Minister")


def test_division_target_polarity():
    assert division_target("Example Bill: Report Stage: New Clause 1") == (Target("new_clause", "1"), True)
    assert division_target("Example Bill: Motion to disagree with Lords Amendment 3") == \
        (Target("lords_amendment", "3"), False)
    assert division_target("Example Bill: Reasoned Amendment on Second Reading")[0].kind == "reasoned_amendment"
    assert division_target("Agriculture Bill: Second Reading: Mr Corbyn's amendment")[0].kind == "reasoned_amendment"
    assert division_target("Investigatory Powers (Amendment) Bill [Lords]: Third Reading")[0].kind == "bill"
    assert division_target("Consideration of Lords Amendment 16")[0].kind == "ambiguous"


def test_parse_stance_reads_direction_and_skips_non_claims():
    s = parse_stance("The Government cannot accept new clause 1.")
    assert s.actor == "government" and not s.supports and s.refs == (Target("new_clause", "1"),)
    s = parse_stance("I urge the House to reject them.")
    assert not s.supports and s.pronoun
    s = parse_stance("I urge colleagues not to vote for the Bill.")
    assert not s.supports and s.refs == (Target("bill"),)
    assert parse_stance("We will support family businesses.") is None or not parse_stance(
        "We will support family businesses.").refs
    assert parse_stance("If the Minister moves, I would support it.") is None
    assert parse_stance("It is a misrepresentation to suggest that we are opposing the Bill tonight.") is None
    s = parse_stance("I will vote against removing Lords amendments 2 and 3.")
    assert s.supports and s.refs == (Target("lords_amendment", "2"), Target("lords_amendment", "3"))
    # A target too far from the verb is not taken to be its object.
    assert not parse_stance("I will vote against the Government motion to remove Lords amendments 2 and 3.").refs


def test_sentences_keep_honourable_abbreviations():
    assert len(sentences("I thank the hon. Member. I will vote for it.")) == 2


def test_extract_and_check_claims():
    debate = parse_debate(DEBATE)
    divs = [division(10, 161, "Example Bill: Report Stage: New Clause 1"),
            division(11, 162, "Example Bill: Third Reading", WHEN.replace(minute=58))]
    claims = extract_claims(debate, {(d.number, date(2025, 3, 31)): d for d in divs}, members())
    by = {(c.speaker, c.division_id): c for c in claims}
    minister_nc = by[("Jane Doe", 10)]
    assert minister_nc.minister and minister_nc.actor == "Government" and minister_nc.stance == "no"
    assert by[("Jane Doe", 11)].stance == "aye"  # "I commend the Bill" applies to Third Reading
    assert by[("John Smith", 10)].actor == "Conservative" and by[("John Smith", 10)].stance == "aye"
    major = by[("Mary Major", 11)]
    assert major.stance == "no" and major.only_rules_out
    assert ("Mary Major", 10) not in by  # the hypothetical is not a claim

    v = check_claim(minister_nc, {}, {"Labour": (0, 300)})
    assert v.result == "kept"
    assert check_claim(by[("John Smith", 10)], {}, {"Conservative": (0, 100)}).result == "reversed"
    assert check_claim(major, {}, {}).result == "kept"  # not voting is consistent with "will not vote for"
    assert check_claim(major, {3: "aye"}, {}).result == "reversed"


def test_claims_precede_their_division_in_the_text():
    debate = parse_debate(DEBATE)
    divs = [division(10, 161, "Example Bill: Report Stage: New Clause 1"),
            division(11, 162, "Example Bill: Third Reading", WHEN.replace(minute=58))]
    claims = extract_claims(debate, index_divisions(divs), members())
    positions = {d: i for i, item in enumerate(debate.items) if isinstance(item, DivisionMark)
                 for d in [{161: 10, 162: 11}[item.number]]}
    for c in claims:
        speech_pos = next(i for i, item in enumerate(debate.items)
                          if isinstance(item, Speech) and c.sentence.split()[0] in item.text and c.speaker.split()[0] in item.label)
        assert speech_pos < positions[c.division_id]


def test_shrunk_rate_borrows_from_parent_levels():
    rate = ShrunkRate(depth=3, strength=4)
    common = Context("minister", "commends", "government_business", False, False, "commend", "2024 Parliament")
    rare = Context("minister", "commends", "amendments", True, False, "commend", "2024 Parliament")
    for _ in range(40):
        rate.add(common, True)
    rate.add(rare, False)
    # One failure in a rare circumstance moves the estimate, but not all the way to zero.
    assert 0.5 < rate.predict(rare) < rate.predict(common) < 1


def test_offset_logistic_learns_a_useful_feature():
    rng = np.random.default_rng(0)
    x = rng.choice([-1.0, 0.0, 1.0], size=(400, 1))
    y = (rng.random(400) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(float)
    w = fit_offset_logistic(x, np.zeros(400), y, ridge=1.0)
    assert 1.4 < w[1] < 2.6
