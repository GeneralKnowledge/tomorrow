"""Extract pre-vote claims from Commons debates and attach them to divisions.

A *claim* is a sentence in which a speaker states how someone will vote on a
question before the House divides on it, for example "we will vote against
new clause 3", "the Government cannot accept amendment 7" or "I commend the
Bill to the House". Each claim records:

* the source: the speaker, their party, and whether they spoke as a minister;
* the actor the claim is about: the speaker ("I"), their party ("we"), the
  Government, or another named party;
* the stance: for or against the question as worded, then mapped to the Aye or
  No lobby of the division it refers to;
* where it was made: the sitting, and the division it precedes.

Extraction is a fixed set of transparent patterns, not a language model, so a
reader can check every claim against the sentence it came from. It favours
precision over recall: a sentence is kept only if its target (an amendment or
clause number, the Bill, the motion) can be tied to a later division in the
same debate.

Every claim is made in the chamber before the division it is attached to,
because it comes earlier in the debate text than that division. Division counts
are dropped when the text is read (see ``hansard``), so no result can leak into
a claim.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping

from .categories import categorise
from .commons_votes import Division
from .hansard import Debate, DivisionMark, MemberIndex, Speech, is_office_label, link_divisions

# Before the 2024 general election the Conservatives governed; after it, Labour.
GOVERNMENT_CHANGE = datetime(2024, 7, 5, tzinfo=timezone.utc)

PARTY_WORDS: tuple[tuple[str, str], ...] = (
    (r"labour(?: party| members| mps)?", "Labour"),
    (r"(?:the )?conservatives?(?: party| members| mps)?|tor(?:y|ies)(?: mps)?", "Conservative"),
    (r"(?:the )?liberal democrats?(?: members| mps)?|lib dems?", "Liberal Democrat"),
    (r"(?:the )?snp(?: members| mps)?|scottish national party", "Scottish National Party"),
    (r"reform(?: uk)?(?: members| mps)?", "Reform UK"),
    (r"(?:the )?greens?(?: party)?", "Green Party"),
    (r"plaid cymru", "Plaid Cymru"),
    (r"(?:the )?dup", "Democratic Unionist Party"),
)
PARTY_ALIASES = {"Labour (Co-op)": "Labour", "Labour/Co-operative": "Labour"}


def government_party(when: datetime) -> str:
    return "Labour" if when >= GOVERNMENT_CHANGE else "Conservative"


def main_opposition(when: datetime) -> str:
    return "Conservative" if when >= GOVERNMENT_CHANGE else "Labour"


def norm_party(p: str) -> str:
    return PARTY_ALIASES.get(p, p)


# ------------------------------------------------------------------ targets


@dataclass(frozen=True)
class Target:
    kind: str  # lords_amendment, amendment, new_clause, new_schedule, clause, bill, reasoned_amendment, motion
    number: str = ""


NUM = r"(\d+[A-Z]?)"
NUM_LIST = r"(\d+[A-Z]?(?:\s*(?:,|and|or|to)\s*\d+[A-Z]?)*)"


def division_target(title: str) -> tuple[Target, bool]:
    """What a division decides, and whether the Aye lobby supports that target.

    "Motion to disagree with Lords Amendment 3": Ayes reject Lords amendment 3.
    A reasoned amendment's Ayes support the reasoned amendment, so they oppose the Bill.
    """
    t = title.lower()
    m = re.search(r"(?:lords amendments?|lords in their amendments?|\bla)\s*" + NUM, t, re.I)
    if m is None and "lords" in t:
        m = re.search(r"amendments?\s*" + NUM, t, re.I)
    if m and re.search(r"disagree|insist|agree", t):
        return Target("lords_amendment", m.group(1).upper()), not re.search(r"disagree|insist", t)
    if m and not re.search(r"disagree|insist|agree", t):
        return Target("ambiguous"), True  # e.g. "Consideration of Lords Amendment 16": which way is Aye?
    if "reasoned amendment" in t or (re.search(r"second reading|third reading", t)
                                       and re.search(r"[’']s (?:amendment|amdt)", t)):
        return Target("reasoned_amendment"), True
    if re.search(r"[’']s (?:amendment|amdt)|amendment \([a-z]+\)", t):
        return Target("named_amendment"), True  # an amendment to a motion: matched by no claim
    for kind, pattern in (("new_clause", r"new clause\s*" + NUM + r"|\bnc\s?" + NUM),
                          ("new_schedule", r"new schedule\s*" + NUM),
                          ("amendment", r"amendments?\s*" + NUM),
                          ("clause", r"\bclauses?\s*" + NUM)):
        m = re.search(pattern, t, re.I)
        if m:
            return Target(kind, next(g for g in m.groups() if g).upper()), True
    if re.search(r"second reading|third reading", t):
        return Target("bill"), True
    return Target("motion"), True


_REF_PATTERNS: tuple[tuple[str, re.Pattern], ...] = tuple(
    (kind, re.compile(p, re.I)) for kind, p in (
        ("lords_amendment", r"lords amendments?\s+" + NUM_LIST),
        ("new_clause", r"new clauses?\s+" + NUM_LIST),
        ("new_schedule", r"new schedules?\s+" + NUM_LIST),
        ("amendment", r"(?<!lords )amendments?\s+" + NUM_LIST),
        ("clause", r"(?<!new )\bclauses?\s+" + NUM_LIST),
        ("reasoned_amendment", r"\breasoned amendment\b"),
        # Unnumbered mentions ("the Government amendments") are kept so that a later "it" does not
        # jump back to an older numbered reference; they match no division.
        ("unnumbered", r"\b(?:the|this|that|these|those|his|her|their|my|our|government|opposition)\s+"
                       r"(?:new clauses?|amendments?|lords amendments?)\b(?!\s+\d)"),
        ("bill", r"\b(?:the|this|my|our) bill\b|\bsecond reading\b|\bthird reading\b"),
        ("motion", r"\b(?:the|this|our|today’s|today's) motion\b|\b(?:the|these|this) (?:draft )?(?:regulations|order|instrument|statutory instrument)\b"),
    )
)
PRONOUN_OBJECT = re.compile(
    r"\s*(?:(?P<plain>it|them)\b(?!\s+(?:and|is|are|was|were|has|have|would|will|of)\b)"
    r"|(?P<demo>this|these|those)\s*(?:[.,;:]|$|today|tonight|this evening|this afternoon)"
    r"|(?:the|my|our)\s+(?P<noun>amendments?|new clauses?|clauses?|lords amendments?)\b(?!\s+\d))", re.I)
PLURAL_KINDS = ("amendment", "lords_amendment", "new_clause", "new_schedule", "clause")
PRONOUN_KIND = {"amendment": ("amendment", "lords_amendment"), "new clause": ("new_clause",),
                "clause": ("clause",), "lords amendment": ("lords_amendment", "amendment")}


def targets_in(text: str) -> list[Target]:
    """References in ``text``, earliest first."""
    found: list[tuple[int, Target]] = []
    for kind, pattern in _REF_PATTERNS:
        for m in pattern.finditer(text):
            if m.groups():
                for n in re.findall(r"\d+[A-Z]?", m.group(1)):
                    found.append((m.start(), Target(kind, n.upper())))
            else:
                found.append((m.start(), Target(kind)))
    found.sort(key=lambda x: x[0])
    return [t for _, t in found]


def object_refs(rest: str) -> tuple[list[Target], tuple[str, ...] | None, bool]:
    """The thing a stance verb applies to: the first reference right after the verb.

    Returns the references (a list such as "amendments 8, 13 or 22" counts as
    one), and, when the object is a pronoun such as "it" or "the amendment",
    the kinds of earlier reference it may stand for (an empty tuple means any).
    The last value says the object is phrased as disagreeing with the
    reference ("support the Government by disagreeing to amendment 8B").
    Anything else ("we will support businesses") is not a claim about a vote.
    """
    head = re.split(r"\b(?:and|but|or)\s+(?:I|we)\b|[;:]", rest[:90])[0]
    if re.match(r"\s*(?:it|them)\b", head, re.I) and not PRONOUN_OBJECT.match(head):
        return [], None, False  # "vote against them and support this Bill": the referent is unclear
    first = None
    for kind, pattern in _REF_PATTERNS:
        m = pattern.search(head)
        if m and _near(head[:m.start()]) and (first is None or m.start() < first[0]):
            first = (m.start(), kind, m)
    if first is not None:
        start, kind, m = first
        disagree = bool(re.search(r"disagree|remov|reject|overturn|strip|delet|motion to", head[:start], re.I))
        if m.groups():
            return [Target(kind, n.upper()) for n in re.findall(r"\d+[A-Z]?", m.group(1))], None, disagree
        return [Target(kind)], None, disagree
    p = PRONOUN_OBJECT.match(head)
    if p:
        noun = (p.group("noun") or "").lower().rstrip("s")
        if noun:
            return [], PRONOUN_KIND.get(noun, ()), False
        word = (p.group("plain") or p.group("demo") or "").lower()
        if word in ("them", "these", "those"):
            return [], PLURAL_KINDS, False
        return [], (), False
    return [], None, False


def _near(prefix: str) -> bool:
    """The reference is the verb's object: at most four words in between, and no new clause."""
    words = prefix.split()
    return len(words) <= 4 and not re.search(r"\b(?:that|which|who|when|because|if)\b", prefix, re.I)


def matches(ref: Target, target: Target) -> bool:
    if ref.kind == target.kind:
        return ref.number == target.number
    # In Lords amendments debates, members often say "amendment 12" for Lords amendment 12.
    return {ref.kind, target.kind} == {"amendment", "lords_amendment"} and ref.number == target.number


# ------------------------------------------------------------------ stances

SUBJECT = (r"(?P<subj>I|we|the Government|this Government|His Majesty’s Government|my party|"
           r"my (?:hon\.|right hon\.) Friends and I|my colleagues and I|Government Members|"
           r"(?:the )?Labour(?: party| Members| MPs)?|(?:the )?Conservatives?(?: party| Members| MPs)?|"
           r"(?:the )?Liberal Democrats?(?: Members| MPs)?|the SNP|Reform(?: UK)?|the Greens|Plaid Cymru|the DUP|"
           r"the Opposition|His Majesty’s Opposition|the official Opposition)")
MODAL = (r"(?P<modal>will not|won’t|won't|cannot|can ?not|can’t|can't|shall not|do not|does not|"
         r"am not going to|are not going to|is not going to|are unable to|am unable to|is unable to|"
         r"are not able to|am not able to|will be unable to|"
         r"will|shall|are going to|am going to|is going to|intend to|intends to|plan to|plans to|"
         r"would|are minded to|am minded to|are happy to|am happy to|is happy to|are pleased to|am pleased to|"
         r"do|does|are|am|is)")
FILLER = r"(?:\s+(?:therefore|now|also|again|certainly|definitely|gladly|happily|of course|be|tonight|today|this evening|absolutely|not|all|both|,))*"
VERB = (r"(?P<verb>vote for|vote in favour of|vote against|voting for|voting in favour of|voting against|"
        r"support|supporting|back|backing|accept|accepting|oppose|opposing|reject|rejecting|resist|resisting|"
        r"press|pressing|push|pushing)")
STANCE = re.compile(r"\b" + SUBJECT + r"\s+" + MODAL + FILLER + r"\s+" + VERB + r"\b(?P<rest>.*)", re.I)
URGE = re.compile(r"\b(?:I|we)\s+(?:would\s+)?(?:urge|ask|encourage|invite|call on)\s+(?:the House|all|"
                  r"(?:all\s+)?(?:right hon\. and\s+)?hon\. Members|Members|colleagues|everyone|Members across the House)"
                  r"[^.]{0,40}?\s+(?P<neg>not\s+)?to\s+(?P<verb>support|vote for|vote against|reject|oppose|back|accept)\b(?P<rest>.*)", re.I)
COMMEND = re.compile(r"\bI commend (?P<rest>.*?) to the House", re.I)

SUPPORT = re.compile(r"^(?:vote for|vote in favour of|voting for|voting in favour of|support|supporting|back|backing|"
                     r"accept|accepting|press|pressing|push|pushing)", re.I)
OPPOSE = re.compile(r"^(?:vote against|voting against|oppose|opposing|reject|rejecting|resist|resisting)", re.I)
NEGATION = re.compile(r"\bnot\b|n[’']t\b|cannot|can not|unable", re.I)
SOFT = re.compile(r"would|intend|plan|minded|happy|pleased", re.I)


@dataclass(frozen=True)
class Stance:
    actor: str  # "self", "own_party", "government", or a party name
    supports: bool  # for or against the target as named
    strength: str  # firm, soft, urge, commend
    refs: tuple[Target, ...]  # what the verb applies to
    pronoun: tuple[str, ...] | None = None  # object is "it"/"the amendment": kinds it may refer back to
    only_rules_out: bool = False  # "I will not vote for it" rules out one lobby; abstaining keeps it


def parse_stance(sentence: str) -> Stance | None:
    m = COMMEND.search(sentence)
    if m:
        refs, pronoun, _ = object_refs(m.group("rest"))
        return Stance("self", True, "commend", tuple(refs), pronoun)
    m = URGE.search(sentence)
    if m:
        refs, pronoun, disagree = object_refs(m.group("rest"))
        if m.group("neg"):
            if OPPOSE.match(m.group("verb")):
                return None
            return Stance("self", disagree, "urge", tuple(refs), pronoun)
        return Stance("self", (not OPPOSE.match(m.group("verb"))) != disagree, "urge", tuple(refs), pronoun)
    m = STANCE.search(sentence)
    if not m:
        return None
    verb, modal, rest = m.group("verb"), m.group("modal").lower(), m.group("rest")
    between = sentence[m.end("modal"):m.start("verb")]
    negated = bool(NEGATION.search(modal) or NEGATION.search(between))
    if re.match(r"press|push", verb, re.I):
        if negated or not re.search(r"to a (?:vote|division)|the House|^\s*it\b", rest[:120] + verb, re.I):
            return None  # "will not press it" withdraws; "press the Minister" is not a vote
    if modal == "would":
        return None  # conditional ("I would support it if ...")
    if modal in ("do", "does", "are", "am", "is") and not re.match(r"support|back|oppos|accept|reject|resist", verb, re.I):
        return None
    supports = bool(SUPPORT.match(verb))
    rules_out = False
    if OPPOSE.match(verb):
        if negated:
            return None  # "we do not oppose" is not support
        supports = False
    elif negated:
        supports = False  # "cannot accept", "will not support"
        rules_out = True
    # Hypotheticals and questions are not claims.
    prefix = sentence[: m.start()]
    if re.search(r"\bif\b|\bwhether\b|\?|\bunless\b|^\s*should\b|\bsuggest|\bclaim|\bpretend|\balleg|\baccus|"
                 r"\bhope|\bwish|\bexpect|\bsaid\b|\bsays?\b|\btold\b|\bthink\b|\bbelieve\b|\bwhy\b", prefix, re.I) \
            or sentence.rstrip().endswith("?"):
        return None
    subj = m.group("subj").lower()
    actor = _actor(subj)
    strength = "soft" if SOFT.search(modal) else "firm"
    refs, pronoun, disagree = object_refs(rest)
    if re.match(r"press|push", verb, re.I) and not refs and pronoun is None:
        pronoun = ()
    return Stance(actor, supports != disagree, strength, tuple(refs), pronoun, rules_out)


def _actor(subj: str) -> str:
    if subj == "i":
        return "self"
    if subj in ("we", "my party") or subj.startswith(("my hon", "my right hon", "my colleagues")):
        return "own_party"
    if "government" in subj:
        return "government"
    if "opposition" in subj:
        return "opposition"
    for pattern, party in PARTY_WORDS:
        if re.fullmatch(pattern, subj.strip()):
            return party
    return "other"


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"‘])")
ABBREVIATIONS = re.compile(r"\b(hon|Hon|Mr|Mrs|Ms|Dr|No|Nos|St|Rt|cf|e\.g|i\.e)\.")


def sentences(text: str) -> list[str]:
    protected = ABBREVIATIONS.sub(lambda m: m.group(1) + "․", text)
    return [s.replace("․", ".") for s in SENTENCE_SPLIT.split(protected)]


# ------------------------------------------------------------------ claims


@dataclass(frozen=True)
class Claim:
    claim_id: str
    division_id: int
    division_title: str
    division_at: datetime  # the claim was made before this moment
    sitting: str
    debate: str
    speaker_id: int
    speaker: str
    speaker_party: str
    minister: bool
    actor: str  # self, a party name, or "Government"
    actor_party: str  # the party whose vote tests the claim ("" for self)
    stance: str  # "aye" or "no": the lobby the claim says the actor will use
    strength: str
    only_rules_out: bool  # "will not vote for": not voting at all is consistent with the claim
    sentence: str
    category: str

    def to_json(self) -> dict:
        out = asdict(self)
        out["division_at"] = self.division_at.isoformat()
        return out


def extract_claims(debate: Debate, divisions_by_number, members: MemberIndex) -> list[Claim]:
    linked = link_divisions(debate, divisions_by_number)
    if not linked:
        return []
    when = min(d.occurred_at for d in linked.values())
    gov = government_party(when)
    later: list[tuple[int, Division, Target, bool]] = []
    for pos, d in linked.items():
        target, aye_supports = division_target(d.title)
        later.append((pos, d, target, aye_supports))
    later.sort()
    ministers: set[int] = set()
    claims: list[Claim] = []
    for pos, item in enumerate(debate.items):
        if not isinstance(item, Speech):
            continue
        member = members.resolve(item.label, when)
        if member is None:
            continue
        if is_office_label(item.label):
            ministers.add(member.member_id)
        upcoming = [x for x in later if x[0] > pos]
        if not upcoming:
            continue
        recent: list[list[Target]] = []  # references in this speech's earlier sentences
        for sentence in sentences(item.text):
            explicit = targets_in(sentence)
            stance = parse_stance(sentence) if len(sentence) < 600 else None
            if stance is not None:
                refs = list(stance.refs)
                if not refs and stance.pronoun is not None:
                    # "it" means the nearest fitting reference: this sentence, then the two before it.
                    for group in [explicit] + [g[::-1] for g in recent[::-1][:2]]:
                        fitting = [r for r in group if not stance.pronoun or r.kind in stance.pronoun]
                        if fitting:
                            refs = [r for r in fitting if r.kind == fitting[0].kind]
                            break
                hits = _resolve(refs, upcoming) if refs or stance.pronoun == () else []
                for d, aye_supports in hits:
                    claims.append(_make_claim(debate, d, member, member.member_id in ministers, stance,
                                              aye_supports, sentence, gov, len(claims)))
            recent.append(explicit)
    return claims


def _resolve(refs: list[Target], upcoming) -> list[tuple[Division, bool]]:
    """Later divisions in the debate that the references name, with whether Aye means support."""
    out = []
    for ref in refs:
        if ref.kind == "motion":
            pos, d, target, aye = upcoming[0]
            if target.kind == "motion":
                out.append((d, aye))
            continue
        if ref.kind in ("bill", "reasoned_amendment"):
            # Only the question itself: opposing a Bill does not imply backing a reasoned amendment to it.
            for pos, d, target, aye in upcoming:
                if target.kind == ref.kind:
                    out.append((d, aye))
            continue
        for pos, d, target, aye in upcoming:
            if matches(ref, target):
                out.append((d, aye))
                break  # the first later division on that target
    if not refs and len(upcoming) == 1 and upcoming[0][2].kind in ("motion", "bill"):
        out.append((upcoming[0][1], upcoming[0][3]))  # "it" in a debate with one question
    seen, unique = set(), []
    for d, aye in out:
        if d.division_id not in seen:
            seen.add(d.division_id)
            unique.append((d, aye))
    return unique


def _make_claim(debate: Debate, d: Division, member, minister: bool, stance: Stance, aye_supports: bool,
                sentence: str, gov: str, n: int) -> Claim:
    party = norm_party(member.party)
    if stance.actor == "self":
        actor, actor_party = "self", ""
    elif stance.actor == "own_party":
        actor, actor_party = ("Government", gov) if minister else (party, party)
    elif stance.actor == "government":
        actor, actor_party = "Government", gov
    elif stance.actor == "opposition":
        opp = main_opposition(d.occurred_at)
        actor, actor_party = opp, opp
    elif stance.actor == "other":
        actor, actor_party = "self", ""
    else:
        actor, actor_party = stance.actor, stance.actor
    lobby_aye = stance.supports == aye_supports
    return Claim(
        claim_id=f"{d.division_id}-{member.member_id}-{n}",
        division_id=d.division_id, division_title=d.title, division_at=d.occurred_at,
        sitting=debate.sitting.isoformat(), debate=debate.title,
        speaker_id=member.member_id, speaker=member.name, speaker_party=party, minister=minister,
        actor=actor, actor_party=actor_party, stance="aye" if lobby_aye else "no",
        strength=stance.strength, only_rules_out=stance.only_rules_out, sentence=sentence.strip(), category=categorise(d.title),
    )


def extract_all(debates: Iterable[Debate], divisions_by_number, members: MemberIndex) -> list[Claim]:
    out: list[Claim] = []
    for debate in debates:
        out.extend(extract_claims(debate, divisions_by_number, members))
    # A sentence can be repeated in a debate; keep one claim per speaker, actor, division and stance.
    seen, unique = set(), []
    for c in sorted(out, key=lambda c: (c.division_at, c.division_id, c.claim_id)):
        key = (c.division_id, c.speaker_id, c.actor, c.stance)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


# ------------------------------------------------------------- say and do


@dataclass(frozen=True)
class Verdict:
    claim: Claim
    result: str  # kept, reversed, absent
    detail: str


def check_claim(claim: Claim, votes: Mapping[int, str], party_lobbies: Mapping[str, tuple[int, int]]) -> Verdict:
    """Did the actor vote as the claim said?

    ``votes`` maps member id to "aye"/"no" for this division; ``party_lobbies``
    maps party to (ayes, noes). A party claim is kept when most of the party's
    recorded votes went that way.
    """
    if claim.actor == "self":
        v = votes.get(claim.speaker_id)
        if v is None:
            if claim.only_rules_out:
                return Verdict(claim, "kept", "speaker did not vote, which the claim allows")
            return Verdict(claim, "absent", "speaker did not vote")
        return Verdict(claim, "kept" if v == claim.stance else "reversed", f"speaker voted {v}")
    a, n = party_lobbies.get(claim.actor_party, (0, 0))
    if a + n == 0:
        if claim.only_rules_out:
            return Verdict(claim, "kept", f"no {claim.actor_party} votes recorded, which the claim allows")
        return Verdict(claim, "absent", f"no {claim.actor_party} votes recorded")
    lobby = "aye" if a > n else "no" if n > a else "split"
    result = "kept" if lobby == claim.stance else "reversed"
    return Verdict(claim, result, f"{claim.actor_party} ayes={a} noes={n}")
