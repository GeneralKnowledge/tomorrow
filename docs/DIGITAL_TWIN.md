# Political Digital Twin

**Status: experimental subsystem, design only.** Nothing here is built yet. This document sets the
design principles, what we take from existing work, and the test that decides whether the twin earns
its place.

> **Twins model actors. Simulations model interactions. Forecasting evaluates outcomes.**

## What it is

Instead of only asking "will this bill pass?", Tomorrow builds a computational model of Parliament.
It populates the model with representations of MPs, parties, the Government, whips, committees and
the Lords, introduces a bill or motion, and simulates how the process unfolds. Running the simulation
many times under different assumptions gives a distribution of outcomes. Those outcomes become
ordinary forecasts in the ledger, labelled with their method and scored against everything else.

A simulation isn't automatically a better predictor. The twin has to show, on held-out history, that
modelling individuals and their interactions adds predictive value over simpler approaches. If it
doesn't, it stays a research tool and doesn't feed the newspaper.

## Principles

1. **Model public behaviour, never private minds.** A digital MP is an evidence-based model of
   observable political behaviour, built from votes, speeches, questions, amendments, declared
   interests, roles and constituency data. It never claims to know what an MP privately thinks or
   intends.
2. **Facts, inferences and unknowns are kept apart.** Every attribute of a twin is labelled as
   *documented* (with a source and date), *inferred* (with the method and the evidence it rests on)
   or *unknown*. Unknown is a legitimate value and is never filled in by an LLM's guess.
3. **Distributions, not impersonations.** A twin outputs probabilities over actions (aye, no, abstain
   or absent, table an amendment, rebel) and the evidence that moved them. It is not a chatbot
   speaking as the MP. Tomorrow never publishes invented quotes or statements attributed to a real
   person.
4. **Same no-leakage rules as everything else.** Twins are built and queried `as_of` a cutoff. A
   profile for a vote on 3 March may only use records published before 3 March. Unlike some existing
   projects, we do not accept profiles built over the whole corpus.
5. **Simpler first, complexity has to pay.** Each layer (individual twins, then interactions) is
   added only if it beats the layer below on held-out data. The comparison is published either way.
6. **Twin outputs are forecasts like any other.** They go into the ledger with method `reasoned`
   (or `evidence_informed` for structured twins without LLM reasoning), with a model name and version,
   and are scored by the same rules.

## What we can learn from existing work

| Work | What it does | What we take from it |
| --- | --- | --- |
| [Simparlia](https://simparlia.com/research) (University of Oxford researchers) | Digital twins of sitting UK MPs. Each twin has three layers (core identity; beliefs and reasoning drawn from the parliamentary record; bill-specific context added at simulation time), and an LLM outputs Aye, No or Abstain with reasoning. Profiles also show ideology estimates and a "conscience alignment" score. | The three-layer structure is a good shape for our MP profiles, and its labelling of estimates is good practice. Its [methods page](https://simparlia.com/research/methods) is unusually candid. It reports **no accuracy figure yet** (earlier figures were withdrawn) and no party-line baseline. It names two leaks: whip direction inferred from party-majority behaviour, which can reveal the outcome, and profiles built over the whole corpus. It says rebellion is under-predicted, with rebel separability at AUC 0.415, below chance. Our design must avoid both leaks and report a baseline from day one. Worth contacting before we build. |
| [Meng et al., "Simulating Policy Discussions with Digital Footprints and LLMs"](https://ijpds.org/index.php/ijpds/article/view/3328) (University of Nottingham, IJPDS 2025) | Generated Commons debates (on ultra-processed foods) with Gemini 2.5, o3 and a model fine-tuned on Hansard, then compared them with real Hansard debates. | Simulated debates matched the real share of contributions by party, but many generated statements had neutral or unclear stances. LLMs reproduce what a debate looks like more easily than where people actually stand. Debate simulation is therefore a weak basis for vote prediction, and stances need to come from the record, not from generation. |
| [Persona-driven simulation of European Parliament voting](https://arxiv.org/abs/2506.11798) (2025) | Zero-shot LLM personas of 710 MEPs on 47 roll-call votes. | Best result was weighted F1 of about 0.79, against 0.67 for always predicting the majority. National party was the strongest single persona attribute. Abstentions were almost never predicted, and groups at the political edges were modelled worst. Party carries most of the signal, and the hard cases are exactly the ones that matter. |
| [Toward a digital twin of U.S. Congress](https://arxiv.org/abs/2505.00006) (2025) | One LLM per member of Congress, using retrieval over their posts, with votes predicted from embeddings of the generated answers. | Results were comparable to party-line prediction when members followed the party, better on some bills where they didn't, and worse when members followed leadership. It does not simulate interactions between members. |

The common lesson is that party line is a very strong baseline. The value of a twin, if any, lies in
the minority of votes where individuals depart from it. That is where we should measure.

The [UK Parliament developer APIs](https://developer.parliament.uk/) provide most of the raw material:
Members, Commons Votes, Lords Votes, Bills, Committees, Register of Interests, Written Questions and
Hansard.

## Architecture

```
  Public record (as of cutoff)
  Hansard · divisions · questions · EDMs · interests · bills · committees · polling · constituency data
        │
        ▼
  ACTOR MODELS (twins)                       layer 1: identity  (documented)
  MPs · parties · Government · whips ·       layer 2: tendencies (inferred, with evidence)
  Opposition · committees · Lords            layer 3: context   (bill + conditions, at run time)
        │
        ▼
  SIMULATION ENGINE
  procedure (readings, amendments, programme motions, Lords stages) ·
  whipping and party positions · rebellion contagion · scenario levers
        │
        ▼
  OUTCOME DISTRIBUTIONS  ──►  forecasts in the ledger (per MP, per party, per division, per stage)
        │
        ▼
  SCENARIOS  "what if 5 government MPs defect?" · "what if Party X opposes?"
             (conditional forecasts that refer to their parent question)
```

Party, whip and government twins are institutional actors with positions that change over time. An
MP twin's vote depends on the actor models above it (its party's position, whip strength, government
or opposition status) as well as its own tendencies. Simulation runs are Monte Carlo draws over these
distributions. Scenario levers fix or perturb particular inputs.

## Test plan: chronological holdouts

**Rule:** every prediction is made as of a cutoff before the vote it predicts. Profiles, retrieved
text, party positions and whip signals are all filtered to records published before that cutoff, and
the backtest replays history in time order through a separate backtest ledger, exactly like the
existing Commons pipeline. Nothing is fitted on the evaluation period. Configurations are frozen
before a test window is scored, and each test window is scored once.

**Windows:** develop on earlier sessions and test on the most recent full session, then roll
forward. Report every window, not just the best.

**The three systems compared:**

| System | Description | Method label |
| --- | --- | --- |
| S1: voting history | Party line plus each MP's historical rebellion rate (by policy area where there's enough data). Division outcome by summing over MPs. Also the existing division models (`category-rate`, the hierarchical category model and the party-level `party-bloc` model in `parliament/phase01.py`). | `baseline` |
| S2: individual twins | S1's inputs plus each MP's speeches, questions, interests, roles and constituency context, combined by structured models and/or an LLM, with each MP predicted independently. | `evidence_informed` / `reasoned` |
| S3: full simulation | S2 twins plus interacting party, whip and government actors, procedure and rebellion dynamics, run as Monte Carlo. | `reasoned` |

**Measurements:**

| Measurement | Metric | What it tells us |
| --- | --- | --- |
| Overall division result | Brier and log loss on "Ayes win". **Bar to beat: the best Phase 0.1 baseline, `party-bloc` at 0.0536 Brier over 605 divisions in 2025–26 (`category-rate`: 0.0587).** | Whether the system predicts results |
| Individual votes | Brier and log loss per MP-vote (aye, no or not voting). Accuracy and calibration. | Whether MP models work |
| Party-level votes | Error in each party's aye/no split | Whether party dynamics are captured |
| Rebellions | Precision, recall and AUC for MPs voting against their party majority. Reported separately because party line is a strong baseline. | Whether unusual behaviour is detected (the main reason to build twins) |
| Vote margins | Absolute error in ayes − noes | Whether whipping and turnout are captured |
| Amendments | Brier on amendment and new-clause outcomes | Whether legislative progression is understood |
| Scenario sensitivity | Direction and size of outcome change under controlled perturbations, checked against historical analogues | Whether "what if" answers move sensibly |

S2 must beat S1 on individual votes and rebellion detection to justify itself. S3 must beat S2 to
justify the simulation. Division-level Brier is reported for all three, but with results this
predictable a gain there may be small. Rebellion and margin metrics will separate the systems sooner.

**The whip problem.** Which way a party whipped is the strongest predictor, but it usually isn't
published before the vote. Inferring it from how the party actually voted, as Simparlia does, leaks
the outcome. Pre-vote whip must be estimated from information available beforehand: government or
opposition sponsorship, the party's votes earlier on the same bill, the type of business, frontbench
statements, and published whips where they exist. How well that is estimated should be measured
separately.

## Open questions

1. **Agent design.** There are three options: structured statistical MP models, LLM agents per MP, or
   a hybrid. **We currently lean towards lightweight structured MP models (party, role, rebellion
   history, topic positions estimated from the record), with an LLM used for context.** The LLM
   would read the bill and the news, map the vote to policy areas, extract stated positions and
   flag unusual circumstances, rather than running 650 full LLM personas. This is cheaper, easier to
   audit, and matches the finding that party and record carry most of the signal. Full LLM agents
   can be added as an S2 or S3 variant and must win on the holdout.
2. **Absence and abstention.** In the Commons, not voting is common and meaningful. Should it be
   one outcome or several (paired, absent or deliberate abstention)? The existing data can't tell
   these apart.
3. **Free votes.** These need a separate path, since conscience votes have no whip.
4. **Lords.** This needs its own twins: crossbenchers, bishops, and a different convention on
   Government business.
5. **Collaboration.** Should we contact the Simparlia team before building our own profiles, to share
   evaluation protocol or data?
6. **Ethics and presentation.** How should twins appear publicly, so that model estimates about named
   individuals are clearly labelled and can't be read as statements of fact about them?

## Smallest useful first step: S1 at MP level (built)

`src/tomorrow/parliament/mp_history.py` implements S1 at MP level, run with
`python -m tomorrow.parliament.phase01 --mp-level`. Party lines come from the party-bloc state
model, so they are estimated from earlier divisions and never from the division being forecast.
Who sits and for which party on each day comes from the Members API's membership and party
histories. Each MP's attendance and rebellion rates (overall and by family of business) come
from resolved divisions only, shrunk towards their party's rates. `mp-party-average` gives every
MP their party's pooled rates, which makes it the benchmark for individual records.

First results, on the same 606 holdout divisions in 2025–26 (retrospective backtest):

| Measurement | `mp-history` | `mp-party-average` |
| --- | ---: | ---: |
| Division result, Brier | 0.0536 | 0.0536 |
| Individual votes (aye, no or not voting), 3-way Brier | 0.448 | 0.480 |
| Rebellions, AUC | 0.759 | 0.465 |
| Rebellions, average precision (base rate 1.1%) | 0.028 | 0.010 |

These are the bars S2 must beat on individual votes and rebellions.

**Turnout is not attendance.** The party-bloc model's "not voting" state and turnout are a
threshold on how many of a party's MPs usually vote. They are not an attendance model. The
MP-level model has a real roster, but the records still can't tell absence, pairing, deliberate
abstention and other non-participation apart (open question 2). Neither model's projected counts
should be read as attendance forecasts.
