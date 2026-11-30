# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): https://connecting-flights-rescue.onrender.com/
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

*Who uses it, which decision or task it supports, what happens today without it (the baseline), the success metric, and a rough value in euros with the assumptions behind it.*

## Architecture

*The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

## Data

*Where each component's data comes from, with links, licences and sizes. Confirm that there is no personal data in your inputs or logs.*

## Evaluation

### Components

*Each component on its own: the metric, the result, the test data and its size.*

### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

## Failures

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

## Decision

*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

## Bonus: reinforcement learning

*Draft (Moritz). Every number below comes from `uv run --with matplotlib python data_prep/simulate_bandit.py` (about a minute): `eval/bandit_value.csv`, `eval/bandit_learners.csv`, `eval/bandit_sim.csv`, `eval/bandit_unreviewed.csv`. The real-log numbers are filled in after the team has used the live app.*

**What it learns.** The act-now cut-off: above which risk the desk acts before the passenger lands instead of keeping the booking. The right cut-off depends on what acting would mean, and that is known when the decision is taken. If a same-day flight is left, acting is a cheap rebooking (a false alarm costs about €15). If not, acting means a hotel night (about €59). So there is one Thompson-sampling learner per hub and **context**: ORD/rebook, ORD/overnight, DEN/rebook, DEN/overnight. The arms are 30 / 35 / 40% for rebook and 40 / 45 / 50% for overnight. Code: `bandit.py`, simulator: `data_prep/simulate_bandit.py`.

**The loop.** A case comes in → its context is looked up in the schedule → that learner samples a cut-off → the agent's `compare_costs` tool recommends "act" if risk ≥ cut-off, and `flagged` and the rules fallback use the same number → the agent decides → if the case is in review, the reviewer approves or overrides it in the app → "Show what happened" reveals the real outcome of that historical connection and logs the reward in the `rewards` table → the next case's cut-off is sampled from the updated beliefs. The beliefs are rebuilt from the logs on every request, so they survive Render restarts. The App tab shows the cut-off, the context and the chance that each cut-off is best; the Monitoring tab shows the four learners. Evaluation and the drift demo keep the cut-off fixed at 40% (`RL_FIXED_CUTOFF` changes it), so they stay reproducible.

**Where it acts.** Every arm lies within the review band (30–50%), so the bandit only changes recommendations that a person checks, and the human stays in the loop while it learns. Lower rebook cut-offs (20–25%) would earn more: at ORD about €145 instead of €75 per 1,000 connections, at DEN almost nothing (`eval/bandit_unreviewed.csv`). But they would rebook passengers without review, and 71–81% of those passengers would have made their original flight, leaving 2–3 hours later for nothing. We left that out; it is the team's decision for later.

**The reward**, in euros, using the business case's costs as expected values:

| | Passenger made it | Passenger missed |
|---|---|---|
| Keep the booking | 0 | −225 (handled after landing) |
| Act now | −40 × this action's cost ÷ average action cost | −157.50 (225 × 0.7, handled early) |

The cost of the action itself is €15 handling, plus €10 for each hour the new flight leaves later, or €195 for an overnight when no flight is left that day (our assumptions). It is wasted only when the passenger would have made it, so it only changes the false-alarm cost, which still averages €40. The average (€131) was fixed once on 2025 data and is never refit on the logs; refitting it would pull every arm back onto the business case. A reviewer's override costs €5 more and is still credited to the arm, because the policy being learned is "recommend X, and a person may override it". Dropping overridden cases would make the worse arm look better.

*Why a bandit and not full information:* whether the passenger missed is observable whatever we do, but the real cost of acting (which flight, whether a hotel was needed) is only seen for the action actually taken.

*What it could reward by accident:* if the €40 / 30% / hotel assumptions are wrong, it learns the wrong cut-offs, efficiently. Only cases that are revealed count, so a desk that only clicks the dramatic cases would bias it. The reward arrives when the inbound flight lands (1–3 hours in production; instant in the demo).

**Exploration: Thompson sampling** (a Gaussian posterior on each arm's mean reward). It has no tuning knob, it copes with little data, and it explores less as it becomes sure; ε-greedy would keep wasting a fixed share of cases. Its cost is already inside the result below: the bandit's numbers are what it *earned while learning*, starting from nothing. For the passenger, exploring means a different recommendation on a borderline case that a person reviews anyway.

**Is it worth it?** A replay of Jan–Mar 2026, in time order, 30 runs, learning from the chosen arm only and starting from nothing. Euros per 1,000 connections at each hub (`eval/bandit_value.csv`):

| Policy, gain vs fixed 40% | ORD | DEN |
|---|---|---|
| Fixed 40% for everything (today): total value | €4,054 | €3,347 |
| Two cut-offs set in advance: each context's break-even risk from our assumed costs, measured on 2025 (19% for rebooks, so the 30% floor; 47% for overnights, so 45%) | +€75 (+1.8%) | +€63 (+1.9%) |
| Bandit, earning while it learns | +€40 (+1.0%) | +€59 (+1.8%) |
| Best cut-offs in hindsight | +€75 (+1.8%) | +€88 (+2.6%) |

The gains are small, about 1–2% of value or €0.1–0.2M a year at the business case's €9.99M, because the cut-off only matters for the 1% of connections where the arms disagree. Per learner: `eval/bandit_learners.csv`.

**When does learning pay off?** We replayed the same months with true costs that differ from our assumptions. The rule set in advance keeps the assumed costs; the bandit learns from the true ones. Gain vs fixed 40%, euros per 1,000 connections:

| True costs | ORD: set in advance | ORD: bandit | DEN: set in advance | DEN: bandit |
|---|---|---|---|---|
| As assumed (€10/h, hotel €180) | +75 | +40 | +63 | +59 |
| Cheaper hotel (€100) | +41 | +16 | +21 | +7 |
| Dearer hotel (€300) | +124 | +98 | +126 | **+171** |
| Dearer delays (€25/h) | +16 | +5 | −2 | **+36** |
| Free delays (€0/h) | +113 | +71 | +106 | +87 |

The bandit beats the rule set in advance in 2 of 10 cases, both at Denver, where the risk score also drifted (Matias's calibration check: about 9 points too high in 2026). When delays cost more than we assumed, the rule set in advance ends up *worse than today*, while the bandit still gains. Elsewhere, a rule set in advance is as good or better over three months, because the bandit pays to explore.

Honest notes:
- *Most of the gain comes from the context, not from the learning.* Splitting cut-offs by "cheap rebooking" vs "hotel night" is the real improvement.
- *Learning pays off when assumptions are wrong and something drifts at the same time*, as at Denver. It is insurance, not the main source of value. Over a longer period it would pay off more often; our three test months cannot show that.
- *An earlier version without the context* (one cut-off per hub) gained nothing. Its arms differed by only €1–3 per case, and exploring cost more than it found.
- *Recommendation:* launch with the two cut-offs set in advance (30% rebook, 45% overnight) as the bandit's starting point, and let it adapt from there. This is a team decision (Tomás).

It also changes the case from testing where the agent sent a Chicago passenger at 44% risk straight to a hotel (PROCESS.md). The ORD/overnight learner favours 45%, so the recommendation becomes "keep", the cheaper choice on average for a passenger with a 56% chance of making it. With the real Gemini agent (30 Nov), it kept the booking, the case went to review (risk in the band), and the revealed outcome was a **miss**: reward −€225 instead of −€157.50. Right on average, wrong for this passenger, and caught by the review band. It is our example of a case the product gets wrong.

**Simulated vs real.**
- *Simulated:* the replay above. Action costs come from the real schedule: the earliest same-day flight after estimated arrival + 35 min, as the agent searches for it, otherwise an overnight. The learners settle where the full-information answer is (`eval/bandit_sim.png`), with some wobble where the arms are close (DEN/rebook differs by about €3 per case across all three arms). The replay's average per arm is the app's warm start, worth at most 20 cases per arm, so that real clicks can move it.
- *Real:* [N] outcomes revealed in the live app, by [who], [dates]. Each is weighted by real share ÷ demo share of its outcome, because the demo sample has about 31% misses against 7–10% in reality (DECISIONS.md #24). [Result: how P(best) moved.] Tens of clicks show that the loop works, not which cut-off is best.

**Risks.**
- *Few informative cases:* about 1% of connections teach the learners anything, spread over four learners. In the demo a handful of clicks swings the beliefs, and an arm that happens to see only misses cannot be corrected by weighting.
- *Who gives feedback:* only revealed and reviewed cases count.
- *Calibration:* the learners partly make up for Denver's drift; if it goes away, the best arm moves and the learner has to follow, which it does more slowly the more confident it is.
- *Feedback loop:* in production, the cost of an action not taken is never seen.
- *Assumed costs:* the per-action costs (€10 per hour, €195 per overnight) are assumptions, and the size of the gain depends on them; only live costs can teach the learners something new.

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

## AI use

*What you used and how, or "none".*
