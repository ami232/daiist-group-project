# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): https://connecting-flights-rescue.onrender.com/
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Summary

<!-- This section here is not required but its like an executive summary -->

When a United flight is running late, some passengers on it will miss their next flight. Today the airline finds out only after they land. Connection Rescue warns the re-accommodation desk while the plane is still in the air and proposes a plan: keep the booking, rebook on a later flight, or plan an overnight stay.

It works in two steps. Step 1 is a prediction model that says how likely the passenger is to miss the connection. Step 2 is an AI agent (Gemini) that reads that risk, checks the schedule and the costs, and writes the decision and a message for the passenger. Uncertain or costly cases go to a human.

On January–March 2026 data the model beats a simple rule: it catches slightly more missed connections (about 78% against 77%) with half the false alarms. Under our cost assumptions that is worth about €10 million a year across Chicago O'Hare and Denver. Our recommendation is go, with conditions (see Decision).

## Business case

Connection Rescue is built for the re-accommodation desk of a US airline at a large hub, the team that decides what happens to passengers when a flight is late. We chose United at Chicago O'Hare (ORD) and Denver (DEN), because these are the two United hubs where the most domestic passengers change planes: 45.8% of domestic boardings at Denver and 40.3% at O'Hare are connections, according to the US Department of Transportation's ticket survey of July 2026. When a flight is late, some of its passengers will miss their connecting flight. The desk has to decide what to do for each of them: keep their booking, move them to a later flight, or plan an overnight stay. The sooner it decides, the better. Our product helps the desk decide as soon as the late flight takes off, long before it lands.

Without our model, the airline reacts after the passenger has already missed the flight. United does have a tool called ConnectionSaver that can hold a departing flight for small delays, but for anything bigger the rebooking still happens after the miss, with a stressed passenger and fewer options. That reactive process is our end-to-end baseline. For the prediction step alone we use a second, simpler baseline: a simple rule that a desk agent could apply by hand. The rule says to flag a passenger when the scheduled connection time, minus the inbound flight's departure delay, minus the 35-minute minimum connection time, is below zero.

We measure success by how many missed connections are caught before landing, how many false alarms the desk has to deal with, and the value in euros of the two together. These calculations are based on several assumptions. About 31,400 connecting passengers a day pass through the two hubs, and we assume 2% of them, about 629 a day, miss their connection. A miss handled after landing costs the airline about €225 (an estimate of around $250 from the industry provider Switchfly). We assume that acting before landing saves 30% of that cost, and that a false alarm, rebooking someone who would have made it, costs €40. Together they imply a break-even point of 37%: acting early pays off only when the chance of a miss is above that level. With these assumptions, the model gives the airline a profit of about €9.99 million a year at Chicago and Denver, against about €7.81 million for the simple rule. Two of the numbers behind this are our own estimates (the 30% saving and the €40 false-alarm cost), so this is an estimate and not a forecast. The table below shows what happens if they are wrong.

*TODO: add a range (for example, a 15–45% saving) to show how much the conclusion depends on it.*

| Saving by acting early | False alarm costs €20 | €40 (our guess) | €60 |
|---|---|---|---|
| 15% | model €5.0M, rule €3.9M | model €3.9M, rule €1.9M | model €2.9M, rule −€0.2M |
| **30% (our guess)** | model €11.0M, rule €9.9M | **model €10.0M, rule €7.8M** | model €8.9M, rule €5.8M |
| 45% | model €17.1M, rule €15.8M | model €16.0M, rule €13.8M | model €15.0M, rule €11.7M |

We limited the scope on purpose: United only, two hubs, and domestic-to-domestic connections. The public flight data covers only US domestic flights, so connections to international flights cannot be labelled, and a new hub would need its own data.

## Architecture

The product chains two AI components from different parts of the course: a tabular machine-learning model (component A) whose output feeds an agentic LLM (component B).

```
pick a connection (e.g. DEN-317006)
        │
        ▼
┌───────────────────────────┐
│ A. Risk model (tabular ML)│  gradient boosting, scikit-learn
│ 14 features known when    │  → risk of missing (0–100%)
│ the inbound plane takes   │  → estimated arrival
│ off                       │  → minutes to spare
└─────────────┬─────────────┘
              │  risk < 20% and minutes to spare ≥ 0?
              │  yes → "keep", no AI call (saves cost and time)
              ▼  no
┌───────────────────────────┐
│ B. Rebooking agent (LLM)  │  Gemini Flash with four tools
│  1 rebooking_policy       │
│  2 compare_costs          │  → decision: keep / rebook / overnight
│  3 find_next_flights      │  → message for the passenger
│  4 submit_decision        │  → confidence
└─────────────┬─────────────┘
              ▼
      review rule → handled automatically, or sent to a person
              ▼
      log of the request (+ 👍/👎) → Monitoring tab
```

To see how one request flows, take a real example from our tests. The desk picks a Denver connection: flight UA1607 from Indianapolis left 52 minutes late, and the passenger is due on UA480 to Columbus at 10:05. Component A turns the flight's data into a risk of missing the connection: 73%. Because that is high, the case goes to the agent. The agent first calls a tool that returns the rebooking rules, then a tool that compares the expected cost of waiting against acting now, then a tool that searches the real schedule for later flights to Columbus. It finishes by submitting its decision: rebook on UA423 at 18:10, with a friendly message to the passenger. The review rule finds nothing unusual, so the case is handled automatically. The whole request took 23 seconds and cost €0.0054.

We chose gradient boosting for component A because it ranked risk better than logistic regression (average precision 0.841 against 0.789). For component B we use Gemini Flash (gemini-3.8-flash, with gemini-3.6-flash as a backup) at temperature 0. It is an agent as it chooses which tools to call and in what order, and it must end by calling submit_decision, so its answer always arrives in a fixed structure. It may only offer flights that the scheduled search returned.

Several safety nets came out of our testing. If Gemini is busy or slow, which happened in the first real runs, the app retries once, then tries the backup model, all within 60 seconds. If that also fails, a rules-based version of the same logic answers and the case goes to review. A connection with a low risk but no minutes to spare, for example because the connecting plane is itself late, still goes to the agent, since one test case had 33 minutes too little but a risk of only 15%. Finally, the flight the passenger is about to miss is never offered as the new flight, because one simulated run did exactly that.

From assignments 1,2 and 3 we reused some ideas from them rather than the code: the cost based threshold and human review band from Assignment 2, the Gemini tool calling agent and the LLM judge evaluation with humans labels from Assignment 3, and the tabular model versus baseline comparison from Assignment 1.

## Data

The raw data is public and official: the US Department of Transportation's Bureau of Transportation Statistics publishes one row per US domestic flight, with scheduled and actual times, delays, cancellations and diversions. We used 15 monthly files from January 2025 to March 2026, about 28–31 MB each, which are too large for the repo. They contain flights and plane registrations, but nothing about passengers.

Because the data has flights and not passengers, we built the connections ourselves. We pair each United flight arriving at a hub with up to three United flights leaving the same hub between 35 and 120 minutes later; each pair is a connection a passenger could have been on. The result is 697,921 connections (321,331 at Chicago, 376,590 at Denver). A connection counts as missed if the inbound flight's actual arrival plus 35 minutes is later than the outbound flight's actual departure, or if the inbound flight was diverted to a different airport. We left out cancelled flights, arrivals before 05:00, and regional partners that fly under another airline's code. Two smaller datasets come from the same source: the schedule of United departures (about 249,000 flights), which the agent searches for later flights, and 17,536 connections at Los Angeles (LAX), which we use only for the drift demo.

The most important design choice is to avoid leaking the answer. The decision is made when the inbound plane has just taken off, so the model only gets what is known at that moment: the plane's departure delay and taxi time, the scheduled slack, whether the connecting plane's previous flight was late, and how busy the hub is. It never sees the inbound flight's arrival delay or the outbound flight's real departure. We did not give the model the month or the date. This way it reacts to what is happening on the day, such as late departures and a busy hub, and not to the time of year.

There is no personal data anywhere in the project. The app's input is a connection id such as DEN-317006, so the logs and the test cases contain no names, emails or ID numbers.

*TODO: confirm this once the final logs and eval/cases.csv are written. One caveat: the sample used in the app's dropdown (3,600 connections) deliberately over-represents missed connections, about 31% against 8.4% in the real test months, so that the demo shows interesting cases. The evaluation always uses the full test set instead.*

## Evaluation

### Components

*Each component on its own: the metric, the result, the test data and its size.*

### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

Every request is logged with a summary of the input (the connection id, the flights and the delay), the output of each component (risk, decision, flight, message, confidence and review reasons), the model and prompt versions, the time it took, the tokens and cost, and the user's 👍 or 👎. Online, logs go to a free Postgres database that Render creates with the app, so they survive restarts; on a laptop they go to JSON files. None of it contains personal data.

The Monitoring tab shows a summary table (requests, share sent to review, share of 👎, median latency, mean and total cost), three quality signals over time (share sent to review, share of 👎 and mean confidence), a drift table, and any alerts.

The drift check asks whether today's inputs look different from the ones we tested with. It compares six continuous features (scheduled slack, departure delay, flight time, distance, recent delay at the hub, scheduled arrivals per hour) and the risk itself against a reference set of normal Chicago and Denver connections. It uses the Population Stability Index (PSI), a number that is near 0 when two groups look the same and grows as they move apart. We left out features with five or fewer distinct values, because the check treats them as categories and any new value then looks like drift, which would cause false alarms. For the drift demo we use LAX connections from the same months as the test. Los Angeles has different flight lengths, congestion and weather, but the same season, so any shift comes from the airport and not from the calendar.

*TODO: fill eval/reference.csv and eval/shifted.csv, then run main.py reference.*

The alert fires when a feature's PSI is above 0.25 and also above twice the PSI that chance alone would produce for the sample sizes. The second condition matters because with small samples PSI is high even when nothing has changed. A second rule fires when more than 40% of the recent rated requests are 👎. These are the template's starting values.

*TODO: justify the final thresholds (how many false alarms we accept, and how large a shift has to be before it matters to the desk) and change them in monitor.py if you tuned them.*

*TODO: run main.py drift-demo, paste its table, and report that the alert stays quiet on normal inputs and fires on the shifted ones, with the false-alarm rate on normal inputs.*

## Failures

*TODO: after the end-to-end run, group the wrong cases by cause with counts. Testing has already shown us the main causes, and the table lists them with what we did about each.*

| Cause | Where | What we did, or would do |
|---|---|---|
| Gemini busy (503) or slow (504) | Hand-off to component B | Retry, backup model, rules fallback; the logs record which model answered |
| Low risk but no minutes to spare (the connecting plane was late too) | Hand-off from A to B | The agent is now also called when there are no minutes to spare |
| Agent rebooked a passenger onto the flight being missed | Component B | That flight is never offered, and any flight not in the schedule goes to review |
| Overnight chosen while the passenger still had a 56% chance of making it | Component B | Overnights always go to review; a future option is "keep the booking with an overnight plan ready" |
| Rebooked flight leaves hours later | Data | The schedule holds only United's own flights, not partner airlines |

The first thing we would fix is the overnight decision at borderline risk, because it is the most expensive wrong call. The cost tool assumes a cheap rebooking and not a hotel night, so it pushes the agent to act too early in those cases.

## Decision

A case goes to a person when any one of five things is true: the hub is not Chicago or Denver, so the model was not trained there; the risk is between 30% and 50%, where the model is unsure; the decision is an overnight stay as it is the costliest action; the agent's confidence is low, which includes every answer from the rules fallback; or a safety check fails, such as a flight that is not in the schedule. The 30–50% band is centred on the 40% threshold. We narrowed it from 30–70%, which covered 3.9% of connections and up to about 1,200 cases a day, too many for a desk.

The band alone covers 2.1% of connections, which is at most about 650 cases a day across the two hubs, with a few more from overnights, low-confidence answers and untrained hubs. This is an upper estimate. Our flight pairs are missed more often (8.4%) than real passengers overall (2% in the business case), so real volume should be much lower.

Our recommendation is to deploy but with conditions. The evidence in favour is clear: the model beats the simple rule in every month we tested, with half the false alarms at the chosen threshold; the profit under our assumptions is large (about €10 million a year, €2.2 million more than the rule) while the running cost is negligible; and the guardrails and the review rule caught the problems that testing revealed. The conditions come from what we could not prove. The product should start as decision support, with a person approving whatever the review rule flags and always checking overnights, until the end-to-end results show how often the agent's decisions are right (TODO). The 30% saving and €40 false-alarm cost must be checked against the airline's real figures, because the break-even depends on them. The airline should connect real bookings and seat availability, since we inferred connections from flight pairs and the agent assumes later flights have seats. The drift alert must stay on, and any new hub needs its own model, as the Los Angeles demo shows. Finally, if the desk needs faster answers than 20 to 30 seconds, the agent's speed has to be improved first.

Other limitations to keep in mind is that we didn't include seats avaliable, we only use domestic flights, United airlines only, no passenger details such as status, bags or fares, and an estimated arrival that is the scheduled arrival plus the departure delay, which is cautious because planes often recover some time in the air.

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

Run uv sync, copy .env.example to .env and paste a GEMINI_API_KEY, then start the app with uv run python app.py; it opens at http://127.0.0.1:7860. With a free Gemini key, set GEMINI_MODEL=gemini-3.6-flash in .env, because the newest model is often busy on free keys and answers slowly. Without any key the app still runs, using the rules fallback. To check everything, run uv run python main.py reference, then evaluate, then drift-demo, and finally uv run python check.py. No downloads are needed: the model, the built dataset and the sample data are in the repo, and the raw BTS files are needed only to rebuild the dataset with data_prep/build_connections.py. The online app uses the team's paid Gemini key and goes to sleep after 15 minutes without visits, so it should be opened a few minutes before use.

## AI use

We used Claude to brainstorm the project idea (about 30 ideas over several rounds) and to write and review parts of the code.

For the reinforcement-learning bonus, Moritz used Claude (Claude Code) to write `bandit.py`, `data_prep/simulate_bandit.py`, the RL changes in `pipeline.py`, `app.py`, `logbook.py` and `ui/desk.py`, and a first draft of the bonus section. The design choices (what to learn, the reward, the arms, keeping every arm inside the review band) were reviewed and decided by the team.
