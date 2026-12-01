# Group Assignment Report

- **Team** (Blackboard group name): Group 1
- **Section**: BBADBA 5A
- **App URL** (on Render): https://connecting-flights-rescue.onrender.com/
- **Final commit** (tag `final`): 891632f

## Summary

When a United flight is running late, some passengers will miss their next flight, and today the airline finds out only after they land. Connection Rescue warns the re-accommodation desk while the plane is still in the air and proposes a plan: keep the booking, rebook, or plan an overnight stay. A prediction model estimates the risk of missing, and a Gemini agent then reads it, checks the schedule and costs, and writes the decision and a message for the passenger. Uncertain or costly cases go to a human.

On January–March 2026 data the model catches slightly more missed connections than a simple rule (78% against 77%) with half the false alarms. That is worth up to about €10 million a year at Chicago O'Hare and Denver under our cost assumptions, and closer to €3 million if only 2% of passengers really miss. We recommend go, with conditions.

## Business case

Connection Rescue is built for the re-accommodation desk of a US airline at a large hub, which decides what happens to passengers when a flight is late. We chose United at Chicago O'Hare (ORD) and Denver (DEN), where the most domestic passengers change planes (45.8% of boardings at Denver and 40.3% at O'Hare are connections, US DOT survey, July 2026). For each passenger who may miss, the desk decides whether to keep the booking, rebook, or plan an overnight stay; our product helps it decide as soon as the late flight takes off.

Without our model, the airline reacts after the passenger has missed the flight. We use two baselines, one for each thing we test. For the whole product, the baseline is today's reactive process, "wait until they miss it": if the product does better than that, it is worth building. For the risk model alone, the baseline is a simple rule a desk agent could apply by hand: flag a passenger when the scheduled connection time, minus the inbound delay, minus the 35-minute minimum connection time, is below zero.

We measure success by missed connections caught before landing, false alarms for the desk, and the net gain in euros (savings from early catches minus the cost of false alarms). We assume about 31,400 connecting passengers a day at the two hubs, 2% of whom miss. A miss handled after landing costs about €225 (a $250 estimate from Switchfly); acting before landing saves 30% of that (our assumption); a false alarm, rebooking someone who would have made it, costs €40 (our assumption). The table shows the yearly profit at both hubs for slightly higher and lower guesses than ours, as a reference in case they are slightly off.

| Saving by acting early | False alarm costs €20 | €40 (our guess) | €60 |
|---|---|---|---|
| 15% | model €5.0M, simple rule €3.9M | model €3.9M, simple rule €1.9M | model €2.9M, simple rule −€0.2M |
| **30% (our guess)** | model €11.0M, simple rule €9.9M | **model €10.0M, simple rule €7.8M** | model €8.9M, simple rule €5.8M |
| 45% | model €17.1M, simple rule €15.8M | model €16.0M, simple rule €13.8M | model €15.0M, simple rule €11.7M |

These figures are an upper estimate: false alarms are counted with the precision measured on our test months, where 8.4% of flight pairs are missed, not the 2% we assume for real passengers. Redone at 2%, the central cell gives about €2.7 million for the model, while the rule loses about €6.4 million. The model still beats the simple rule, but the gain depends on how often passengers really miss.

The scope is United, two hubs and domestic connections, because the public data covers only US domestic flights.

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

Component A is gradient boosting, chosen because it ranked risk better than logistic regression (average precision 0.841 against 0.789). Component B is Gemini Flash (gemini-3.8-flash, with gemini-3.6-flash as backup) at temperature 0. It is an agent because it chooses which tools to call and in what order, and must end with `submit_decision`; it may only offer flights the schedule search returned.

If Gemini is busy or slow, the app retries, tries a backup model, and finally answers with rules and sends the case to review.

From assignments 1, 2 and 3 we reused ideas, not code: the cost-based threshold and review band (2), the Gemini tool-calling agent and LLM judge (3), and the model against baseline comparison (1).

## Data

The raw data is public and official: the US Department of Transportation publishes one row per US domestic flight. We used 15 monthly files from January 2025 to March 2026. They contain nothing about passengers.

Because the data has flights and not passengers, we built the connections: each United flight arriving at a hub is paired with up to three United flights leaving the same hub 35 to 120 minutes later, giving 697,921 connections. A connection is missed if the inbound flight's actual arrival plus 35 minutes is later than the outbound flight's actual departure, or the inbound flight was diverted. The United schedule the agent searches and 17,536 Los Angeles (LAX) connections for the drift demo come from the same source. The model trains on all of 2025 and is tested on January–March 2026.

The key design choice is to avoid leaking the answer. The decision is made when the inbound plane has just taken off, so the model only gets what is known then: its departure delay and taxi time (minutes on the ground before takeoff), the scheduled slack, whether the connecting plane was late on its previous flight, and how busy the hub is. It never sees the arrival delay or the outbound real departure.

There is no personal data anywhere. The input is a connection id such as DEN-317006, so logs and test cases hold no names, emails or ID numbers. The app's dropdown over-represents missed connections (31% against 8.4% in the test months) to make the demo interesting; component A is evaluated on the full test set.

## Evaluation

### Components

Component A is evaluated on the full test set: 133,400 connections from January–March 2026 that the model never saw, using AUC and average precision (how well it ranks risky connections above safe ones) and recall and false alarms at our 40% threshold, close to the 37% risk above which acting early pays off with our costs.

| Model | AUC | Average precision | Misses caught | False alarms per 1,000 connections |
|---|---|---|---|---|
| Simple rule (baseline) | 0.938 | 0.726 | 77% | 37.4 |
| Logistic regression | 0.956 | 0.789 | – | – |
| **Gradient boosting at 40%** | **0.963** | **0.841** | **78%** | **19.1** |

The model beat the rule in each of the six hub-months (for example Chicago in March: AUC 0.937 against 0.911). Its probabilities are reliable (Brier score 0.028, where 0 is perfect; calibration error 0.6 points, the average gap between predicted and real miss rates). At Denver the model is slightly cautious: it predicts 8.3% on average where 7.0% really missed.

Component B, the agent, is judged on the 39 cases below: is the decision right, is the new flight real, did it use its tools in order, and did it follow the cost tool's "act" or "keep" recommendation. Gemini answered 14 cases and was right in 11 (79%); all 14 used the tools correctly and followed the recommendation, and 12 offered a valid flight when acting. The other 25 did not need Gemini: 18 were low risk, 3 used the rules, and the 4 out-of-scope cases were refused, as intended.

### End to end

We wrote 39 cases by hand from real connections in the test months: 20 normal (12 clearly safe, 8 clearly late), 6 hard, 9 review and 4 out of scope. A hard case looks risky but works out, or looks safe but is missed, for example ORD-314712, where the passenger left 56 minutes late but the connecting flight was 79 minutes late too. A review case should go to a person, for example when the last flight of the day is gone. The out-of-scope cases (a lost bag, an international flight, a connection that does not exist, a seat change in Spanish) were refused.

| Kind | Cases | Decision right | Sent to review |
|---|---|---|---|
| Normal | 20 | 100% | 0% |
| Hard | 6 | 33% | 50% |
| Review | 9 | 67% | 56% |
| Out of scope | 4 | 100% | 0% |
| **All** | **39** | **82%** | **21%** |

Against the baselines, using what really happened to the 35 in-scope passengers (17 of whom missed), with the business case's costs:

| Policy | Acted | Misses acted on | False alarms | Misses not acted on | Total cost | Saving vs today |
|---|---|---|---|---|---|---|
| Today (act only after the miss) | 0 | 0 | 0 | 17 | €3,825 | – |
| Simple rule | 15 | 11 | 4 | 6 | €3,243 | €583 |
| **Our product** | 14 | 12 | 2 | 5 | €3,095 | €730 |
| Perfect hindsight | 17 | 17 | 0 | 0 | €2,678 | €1,148 |

The product beats both baselines, but is only one or two cases ahead of the simple rule, so we do not call that solid. The set also has far more misses (49%) than real traffic.

The agent's messages are free text, so an LLM judge (gemini-3.7-flash, not the agent's main model) checks five criteria: accurate, nothing invented, no over-promising, clear and short, no personal data. We labelled 35 messages ourselves; the judge agreed on 34 (97%, Cohen's kappa 0.87), its one mistake being too lenient. It passed 89% of messages; its four failures were two over-promises, an invented meal voucher and a fallback message with the flight number and time left blank.

### Cost and latency

Component A is instant and free. A Gemini call takes a median of 22 seconds (90th percentile 49), uses about 4,200 tokens and costs €0.0056. Only 12% of real connections reach the agent, so the average request costs under €0.001, or about €650 a month at 3,800 agent calls a day (an upper estimate).

## Operations

Every request is logged with a summary of the input, the output of each component, the model and prompt versions, time, tokens, cost and the user's 👍 or 👎. Online, logs go to the free Postgres database Render creates with the app; locally, to JSON files. None of it contains personal data. The Monitoring tab shows KPIs, drift per feature, quality over time and the latest requests.

The drift check compares six continuous features and the risk with a reference set of 40 random Chicago and Denver connections, using the Population Stability Index (PSI), which is near 0 when two groups look alike. With the template's thresholds, 76% of random batches of 20 normal connections raised a false alarm, because with so few inputs a bin is often empty by chance. We added half a count to every bin and set the bar at three times the chance level, tested on 500 random batches of normal connections. The result was 5% false alarms, while every batch of LAX connections was still caught. The feedback alert fires when more than 30% of at least 20 recent ratings are 👎: the agent was right about 82% of the time, so about 18% is normal, and 30% gives 5% false alarms while catching a doubling 75% of the time.

In the drift demo the alert stayed quiet on the 20 normal cases (highest PSI 0.69, threshold 0.9) and fired on the 12 LAX cases (arrivals per hour 2.33 against 1.3).

On 30 November the logs held 78 requests (about 30 of them random connections we rated). 93% of ratings were 👍, so the feedback alert stayed off; median latency was 48 seconds and a request cost €0.004. The drift alert fired, but wrongly: the desk list only shows flights that left 15 or more minutes late, while our reference is a random sample, mostly on time. Against a reference of late connections, desk traffic raises the alert only 2–4% of the time and every LAX batch is still caught. We kept it because our normal test cases include on-time connections; before real use it should come from the desk's own traffic.

## Failures

Seven of the 39 decisions were wrong:

| Cause | Cases | What we did, or would do |
|---|---|---|
| Passenger missed although the risk was under 10%, as the plane lost time in the air | 4 (c25, c26, c31, c33) | Not visible at takeoff, so never flagged |
| Agent acted at a borderline risk (40–44%) and the passenger made it | 2 (c21, c23) | Both went to review. The cost tool assumes a cheap rebooking, so it pushes the agent to act too early even when acting means a hotel night: our first fix |
| Agent kept the booking at 20% risk; the passenger missed by 8 minutes with no later flight | 1 (c27) | Not sent to review. A stricter rule for few minutes to spare would catch it |

Other causes appeared in testing and were fixed: Gemini busy or slow, a rebooking onto the flight being missed, and case c30, on a route with one flight a day. The passenger missed it, so the only option was tomorrow's flight with the same number; the search wrongly excluded it, found nothing, and the message came out with blanks. Only two of the seven wrong decisions went to review, so the review rule does not protect against misses the model cannot see.

## Decision

A case goes to a person when any one of five things is true: the hub is not Chicago or Denver; the risk is between 30% and 50%, where the model is unsure; the decision is an overnight stay, the costliest action; the agent's confidence is low (including every rules-fallback answer); or a safety check fails, such as a flight not in the schedule. We narrowed the band from 30–70%, which meant up to about 1,200 cases a day, too many for a desk. It now covers 2.1% of connections, at most about 650 cases a day across both hubs (an upper estimate, since real passengers miss less often than our flight pairs).

Our recommendation is **go, with conditions**. The model beats the simple rule in every month tested with half the false alarms, our product saved €730 against €583 for the rule on the test cases, the running cost is small, and the guardrails caught the problems testing revealed. The conditions are the following:

- A person approves whatever the review rule flags and always checks overnights; the product was right in only 2 of 6 hard cases.
- The 30% saving, the €40 false-alarm cost and the 2% miss rate must be checked against the airline's real figures.
- Real bookings and seat availability must be connected, since we inferred connections and the agent assumes later flights have seats.
- The drift alert stays on with a reference from the desk's own traffic, and any new hub needs its own model.

We say no-go to fully automatic overnight stays. The product also covers only domestic flights and United.

## Bonus: reinforcement learning

**What it learns.** Our product acts early when the risk is at least 40%. The bandit tests whether a different cut-off would be better, and learns it from outcomes. The best cut-off depends on what acting means: if a later flight is left the same day, rebooking is cheap and a false alarm costs about €15; if not, acting means a hotel night and a false alarm costs about €59. So there is one learner for each hub and situation (Chicago or Denver, rebook or overnight), each choosing between three cut-offs: 30, 35 or 40% for rebooks and 40, 45 or 50% for overnights. All lie inside the 30–50% review band, so a person still checks every case the bandit can change.

**The loop.** When a case arrives, its learner picks a cut-off, and the cost tool recommends acting if the risk is above it. The agent decides and a reviewer approves or corrects it. The "Count the outcome" button then shows what really happened to that passenger and logs the reward, and the next case uses the updated beliefs, so the app visibly changes. The learner uses Thompson sampling: it keeps a belief about how good each cut-off is, draws a random plausible value from each, and uses the best draw. Cut-offs it knows little about still get tried. We chose it over ε-greedy because it needs no tuning and stops exploring once sure, while ε-greedy keeps wasting a fixed share of cases. Exploring means a passenger sometimes gets a cut-off that is probably worse, but only on borderline cases a person reviews anyway.

**The reward** is the cost in euros of what happened, from the business case. Keeping a passenger who makes it costs nothing; keeping one who misses costs €225. Acting on one who misses costs €157.50; acting on one who would have made it costs about €40 (more with a hotel, less for a cheap rebooking). Overridden cases still count, so mistakes are not hidden. It could reward the wrong thing if our costs are wrong or reviewers only check dramatic cases, and in real life it arrives 1–3 hours later, when the plane lands.

**Results.** We replayed January–March 2026 and compared with today's fixed 40% (euros gained per 1,000 connections):

| | ORD | DEN |
|---|---|---|
| Fixed 40%: total value | €4,054 | €3,347 |
| Two cut-offs set in advance (30% rebook, 45% overnight) | +75 | +63 |
| Bandit, while learning | +40 | +59 |
| If delays cost €25/h: set in advance vs bandit | +16 vs +5 | −2 vs +36 |

The gain is small, 1–2%, because the cut-off only matters for the 1% of connections whose risk falls between the cut-offs. Most of it comes from separating the two situations, not from learning. Learning helps when our cost guesses are wrong: if delays cost €25 an hour, the fixed choice at Denver is slightly worse than today while the bandit still gains. It is insurance, not the main source of value.

**Simulated and real.** The replay is simulated: outcomes and schedules are real, but the cost of each action is assumed, and its results give the learners a starting point worth at most 20 cases per cut-off. The real part is 32 outcomes counted in the live app on 30 November, eight per learner, each reweighted because our demo list has far more misses (31%) than real traffic (7–10%). The reviewer corrected the agent in 12 of the 32. They moved every learner (Denver overnight now favours 50%), but 32 clicks show that the loop works, not which cut-off is best.

**Risks.** *Feedback loops:* an override costs €5 in the reward, so a learner could drift towards what reviewers approve, although the outcome carries most of the reward. *Who gives feedback and who doesn't:* only reviewed cases in the 30–50% band whose outcome is revealed teach the learners; passengers and automatically handled cases never do. So the learners never try rebook cut-offs below 30%: 71–81% of those passengers would have made their flight, with no one checking. *Calibration:* the cut-offs are compared with the raw risk. Chicago is calibrated, but in the 30–50% band Denver over-predicts by 8–11 points, and a calibrator fitted on 2025 did not fix it. One learner per hub partly makes up for this, but if the model is retrained or recalibrated, the learners must be reset.

## How to run it

Run `uv sync`, copy `.env.example` to `.env` with a `GEMINI_API_KEY` (with a free key set `GEMINI_MODEL=gemini-3.6-flash`), then `uv run python app.py`. Without a key the app runs on the rules fallback. `check.py` tests everything.

## AI use

We used Claude to write and review parts of the code.
