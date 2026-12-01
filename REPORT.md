# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render):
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

Each of the five members wrote and labelled six cases, giving 30: 14 `normal`, 6 `hard`, 5 `review` and 5 `out_of_scope`. Expected outputs are 15 `monitor`, 10 `review` and 5 `out_of_scope`. Labels follow five review triggers taken from the AI4I failure modes: tool wear above 200 min, heat dissipation (process–air gap below 8.6 K at under 1,380 rpm), mechanical power below 3,500 W or above 9,000 W, overstrain (wear × torque above 11,000, 12,000 or 13,000 for L, M, H), and a `repeat_alert` history. Five cases (r01–r05) are real AI4I rows; the rest are written by hand. Two examples:

- `jc04` (`M,301.0,308.6,1340,44.0,88`, hard): wear is low, but a 7.6 K temperature gap at 1,340 rpm is a cooling risk. Expected `review`.
- `setb04` (`H,299.3,309.8,1540,35.0,200,recent_service`, hard): wear is exactly 200 just after a service, with nothing else unusual. Expected `monitor`.

The baseline is the plant's current fixed limit: review when tool wear is 200 min or more. Product outputs are collapsed to the same three labels (`review`, `priority_review` and `data_review` all count as `review`). Because a missed review means an unplanned breakdown while a false alarm costs a planner a few minutes, the headline metric is review recall, read together with false alarms.

| Metric (30 cases) | Baseline | Product |
| --- | --- | --- |
| Correct | 22/30 | 24/30 |
| Review recall | 3/10 | 9/10 |
| False alarms | 1 | 5 |
| Invalid inputs accepted | 0 | 0 |

The baseline misses 7 of the 10 reviews: every case whose risk is not in tool wear (heat, power, overstrain, alert history). Its one false alarm is `setb04`, at the exact cutoff.

The fault model alone signals the right outcome on 27 of 30 cases, and its output already forces a planner queue for 7 of the 10 expected reviews, independent of Gemini. All 5 invalid records are rejected before scoring. The remaining 18 cases (15 `monitor`, plus `setc04`, `r03` and `na05`) are decided by the routing agent choosing between `monitor` and `review`. Where Gemini had a real choice and answered (13 cases), it chose correctly 12 times; the miss is `r03`. On the other 5 of those 18 cases the Gemini call failed (4 network timeouts, one HTTP 503) and the pipeline fell back to `review`. All 5 were routine readings, which is where every product false alarm comes from. The product therefore trades the baseline's 7 missed reviews for 1, at the price of 4 extra false alarms, all caused by API failures rather than wrong decisions.

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

### Monitoring

#### Quality signal

The Monitoring tab tracks the share of requests sent to a person over time, meaning any queue other than routine monitoring (review, priority review or data review). This is the signal that matters most for a maintenance planner, because every reading sent to review takes their time. On normal readings the fault model alone pushes roughly one request in six into review, and Gemini can add a few more. If that share climbs well above its usual level, either the machines are behaving differently or the agent is failing. With no key or an API error the pipeline falls back to review, so an outage also shows up here.

#### Drift check

We monitor tool wear (`wear_min`). Wear is the reading most closely tied to tool wear failures, and a plant that stops replacing tools on time would show it here first. Readings with wear up to 253 minutes are still inside the model's training range, so the model's own out of range rule does not catch this kind of shift. The drift check does.

The reference set is 60 normal readings sampled with a fixed seed from the AI4I rows the fault model was trained on (the first 70% of the dataset, machine failure equal to 0). None of them are in the evaluation cases. Their median wear is 117 minutes.

We compare live readings against the reference using the population stability index (PSI). The reference wear readings are split into five slices with an equal number of readings in each, and PSI measures how far the live readings have moved away from an even spread across those slices. PSI is still calculated and shown for the other features, but only tool wear can raise an alert.

We changed one thing in the template's PSI. It gave an empty slice a tiny floor value, so if one of the five slices happened to be empty in a small sample of normal readings, that alone added about 1.5 to the score and caused false alarms. We now add half a count to every slice on both sides, which removes that effect.

#### Alert rules and thresholds

**Drift alert.** It fires when the PSI for tool wear is above 0.4 and also more than three times the PSI that chance alone would give for the sample sizes involved. The second condition matters because small samples move PSI a lot by chance. We chose these values from simulations of AI4I like readings with 60 reference readings. With them, the alert fired on fewer than 1 in 100 windows of normal readings, and on every window of 12 readings with wear between 205 and 250 minutes. The template's original setting (0.25 and twice the chance level) fired on about 6% of normal windows, which would make planners stop trusting it.

**Review share alert.** It fires when more than 40% of the last 100 requests went to review, once there are at least 20 requests. Normal traffic sits well below this, while a shift towards worn tools or an agent outage pushes it above. In our simulations, readings with wear between 205 and 250 minutes sent close to half of the requests to review before Gemini made any choice.

#### Drift demo

`main.py drift-demo` compares the 14 normal cases from `eval/cases.csv` and 12 deliberately shifted readings from `eval/shifted.csv` against the reference. The shifted readings have normal temperatures, speeds and torques, but tool wear between 205 and 250 minutes.

| Input set | Median wear (min) | Wear PSI | Threshold | Result |
|---|---|---|---|---|
| Reference (60) | 117 | | | |
| Normal cases (14) | 108 | 0.051 | 1.057 | Quiet |
| Shifted readings (12) | 226 | 2.131 | 1.2 | Alert |

The alert stayed quiet on the normal cases, with PSI about twenty times below the threshold, and fired on the shifted readings at almost twice the threshold. None of the unmonitored features crossed their thresholds in either set.

#### Limitations

The reference and the shifted readings both come from a synthetic dataset, so we have not seen how real sensor data drifts. With samples this small the check can only catch large shifts. A slow increase in wear over weeks would take longer to show. PSI also reacts to a shift in either direction, so a drop in wear would raise the same alert even though it is not a risk. Finally, the review share alert cannot tell drift apart from an agent outage on its own. The planner needs to read it together with the drift table and the agent status.

## Failures

| Cause | Cases | Count |
| --- | --- | --- |
| Gemini call failed, fallback sent a routine reading to `review` | `jc01`, `setc01`, `setc02`, `setc03`, `na03` | 5 |
| Fault model scored a tool-wear failure low, agent kept it in `monitor` | `r03` | 1 |

The fault model barely reacts to tool wear: `r03` (wear 214) scores 0.069 and `na05` (wear 232) scores 0.000, both under the 0.08 review threshold. In AI4I, tool-wear failures happen at a random point between 200 and 240 min, so the tree learns little from wear alone. The agent rescued `na05`, whose `repeat_alert` flag it read as a reason to escalate, but `r03` has no such context and stayed in `monitor`. Fix first: make wear above 200 min an explicit review trigger in `routing_agent.route`, so the agent is not offered `monitor` for it. It removes the only missed review, the costliest error. Second: retry a failed Gemini call once before falling back, which should remove most of the false alarms.

## Decision

*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

## Bonus: reinforcement learning

*Delete this section if you did not do it. The loop (feedback → reward → update → behaviour), the reward and what it could reward by accident, the exploration strategy and its cost, the evidence from real logs (and which part was simulated), the risks.*

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

## AI use

*What you used and how, or "none".*

- Product evaluation (Nico): Claude helped draft the scoring rules in `evaluate.py`, check the 30 labels against the failure rules, and draft this Evaluation section. The cases, labels and conclusions were reviewed by the team.
- Monitoring: Claude helped write the code changes in monitor.py. Raad chose the signals, reviewed the thresholds, ran the drift demo and edited the text.
