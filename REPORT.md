# Group Assignment Report

- **Team** (Blackboard group name): Group 9
- **Section**: BBADBA 5B
- **App URL** (on Render): https://maintenance-triage-h3sh.onrender.com/

## Business case

A maintenance planner uses the app to decide which machine readings can stay in routine monitoring and which need a closer look. Today the plant uses a fixed rule that sends a reading to review when tool wear reaches 200 minutes, and rejects invalid records. We measure success by review recall, meaning how many readings that need review are actually caught, read together with false alarms and the number of readings sent to a person.

On our 30 cases the app caught 9 of the 10 readings that needed review, while the baseline caught 3, and it sent 10 more readings to a person. To put a rough value on this, we work per 1,000 machine readings:

- **Fault rate:** 3.4%, the failure share in the [AI4I dataset](https://doi.org/10.24432/C5HS5C) (339 of 10,000), so about 34 faults.
- **Extra faults caught:** the app's recall is 60 points higher (90% against 30%), so about 20 more faults.
- **Cost of a stop:** about €900 an hour, the low end of the [$1,000 to $3,000 an hour](https://www.mrpeasy.com/blog/production-downtime) reported for small manufacturers.
- **Planner time:** €23 an hour, the [average for a planner in Spain](https://www.erieri.com/salary/job/facility-planner/spain).
- **Our assumptions:** a missed fault causes up to a one hour stop, and each extra review takes 3 minutes.

The extra reviews come to about 333, or 17 planner hours, costing about €380. If every missed fault caused a one hour stop, the 20 extra faults caught would be worth about €18,000, for a net value of roughly €17,600. If only one in ten did, they would be worth about €1,800, for a net value of roughly €1,400. API costs are close to zero on Gemini Flash-Lite. Either way, the extra review time costs far less than the stops it can prevent.

These figures are rough. Our cases were built to test difficult readings, so the measured recall may not hold on real traffic, and the AI4I fault rate is high for a real machine. The value depends most on the real fault rate and how often a missed fault stops the line, which is why we propose measuring both in a pilot.

## Architecture

```mermaid
flowchart LR
    A["Machine readings"] --> B["Fault score"]
    B --> C["Gemini queue selection"]
    C --> D["Suggested queue"]
    C --> E["Request log"]
```

The first component is a compact decision tree fitted on AI4I data. It evaluates sensor readings, tool wear, product variant, and derived features such as estimated mechanical power. Its outputs are a score for ranking readings and a flag for readings outside the training ranges. Invalid inputs are rejected before either AI component is used.

The second component is Gemini Flash-Lite. It receives the score, the range flag, maintenance context, and the queue choices allowed by the routing rules. A low-scoring reading can stay in routine monitoring or go to review. A score of at least 0.25 allows only priority review, and a reading outside the training ranges allows only a sensor data check. Gemini returns a queue ID through a function call, and the app renders a fixed description. Missing keys, API errors, and invalid responses produce a labelled manual review fallback. The app displays the outcome as a recommendation for the planner.

We did not reuse code from assignments 1–3.

## Data

The [AI4I 2020 Predictive Maintenance dataset](https://doi.org/10.24432/C5HS5C) contains 10,000 synthetic readings and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The final tree was fitted on the first 7,000 rows. The last 3,000 form the held-out model evaluation. The five AI4I rows in the product evaluation come from this held-out portion. Product identifiers and fault type flags are excluded from model inputs. The app uses numeric readings, a variant code and optional maintenance context. Logs store parsed features and fixed status fields without storing the original input text or personal details. Gemini receives the fault assessment and approved context.

## Evaluation

### Components

Three tree settings were compared on the validation slice before the selected model was refitted. On 3,000 held-out rows, with 61 faults, the exported model achieved average precision of 0.814. At the 0.25 cutoff, precision and recall were both 77.0% (47 true positives, 14 false positives and 14 misses). When each method could flag only 60 readings, the tree caught 47 faults and the sensor-limit rule caught 41. At the 0.25 cutoff, the model caught 3 of 15 labelled tool-wear faults. These results cover the synthetic benchmark. See [training results](data/risk_evaluation.json) and [the audit](data/risk_audit.json).

For Gemini, the saved v1 evaluation found 12 correct decisions out of 13 answered cases where Gemini could choose between review and monitoring. Enrique reported four successful live smoke checks separately for the v2 router. The 30-case evaluation below is for v1.

### End to end

The team assembled 30 cases: 14 `normal`, 6 `hard`, 5 `review` and 5 `out_of_scope`. Expected outputs are 15 `monitor`, 10 `review` and 5 `out_of_scope`. Labels follow five review triggers taken from the AI4I failure modes: tool wear above 200 min, heat dissipation (process–air gap below 8.6 K at under 1,380 rpm), mechanical power below 3,500 W or above 9,000 W, overstrain (wear × torque above 11,000, 12,000 or 13,000 for L, M, H), and a `repeat_alert` history. Five cases (r01–r05) are rows from the synthetic AI4I dataset. The other cases are constructed examples written by the team. Two examples:

- `jc04` (`M,301.0,308.6,1340,44.0,88`, hard): wear is low, but a 7.6 K temperature gap at 1,340 rpm is a cooling risk. Expected `review`.
- `setb04` (`H,299.3,309.8,1540,35.0,200,recent_service`, hard): wear is exactly 200 just after a service, with nothing else unusual. Expected `monitor`.

The baseline is the team's fixed-limit baseline: review when tool wear is 200 min or more. Product outputs are collapsed to the same three labels (`review`, `priority_review` and `data_review` all count as `review`). Because a missed review may leave a fault unchecked and a false alarm takes planner time, the headline metric is review recall, read together with false alarms.

| Metric (30 cases) | Baseline | Product, recorded v1 run |
| --- | --- | --- |
| Correct | 22/30 | 24/30 |
| Review recall | 3/10 | 9/10 |
| False alarms | 1 | 5 |
| Invalid inputs accepted | 0 | 0 |
| Sent to review | 4 | 14 |

The baseline misses 7 of the 10 reviews: every case whose risk is not in tool wear (heat, power, overstrain, alert history). Its one false alarm is `setb04`, at the exact cutoff.

The model and input validation signal the expected outcome on 27 of 30 cases. The model forces a planner queue for 7 of the 10 expected reviews, and all 5 invalid records are rejected before scoring. On 18 cases, Gemini could choose between `monitor` and `review`. It answered 13 and chose correctly 12 times. Across all 25 valid inputs, Gemini returned 17 valid responses and 8 fell back to manual review. Five fallbacks were on routine cases, causing all five product false alarms. The other three fallbacks were on cases already expected to go to review. These results come from the committed [v1 results file](eval/results.csv).

### Cost and latency

| Stage in recorded v1 run | Requests | Median latency | Mean tokens per request |
| --- | ---: | ---: | ---: |
| Fault model and parsing | 25 valid | <0.001 s | 0 |
| Gemini routing, including fallbacks | 25 valid | 2.269 s | 139.0 |
| Full product, including rejected inputs | 30 | 0.968 s | 115.8 |

The run logged 3,475 tokens in total. The eight fallback cases had a median latency of 20.08 seconds. The recorded API cost was €0 under the free-tier assumption. Monthly API costs remain at €0 while usage stays within the applicable free quota. Staff time for manual review is a separate cost. The median timings use different groups of requests and should not be added together.

## Operations

For each request, the app logs the parsed features, both component outputs, model and prompt versions, latency, Gemini tokens, and cost. The thumbs-up/down buttons save feedback against the request ID.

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

The fault model barely reacts to tool wear in these examples: `r03` (wear 214) scores 0.069 and `na05` (wear 232) scores 0.000, both under the 0.08 review threshold. The agent escalated `na05` with the `repeat_alert` context; `r03` stayed in `monitor`. A separate wear trigger is an option to evaluate with the planner. In the 3,000-row holdout audit, an experimental 200-minute override caught 13 additional faults but also flagged 165 additional nonfault rows. The v2 router retries selected HTTP gateway/server errors once and uses fallback on network timeouts. Its effect on the 30 cases has not been measured in the committed results.

## Decision

A reading goes to a person whenever the app suggests review, priority_review or data_review. That includes the manual review fallback when Gemini fails. Readings the app keeps in monitor stay in routine monitoring, and invalid inputs are rejected before scoring.

On our 30 cases the app sent 14 readings to a person, while the baseline sent 4. If we assume a plant produces around 200 readings a day with the same mix, that would be about 93 reviews a day with the app and about 27 with the baseline. Our case set was built to include many difficult and faulty readings, so real traffic would contain fewer faults and the true review load would be lower. We would need to measure it in a pilot.

Our decision is to go, but with conditions. The app should not replace the current rule yet. It should run alongside it in a pilot first.

The main reason to go ahead is that the app caught 9 of the 10 readings that needed review, while the baseline caught only 3. The baseline only looks at tool wear, so it misses every case where the risk comes from something else, such as heat, power, overstrain or a repeat alert. A missed review can leave a fault unchecked until it causes a breakdown, while a false alarm only takes some of the planner's time.

The app is not ready to run on its own, though. All 5 of its false alarms came from Gemini calls that failed and fell back to review, not from wrong decisions, and Gemini failed on 8 of the 25 valid inputs. Its only missed review, r03, was a tool wear failure at 214 minutes that the fault model scored too low. The final version uses a newer router (v2) that retries some server errors once, but it still falls back on network timeouts, which caused four of the five false alarms. We have not yet measured it on the 30 cases. All of our data is also synthetic, so we have not seen how the app behaves with real sensor readings.

We would go ahead under four conditions. First, rerun the 30-case evaluation with the v2 router and check how many false alarms from API failures remain. Second, test tool wear of 200 minutes or more as an automatic review trigger, so cases like r03 do not depend on the model alone. In the holdout audit this caught 13 more faults but also flagged 165 more healthy readings, so the planner needs to agree that the extra workload is worth it. Third, run a pilot on real plant readings next to the current rule, with planners checking every reading where the two disagree. Fourth, watch the Monitoring tab during the pilot. If the share sent to review stays above 40% or the drift alert fires, the team should pause and find the cause before relying on the app.

## How to run it

Follow [SETUP.md](SETUP.md) and set `GEMINI_API_KEY` in the environment. The trained model is already in the repo. No dataset download is required to run the app. Download the original AI4I CSV only to reproduce model training or the holdout audit. See [data/README.md](data/README.md).

## AI use

- Fault model and integration (Javier): ChatGPT/Codex assisted with the model code, audit, integration checks, and assembling the technical report from recorded results.
- Product evaluation (Nico): Claude helped draft the scoring rules in `evaluate.py`, check the 30 labels against the failure rules, and draft this Evaluation section.
- Monitoring (Raad): Claude helped write the code changes in monitor.py.
